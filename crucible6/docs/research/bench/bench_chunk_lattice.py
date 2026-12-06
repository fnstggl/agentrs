"""Micro-benchmark of a Crucible-style sparse chunked lattice step in JAX on CPU.
World = fixed-capacity pool of C chunks (16x16 uint8 material cells) + neighbour table (E,S,W,N; -1 = void).
One step = 4 Margolus-style pair passes (horizontal even/odd, vertical even/odd) with cross-chunk halo
exchange via gather on the neighbour table. Laws are per-world data, evaluated two ways:
  table : rules compiled to a dense pair-reaction table [M,M,2] -> one gather per pass
  switch: R typed rules interpreted with lax.switch per rule (XLand-MiniGrid style); under vmap all branches run.
Usage: python bench_chunk_lattice.py MODE WORLDS CHUNKS STEPS PAR(vmap|pmap)"""
import sys, time, json
import jax, jax.numpy as jnp

mode, NW, C, T, par = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
M, H, R, VOID = 16, 16, 16, 255

def pair_pass_h(cells, nbr, apply_pair, off):
    # cells [C,H,H]; pairs (x,x+1) starting at off; the off=1 pass crosses into the east chunk's column 0
    e, w = nbr[:, 0], nbr[:, 2]
    east_col = jnp.where((e >= 0)[:, None], cells[jnp.maximum(e, 0), :, 0], VOID)          # [C,H]
    ext = jnp.concatenate([cells, east_col[:, :, None]], axis=2)                          # [C,H,H+1]
    win = jax.lax.dynamic_slice_in_dim(ext, off, H, axis=2)   # cols off..off+H-1 (off+H-1 may be the halo col)
    a, b = win[:, :, 0::2], win[:, :, 1::2]
    na, nb = apply_pair(a, b)
    na = jnp.where(b == VOID, a, na); nb = jnp.where(b == VOID, b, nb)
    inter = jnp.stack([na, nb], axis=-1).reshape(cells.shape[0], H, H)                    # interleave
    new_ext = jax.lax.dynamic_update_slice_in_dim(ext, inter, off, axis=2)
    new = new_ext[:, :, :H]
    # write back column 0 that the west neighbour modified (only meaningful when off == 1)
    from_west = jnp.where((w >= 0)[:, None], new_ext[jnp.maximum(w, 0), :, H], new[:, :, 0])
    new = new.at[:, :, 0].set(jnp.where(off == 1, from_west, new[:, :, 0]))
    return new

def step_world(cells, nbr, law, t):
    if mode in ("table", "check"):
        apply_pair = lambda a, b: (law[a.astype(jnp.int32), b.astype(jnp.int32), 0],
                                   law[a.astype(jnp.int32), b.astype(jnp.int32), 1])
    else:
        def apply_pair(a, b):
            a, b = a.astype(jnp.int32), b.astype(jnp.int32)
            def one(carry, rule):
                a, b = carry
                typ, p, q, r, s = rule[0], rule[1], rule[2], rule[3], rule[4]
                branches = (
                    lambda a, b: (a, b),                                                     # empty
                    lambda a, b: (jnp.where((a == p) & (b == q), r, a), jnp.where((a == p) & (b == q), s, b)),  # A+B->C+D
                    lambda a, b: (jnp.where(a == p, r, a), b),                               # decay A->C
                    lambda a, b: (jnp.where((a == p) & (b == q), b, a), jnp.where((a == p) & (b == q), a, b)),  # swap
                    lambda a, b: (jnp.where((a == p) & (b != VOID), r, a), b),               # catalysed by any neighbour
                )
                return jax.lax.switch(typ, branches, a, b), None
            (a, b), _ = jax.lax.scan(one, (a, b), law)
            return a.astype(jnp.uint8), b.astype(jnp.uint8)
    for off in (0, 1):
        cells = pair_pass_h(cells, nbr, apply_pair, (t + off) % 2)
    # vertical passes: transpose chunk-local axes and use S/N as E/W
    cT = jnp.swapaxes(cells, 1, 2); nT = nbr[:, jnp.array([1, 0, 3, 2])]
    for off in (0, 1):
        cT = pair_pass_h(cT, nT, apply_pair, (t + off) % 2)
    return jnp.swapaxes(cT, 1, 2)

def make_worlds(key, n):
    k1, k2, k3 = jax.random.split(key, 3)
    cells = jax.random.randint(k1, (n, C, H, H), 0, M).astype(jnp.uint8)
    # chunks laid out on a sqrt(C) x sqrt(C) patch (sparse in principle: any page table works)
    s = int(C ** 0.5); idx = jnp.arange(C); x, y = idx % s, idx // s
    def at(xx, yy): return jnp.where((xx >= 0) & (xx < s) & (yy >= 0) & (yy < s), yy * s + xx, -1)
    nbr = jnp.stack([at(x + 1, y), at(x, y + 1), at(x - 1, y), at(x, y - 1)], -1)
    nbr = jnp.broadcast_to(nbr, (n, C, 4)).astype(jnp.int32)
    if mode == "table":
        law = jax.random.randint(k2, (n, M, M, 2), 0, M).astype(jnp.uint8)
    elif mode == "check":   # swap-only law: conserves every material count iff halo exchange is correct
        aa, bb = jnp.meshgrid(jnp.arange(M), jnp.arange(M), indexing="ij")
        law = jnp.broadcast_to(jnp.stack([bb, aa], -1), (n, M, M, 2)).astype(jnp.uint8)
    else:
        law = jnp.concatenate([jax.random.randint(k2, (n, R, 1), 0, 5), jax.random.randint(k3, (n, R, 4), 0, M)], -1).astype(jnp.int32)
    return cells, nbr, law

def rollout(cells, nbr, law):
    def body(cells, t):
        cells = jax.vmap(step_world, in_axes=(0, 0, 0, None))(cells, nbr, law, t)
        return cells, None
    cells, _ = jax.lax.scan(body, cells, jnp.arange(T))
    return cells

D = jax.local_device_count() if par == "pmap" else 1
if par == "pmap":
    cells, nbr, law = jax.pmap(lambda k: make_worlds(k, NW // D))(jax.random.split(jax.random.PRNGKey(0), D))
    f = jax.pmap(rollout)
else:
    cells, nbr, law = make_worlds(jax.random.PRNGKey(0), NW)
    f = jax.jit(rollout)
t0 = time.time(); out = f(cells, nbr, law); out.block_until_ready(); tc = time.time() - t0
best = 1e9
for _ in range(3):
    t0 = time.time(); out = f(out, nbr, law); out.block_until_ready(); best = min(best, time.time() - t0)
cells_total = NW * C * H * H
if mode == "check":
    import numpy as np
    h0 = np.stack([np.bincount(np.asarray(cells).reshape(-1, C * H * H)[i], minlength=M) for i in range(2)])
    h1 = np.stack([np.bincount(np.asarray(out).reshape(-1, C * H * H)[i], minlength=M) for i in range(2)])
    moved = float((np.asarray(out) != np.asarray(cells)).mean())
    print("conservation_ok", bool((h0 == h1).all()), "fraction_cells_changed", round(moved, 3))
print(json.dumps(dict(bench="chunk-lattice", law_eval=mode, worlds=NW, chunks_per_world=C, cells_per_world=C * H * H,
                      steps=T, par=par, devices=D, compile_plus_first_s=round(tc, 1), best_s=round(best, 3),
                      world_steps_per_s=round(NW * T / best), Mcell_updates_per_s=round(cells_total * T / best / 1e6, 1))), flush=True)
