"""M2 prototype 1: bounded connected-component labelling of bond fields, numpy vs JAX (throwaway, not src code).

Contract v2 draft sections 3.5 (PUSH component discovery) and 6.2 (artifact labelling) specify two algorithms:

  * label(bond_e, bond_s, support, cap): every support cell gets the minimum linear index (y * W + x) of its
    bond-connected component. Iteration: L <- min(L, labels of bonded neighbours); then pointer jumping L <- L[L];
    stop at a fixed point or after `cap` iterations (converged flag). cap = H * W guarantees convergence.
  * flood(bond_e, bond_s, seed, N): M_0 = {seed}; M_k = M_{k-1} + bonded neighbours of M_{k-1}, k = 1..N;
    ok iff |M_N| <= N (then M_N is the whole component). Computed on the full grid (numpy, JAX) and on a
    (2N+1) x (2N+1) window around the seed (JAX), which must give the same set.

Checks: identical outputs on random bond fields (several densities, incl. percolating ones) and adversarial
snakes; reports iteration counts and costs on 32x32 and 64x64, plus the v1 jaxb step cost on the same cores as the
yardstick. Run (8 cores, no GPU):

    cd crucible6 && CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu taskset -c 104-111 PYTHONPATH=src \
        /workspace/venvs/crucible/bin/python docs/research/M2_PROTOTYPES/ccl.py
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BIG = np.int32(2 ** 30)


# ----------------------------------------------------------------------------------------------- numpy reference
def nb_min_np(L, be, bs):
    """min over bonded neighbours (BIG where none). be[y,x]: bond (y,x)-(y,x+1); bs[y,x]: bond (y,x)-(y+1,x)."""
    m = np.full_like(L, BIG)
    m[:, :-1] = np.where(be[:, :-1], np.minimum(m[:, :-1], L[:, 1:]), m[:, :-1])   # east neighbour
    m[:, 1:] = np.where(be[:, :-1], np.minimum(m[:, 1:], L[:, :-1]), m[:, 1:])     # west neighbour
    m[:-1, :] = np.where(bs[:-1, :], np.minimum(m[:-1, :], L[1:, :]), m[:-1, :])   # south neighbour
    m[1:, :] = np.where(bs[:-1, :], np.minimum(m[1:, :], L[:-1, :]), m[1:, :])     # north neighbour
    return m


def label_np(be, bs, support, cap):
    H, W = support.shape
    idx = np.arange(H * W, dtype=np.int32).reshape(H, W)
    L = np.where(support, idx, BIG).astype(np.int32)
    it = 0
    while it < cap:
        L1 = np.where(support, np.minimum(L, nb_min_np(L, be, bs)), BIG)
        flat = L1.reshape(-1)
        L2 = np.where(support, flat[np.clip(L1, 0, H * W - 1)].reshape(H, W), BIG)
        it += 1
        if np.array_equal(L2, L):
            L = L2
            return L, it, True
        L = L2
    return L, it, False


def dilate_np(M, be, bs):
    D = M.copy()
    D[:, :-1] |= M[:, 1:] & be[:, :-1]
    D[:, 1:] |= M[:, :-1] & be[:, :-1]
    D[:-1, :] |= M[1:, :] & bs[:-1, :]
    D[1:, :] |= M[:-1, :] & bs[:-1, :]
    return D


def flood_np(be, bs, sy, sx, N):
    M = np.zeros(be.shape, bool)
    M[sy, sx] = True
    for _ in range(N):
        D = dilate_np(M, be, bs)
        if np.array_equal(D, M):
            break                      # fixed point: further iterations change nothing (same result as N steps)
        M = D
    cnt = int(M.sum())
    return M, cnt, cnt <= N


# ----------------------------------------------------------------------------------------------- JAX
def nb_min_j(L, be, bs):
    big = jnp.int32(BIG)
    pe = jnp.where(be[:, :-1], L[:, 1:], big)                 # value flowing west->east edge
    m = jnp.full_like(L, big)
    m = m.at[:, :-1].min(pe)
    m = m.at[:, 1:].min(jnp.where(be[:, :-1], L[:, :-1], big))
    m = m.at[:-1, :].min(jnp.where(bs[:-1, :], L[1:, :], big))
    m = m.at[1:, :].min(jnp.where(bs[:-1, :], L[:-1, :], big))
    return m


def label_j(be, bs, support, cap):
    H, W = support.shape
    idx = jnp.arange(H * W, dtype=jnp.int32).reshape(H, W)
    L0 = jnp.where(support, idx, jnp.int32(BIG))

    def cond(c):
        L, it, done = c
        return (~done) & (it < cap)

    def body(c):
        L, it, _ = c
        L1 = jnp.where(support, jnp.minimum(L, nb_min_j(L, be, bs)), jnp.int32(BIG))
        L2 = jnp.where(support, L1.reshape(-1)[jnp.clip(L1, 0, H * W - 1)], jnp.int32(BIG))
        return L2, it + 1, jnp.array_equal(L2, L)

    L, it, done = lax.while_loop(cond, body, (L0, jnp.int32(0), jnp.zeros((), bool)))
    return L, it, done


def dilate_j(M, be, bs):
    """One bond dilation with shifted copies (pads, no scatters: ~5-10x faster than .at[] updates under vmap)."""
    e = jnp.pad(M[:, 1:] & be[:, :-1], ((0, 0), (0, 1)))      # reached from the east neighbour
    w = jnp.pad(M[:, :-1] & be[:, :-1], ((0, 0), (1, 0)))     # from the west neighbour
    s = jnp.pad(M[1:, :] & bs[:-1, :], ((0, 1), (0, 0)))      # from the south neighbour
    n = jnp.pad(M[:-1, :] & bs[:-1, :], ((1, 0), (0, 0)))     # from the north neighbour
    return M | e | w | s | n


def flood_j_full(be, bs, sy, sx, N):
    """Exactly N dilations (fori_loop, no data-dependent exit: under vmap a while_loop runs the batch maximum anyway
    and pays a predicate per iteration). Same set as the numpy early-exit loop (dilation reaches a fixed point)."""
    M0 = (jnp.arange(be.shape[0])[:, None] == sy) & (jnp.arange(be.shape[1])[None, :] == sx)
    M = lax.fori_loop(0, N, lambda k, M: dilate_j(M, be, bs), M0)
    cnt = jnp.sum(M, dtype=jnp.int32)
    return M, cnt, cnt <= N


def flood_j_window(be, bs, sy, sx, N):
    """Same set, computed on the (2N+1)^2 window around the seed (bonds padded with zeros; no bond leaves the grid)."""
    H, W = be.shape
    S = 2 * N + 1
    bep = jnp.pad(be, N)
    bsp = jnp.pad(bs, N)
    wbe = lax.dynamic_slice(bep, (sy, sx), (S, S))          # window rows sy-N..sy+N (padded coords sy..sy+2N)
    wbs = lax.dynamic_slice(bsp, (sy, sx), (S, S))
    # the window's last column/row has no bond to the outside of the window: a component of size <= N cannot reach
    # it (distance N), and M_N stays inside the window, so the clipping never changes the result
    M, cnt, ok = flood_j_full(wbe, wbs, N, N, N)
    full = lax.dynamic_update_slice(jnp.zeros((H + 2 * N, W + 2 * N), bool), M, (sy, sx))[N:N + H, N:N + W]
    return full, cnt, ok


# ----------------------------------------------------------------------------------------------- fields
def random_field(rng, H, W, rho, p):
    """support: cells holding matter with prob rho; bonds between adjacent support cells with prob p."""
    sup = rng.random((H, W)) < rho
    be = (rng.random((H, W)) < p) & sup & np.roll(sup, -1, axis=1)
    bs = (rng.random((H, W)) < p) & sup & np.roll(sup, -1, axis=0)
    be[:, -1] = False
    bs[-1, :] = False
    deg = be.astype(int) + bs.astype(int)
    deg[:, 1:] += be[:, :-1]
    deg[1:, :] += bs[:-1, :]
    support = deg > 0                    # artifact support: bonded cells (the tracker adds marked cells)
    return be, bs, support


def snake_field(H, W, reverse=False):
    """Boustrophedon path through every cell (diameter H*W - 1): the worst case for plain label propagation."""
    be = np.zeros((H, W), bool)
    bs = np.zeros((H, W), bool)
    be[:, :-1] = True
    for y in range(H - 1):
        bs[y, W - 1 if y % 2 == 0 else 0] = True
    # break east bonds so that rows connect only at alternating ends
    support = np.ones((H, W), bool)
    if reverse:                          # min index at the far end of the path: flip vertically
        be, bs = be[::-1].copy(), np.vstack([bs[-2::-1], np.zeros((1, W), bool)])
    return be, bs, support


def spiral_field(H, W):
    """Spiral path from the border inwards (diameter H*W - 1, min index (0,0) at one end)."""
    be = np.zeros((H, W), bool)
    bs = np.zeros((H, W), bool)
    seen = np.zeros((H, W), bool)
    y, x, d = 0, 0, 0
    dirs = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    seen[0, 0] = True
    for _ in range(H * W - 1):
        for turn in range(4):
            dy, dx = dirs[(d + turn) % 4]
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and not seen[ny, nx]:
                d = (d + turn) % 4
                break
        if dy == 0:
            be[y, min(x, nx)] = True
        else:
            bs[min(y, ny), x] = True
        y, x = ny, nx
        seen[y, x] = True
    return be, bs, np.ones((H, W), bool)


# ----------------------------------------------------------------------------------------------- timing helpers
def t_np(f, reps):
    f()
    t0 = time.perf_counter()
    for _ in range(reps):
        f()
    return (time.perf_counter() - t0) / reps


def t_jax(f, args, reps):
    out = f(*args)
    jax.block_until_ready(out)
    best = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(reps):
            out = f(*args)
        jax.block_until_ready(out)
        best = min(best, (time.perf_counter() - t0) / reps)
    return best


def v1_step_yardstick(H, W, A, B, T=32):
    """v1 jaxb batch_rollout cost per world-tick on the same cores (generated worlds, random valid actions)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "src"))
    from crucible6.config import WorldConfig
    from crucible6 import gen, jaxb
    from crucible6.jaxb import layout
    cfg = WorldConfig(height=H, width=W, n_agents=A, agent_energy_init=100000, agent_energy_cap=200000)
    ps, ss = [], []
    for s in range(min(B, 8)):
        p = gen.generate(cfg, 1000 + s)
        ps.append(layout.pad_params(cfg, p))
        ss.append(gen.initial_state(cfg, p, 1000 + s))
    reps = [i % len(ps) for i in range(B)]
    P = {k: jnp.stack([jnp.asarray(ps[i][k]) for i in reps]) for k in ps[0]}
    S = {k: jnp.stack([jnp.asarray(ss[i][k]) for i in reps]) for k in ss[0]}
    acts = jnp.asarray(np.random.default_rng(0).integers(0, cfg.n_actions, size=(T, B, A)), jnp.int32)
    f = jax.jit(lambda p, s, a: jaxb.batch_rollout(cfg, p, s, a, keep_events=False, chunk=None))
    dt = t_jax(f, (P, S, acts), 2)
    return dt / (B * T)


def main():
    out = {"host": platform.node(), "cpu_affinity": sorted(os.sched_getaffinity(0)), "jax": jax.__version__,
           "numpy": np.__version__, "date": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())}
    rng = np.random.default_rng(20261206)
    lab_j = jax.jit(label_j, static_argnums=(3,))
    fl_full = jax.jit(flood_j_full, static_argnums=(4,))
    fl_win = jax.jit(flood_j_window, static_argnums=(4,))
    N = 16
    densities = [(0.6, 0.3), (0.6, 0.6), (0.9, 0.7), (1.0, 0.9)]
    eq = {"label": [0, 0], "flood_full": [0, 0], "flood_window": [0, 0]}
    stats = {}
    for H in (32, 64):
        W = H
        cap = H * W
        for rho, p in densities:
            iters, comp_max, ok_frac = [], [], []
            for trial in range(60):
                be, bs, sup = random_field(rng, H, W, rho, p)
                Ln, itn, cn = label_np(be, bs, sup, cap)
                Lj, itj, cj = lab_j(jnp.asarray(be), jnp.asarray(bs), jnp.asarray(sup), cap)
                same = np.array_equal(Ln, np.asarray(Lj)) and itn == int(itj) and cn == bool(cj)
                eq["label"][0] += same
                eq["label"][1] += 1
                iters.append(itn)
                if sup.any():
                    _, counts = np.unique(Ln[sup], return_counts=True)
                    comp_max.append(int(counts.max()))
                # floods from 8 random seeds
                for _ in range(8):
                    sy, sx = int(rng.integers(H)), int(rng.integers(W))
                    Mn, cnn, okn = flood_np(be, bs, sy, sx, N)
                    Mf, cnf, okf = fl_full(jnp.asarray(be), jnp.asarray(bs), sy, sx, N)
                    Mw, cnw, okw = fl_win(jnp.asarray(be), jnp.asarray(bs), sy, sx, N)
                    eq["flood_full"][0] += np.array_equal(Mn, np.asarray(Mf)) and cnn == int(cnf) and okn == bool(okf)
                    eq["flood_full"][1] += 1
                    # the window result must equal the full result whenever ok (when not ok only `ok` is used)
                    same_w = (okn == bool(okw)) and (not okn or (np.array_equal(Mn, np.asarray(Mw)) and cnn == int(cnw)))
                    eq["flood_window"][0] += same_w
                    eq["flood_window"][1] += 1
                    ok_frac.append(okn)
                    if okn:
                        assert np.array_equal(Mn, Ln == Ln[sy, sx]) if sup[sy, sx] else cnn == 1
            stats[f"{H}x{W}_rho{rho}_p{p}"] = {"label_iters_mean": float(np.mean(iters)), "label_iters_max": int(max(iters)),
                                              "largest_component_mean": float(np.mean(comp_max)) if comp_max else 0,
                                              "flood_ok_fraction_N16": float(np.mean(ok_frac))}
        for name, fld in (("snake", snake_field(H, W)), ("snake_rev", snake_field(H, W, True)), ("spiral", spiral_field(H, W))):
            be, bs, sup = fld
            Ln, itn, cn = label_np(be, bs, sup, cap)
            Lj, itj, cj = lab_j(jnp.asarray(be), jnp.asarray(bs), jnp.asarray(sup), cap)
            same = np.array_equal(Ln, np.asarray(Lj)) and itn == int(itj)
            eq["label"][0] += same
            eq["label"][1] += 1
            stats[f"{H}x{W}_{name}"] = {"label_iters": itn, "converged": cn, "single_component": bool((Ln == 0).all()),
                                        "equal_np_jax": bool(same)}
    out["equality"] = {k: {"equal": v[0], "total": v[1]} for k, v in eq.items()}
    out["stats"] = stats

    # ------------------------------------------------------------------ costs
    costs = {}
    for H in (32, 64):
        W = H
        cap = H * W
        be, bs, sup = random_field(np.random.default_rng(7), H, W, 0.9, 0.7)    # percolating: worst realistic case
        Bn = 64
        fields = [random_field(np.random.default_rng(100 + i), H, W, 0.9, 0.7) for i in range(Bn)]
        BE = jnp.asarray(np.stack([f[0] for f in fields]))
        BS = jnp.asarray(np.stack([f[1] for f in fields]))
        SU = jnp.asarray(np.stack([f[2] for f in fields]))
        c = {}
        c["label_numpy_ms"] = 1e3 * t_np(lambda: label_np(be, bs, sup, cap), 5)
        c["label_jax_single_ms"] = 1e3 * t_jax(lab_j, (jnp.asarray(be), jnp.asarray(bs), jnp.asarray(sup), cap), 20)
        vl = jax.jit(jax.vmap(lambda a, b, s: label_j(a, b, s, cap)))
        c["label_jax_vmap64_per_world_us"] = 1e6 * t_jax(vl, (BE, BS, SU), 5) / Bn
        c["label_iters_vmap64_max"] = int(np.asarray(vl(BE, BS, SU)[1]).max())
        lm = jax.jit(lambda a, b, s: lax.map(lambda t: label_j(t[0], t[1], t[2], cap), (a, b, s)))
        c["label_jax_laxmap64_per_world_us"] = 1e6 * t_jax(lm, (BE, BS, SU), 5) / Bn
        sp = random_field(np.random.default_rng(8), H, W, 0.6, 0.3)            # sparse: many small structures
        c["label_numpy_sparse_ms"] = 1e3 * t_np(lambda: label_np(*sp, cap), 10)
        sy = jnp.asarray(np.random.default_rng(1).integers(0, H, Bn).astype(np.int32))
        sx = jnp.asarray(np.random.default_rng(2).integers(0, W, Bn).astype(np.int32))
        A = 4
        YS = jnp.asarray(np.random.default_rng(3).integers(0, H, (Bn, A)).astype(np.int32))
        XS = jnp.asarray(np.random.default_rng(4).integers(0, W, (Bn, A)).astype(np.int32))
        IP = jnp.asarray(np.random.default_rng(5).random((Bn, A)) < 0.1)
        for n in (8, 16):
            c[f"flood_numpy_N{n}_us"] = 1e6 * t_np(lambda: flood_np(be, bs, H // 2, W // 2, n), 50)
            vf = jax.jit(jax.vmap(lambda a, b, y, x: flood_j_full(a, b, y, x, n)))
            vw = jax.jit(jax.vmap(lambda a, b, y, x: flood_j_window(a, b, y, x, n)))
            c[f"flood_jax_full_N{n}_vmap64_per_world_us"] = 1e6 * t_jax(vf, (BE, BS, sy, sx), 20) / Bn
            c[f"flood_jax_window_N{n}_vmap64_per_world_us"] = 1e6 * t_jax(vw, (BE, BS, sy, sx), 20) / Bn

            # step-like context: one flood per agent inside a lax.scan over A = 4 agents (branch-free: every agent
            # slot pays the flood whatever its action, as in the v1 jaxb agent scan); the cheaper of window/full
            fl = flood_j_window if (2 * n + 1) < H else flood_j_full

            def scan_push(a, b, ys, xs, is_push, fl=fl, n=n):
                def body(carry, i):
                    M, cnt, ok = fl(a, b, ys[i], xs[i], n)
                    return carry + jnp.where(is_push[i], cnt, 0), None
                tot, _ = lax.scan(body, jnp.int32(0), jnp.arange(A))
                return tot
            vs = jax.jit(jax.vmap(scan_push))
            c[f"push_scan_A4_N{n}_vmap64_per_world_tick_us"] = 1e6 * t_jax(vs, (BE, BS, YS, XS, IP), 20) / Bn
        try:
            c["v1_jaxb_step_vmap64_per_world_tick_us"] = 1e6 * v1_step_yardstick(H, W, 4 if H == 32 else 16, Bn)
        except Exception as e:  # yardstick is optional
            c["v1_jaxb_step_error"] = repr(e)
        costs[f"{H}x{W}"] = c
    out["costs"] = costs
    print(json.dumps(out, indent=1))
    with open(os.path.join(HERE, "ccl_results.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
