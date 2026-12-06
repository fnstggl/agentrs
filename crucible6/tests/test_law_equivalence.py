"""numpy == JAX for the law-expression evaluator (contract v2.1 sections 2.3, 3.3, 6.3).

* >= 10,000 typed programs (generator-accepted conditions plus raw typed trees from several budgets, L = 5..32,
  large constants) x field values that include int32 extremes: tree reference ``eval_np`` == ``eval_jax``.
* random garbage words (reserved opcodes, underflow, overflow, out-of-range arguments): ``eval_np_machine`` ==
  ``eval_jax`` (the machine is total).
* ``cell_fields`` / ``bond_degree`` numpy == JAX; jit + vmap over worlds; with and without jax_enable_x64.
"""
import os
import subprocess
import sys
import textwrap
import zlib

import numpy as np
import pytest

from crucible6 import law
from crucible6.config import WorldConfig
from crucible6.law import lang
from crucible6.law.generator import _Draws, feasible_sizes, sample_tree

jax = pytest.importorskip("jax")
jnp = jax.numpy

K = 6
F = lang.n_fields(K)
I32MIN, I32MAX = -(2 ** 31), 2 ** 31 - 1
EXTREMES = np.array([I32MIN, I32MIN + 1, -(2 ** 30), -65536, -46341, -46340, -256, -3, -2, -1, 0, 1, 2, 3, 7, 255,
                     46340, 46341, 65536, 2 ** 30, I32MAX - 1, I32MAX], dtype=np.int64)


def field_bank(n_random=512, seed=0):
    """[F, cells]: realistic probe-bank cells, uniform int32 cells, extreme-valued cells, mixed cells."""
    rng = np.random.default_rng(seed)
    realistic = law.probe_bank(K)[:, :512].astype(np.int64)
    uniform = rng.integers(I32MIN, I32MAX + 1, size=(F, n_random))
    extreme = rng.choice(EXTREMES, size=(F, n_random))
    small = rng.integers(-40, 41, size=(F, n_random))
    mixed = np.where(rng.random((F, n_random)) < 0.5, extreme, small)
    return np.concatenate([realistic, uniform, extreme, mixed], axis=1).astype(np.int32)


def raw_programs(budget, n, seed):
    """n typed condition programs drawn by the generator's tree sampler WITHOUT degeneracy screening (degenerate
    programs are legitimate inputs for an equivalence test), kept within the budget's stack bound."""
    out = np.zeros((n, budget.size_max), np.int32)
    sizes = feasible_sizes(budget)
    M = lang.machine_slots(budget.size_max, budget.stack_max)
    i = k = 0
    while i < n:
        dr = _Draws(seed, 1 + k, 21)
        k += 1
        t = sample_tree(dr, lang.BOOL, sizes[dr.below(len(sizes))], budget.depth_max, K, budget)
        if lang.tree_stack_need(t) <= M:
            out[i] = lang.encode(t, budget.size_max)
            i += 1
    return out


@pytest.fixture(scope="module")
def fields():
    return field_bank()


@pytest.fixture(scope="module")
def jit_eval():
    return jax.jit(law.eval_jax)


PROGRAM_SETS = [
    ("generated_default", None, 1_200),
    ("generated_ood", law.LawBudget(depth_max=6, size_max=16), 800),
    ("raw_default_bigconst", law.LawBudget(const_bits=24, p_const_1024=512), 3_000),
    ("raw_D6_S16", law.LawBudget(depth_max=6, size_max=16, const_bits=20), 3_000),
    ("raw_D8_S32", law.LawBudget(depth_max=8, size_max=32, const_bits=24, shift_max=31), 2_000),
    ("raw_D3_S5", law.LawBudget(depth_max=3, size_max=5, const_bits=12), 1_000),
]


def _programs(name, budget, n):
    cfg = WorldConfig()
    if name.startswith("generated"):
        b = budget or law.LawBudget()
        return np.concatenate([law.generate(cfg, 50_000 + s, 8, b) for s in range(n // 8)])
    return raw_programs(budget, n, seed=zlib.crc32(name.encode()))


def test_numpy_equals_jax_on_10000_typed_programs_with_extremes(fields, jit_eval):
    total = 0
    sat_hits = 0
    for name, budget, n in PROGRAM_SETS:
        bc = _programs(name, budget, n)
        law.validate(bc, K, stack_max=(budget or law.LawBudget()).stack_max)
        ref = law.eval_np(bc, fields)
        got = np.asarray(jit_eval(bc, fields))
        bad = np.argwhere(ref != got)
        assert bad.size == 0, (name, law.pretty(bc[bad[0][0]], K), int(ref[tuple(bad[0])]), int(got[tuple(bad[0])]))
        total += bc.shape[0]
        # the machine mirror agrees too
        sub = bc[:200]
        assert (law.eval_np_machine(sub, fields) == ref[:200]).all(), name
        if name.startswith("raw"):
            sat_hits += _count_saturating(bc[:300], fields)
    assert total >= 10_000
    assert sat_hits > 0                      # the suite really exercises int32 saturation
    print(f"\nnumpy == JAX on {total} programs x {fields.shape[1]} cells; saturating nodes hit in {sat_hits} "
          f"(program, node) pairs of a 1,500-program sample")


def _count_saturating(bc, fields):
    from crucible6.law.evaluate import eval_tree
    f64 = fields.astype(np.int64)
    hits = 0
    for row in bc:
        t = lang.decode(row, K)
        for nd in lang.iter_nodes(t):
            if nd[0] in (lang.ADD, lang.SUB, lang.MUL):
                a, b = (eval_tree(c, f64) for c in nd[2])
                exact = a + b if nd[0] == lang.ADD else a - b if nd[0] == lang.SUB else a * b
                hits += int(np.any((exact > I32MAX) | (exact < I32MIN)))
    return hits


@pytest.mark.parametrize("stack_max", [3, 8, 64])
def test_machine_is_total_and_equal_on_garbage_words(fields, stack_max):
    jit_eval = jax.jit(law.eval_jax, static_argnums=(2,))
    rng = np.random.default_rng(7 + stack_max)
    for L in (1, 3, 8, 16) if stack_max != 8 else (1, 3, 8, 16, 32):
        n = 1500
        ops = rng.integers(0, 32, size=(n, L))
        args = np.where(rng.random((n, L)) < 0.7, rng.integers(-3, F + 3, size=(n, L)),
                        rng.integers(-(2 ** 26) + 1, 2 ** 26, size=(n, L)))
        words = (ops + 32 * args).astype(np.int32)
        words[: n // 4] = rng.integers(I32MIN, I32MAX + 1, size=(n // 4, L), dtype=np.int64).astype(np.int32)
        ref = law.eval_np_machine(words, fields, stack_max)
        got = np.asarray(jit_eval(words, fields, stack_max))
        bad = np.argwhere(ref != got)
        assert bad.size == 0, (L, stack_max, words[bad[0][0]].tolist())


def test_saturating_primitives_exhaustive_pairs():
    from crucible6.law.jax_eval import sat_add_i32, sat_mul_i32, sat_sub_i32
    rng = np.random.default_rng(3)
    a = np.repeat(EXTREMES, EXTREMES.size)
    b = np.tile(EXTREMES, EXTREMES.size)
    xs = rng.integers(1, 2 ** 16, 200_000)
    ys = 2 ** 31 // xs + rng.integers(-3, 4, xs.size)          # products straddling +-2**31
    sg = rng.choice([-1, 1], (2, xs.size))
    a = np.concatenate([a, xs * sg[0], rng.integers(I32MIN, I32MAX + 1, 200_000)])
    b = np.concatenate([b, np.clip(ys * sg[1], I32MIN, I32MAX), rng.integers(I32MIN, I32MAX + 1, 200_000)])
    ja, jb = jnp.asarray(a, jnp.int32), jnp.asarray(b, jnp.int32)
    for fn, exact in ((sat_add_i32, a + b), (sat_sub_i32, a - b), (sat_mul_i32, a * b)):
        got = np.asarray(jax.jit(fn)(ja, jb)).astype(np.int64)
        assert (got == np.clip(exact, I32MIN, I32MAX)).all(), fn.__name__


def test_cell_fields_and_bond_degree_numpy_equals_jax():
    rng = np.random.default_rng(11)
    for trial in range(6):
        H, W = (5, 7) if trial % 2 else (32, 32)
        if trial < 3:
            heat = rng.integers(0, 600, (H, W)); excite = rng.integers(-3, 2, (H, W))
            matter = rng.integers(0, 13, (K, H, W)); bond = rng.integers(0, 5, (H, W, 2))
        else:
            heat = rng.choice(EXTREMES, (H, W)); excite = rng.choice(EXTREMES, (H, W))
            matter = rng.choice(EXTREMES, (K, H, W)); bond = rng.choice(EXTREMES, (H, W, 2))
        heat, excite, matter, bond = (x.astype(np.int32) for x in (heat, excite, matter, bond))
        deg_np = law.bond_degree(np, bond)
        deg_j = np.asarray(law.bond_degree(jnp, jnp.asarray(bond)))
        assert (deg_np == deg_j).all()
        f_np = law.cell_fields(np, heat, excite, deg_np, matter)
        f_j = np.asarray(jax.jit(lambda *a: law.cell_fields(jnp, *a))(heat, excite, deg_np, matter))
        assert f_np.dtype == np.int32 and f_np.shape == (F, H, W)
        assert (f_np == f_j).all()
        if trial < 3:   # plain sums when nothing saturates
            p = np.pad(f_np[:3 + K].astype(np.int64), ((0, 0), (1, 1), (1, 1)))
            ns = p[:, :-2, 1:-1] + p[:, 2:, 1:-1] + p[:, 1:-1, :-2] + p[:, 1:-1, 2:]
            assert (f_np[3 + K:] == ns).all()
            b = bond.astype(np.int64)
            deg = b[..., 0] + b[..., 1]
            deg[:, 1:] += b[:, :-1, 0]
            deg[1:, :] += b[:-1, :, 1]
            assert (deg_np == deg).all()


def test_jit_vmap_over_worlds_and_reactions():
    cfg = WorldConfig()
    B, R, H, W = 4, 8, 32, 32
    rng = np.random.default_rng(5)
    bc = np.stack([law.generate(cfg, 900 + w, R) for w in range(B)])            # [B, R, L]
    heat = rng.integers(0, 500, (B, H, W)).astype(np.int32)
    excite = rng.integers(-2, 2, (B, H, W)).astype(np.int32)
    matter = rng.integers(0, 8, (B, K, H, W)).astype(np.int32)
    bond = rng.integers(0, 3, (B, H, W, 2)).astype(np.int32)

    def world(bc1, heat1, excite1, matter1, bond1):
        f = law.cell_fields(jnp, heat1, excite1, law.bond_degree(jnp, bond1), matter1)
        return law.eval_jax(bc1, f) != 0

    got = np.asarray(jax.jit(jax.vmap(world))(bc, heat, excite, matter, bond))
    assert got.shape == (B, R, H, W)
    for w in range(B):
        f = law.cell_fields(np, heat[w], excite[w], law.bond_degree(np, bond[w]), matter[w])
        assert ((law.eval_np(bc[w], f) != 0) == got[w]).all()


@pytest.mark.parametrize("x64", ["0", "1"])
def test_equivalence_with_and_without_x64(x64):
    code = textwrap.dedent("""
        import numpy as np, jax, jax.numpy as jnp
        from crucible6 import law
        from crucible6.config import WorldConfig
        assert jax.config.jax_enable_x64 == bool(int({x64!r}))
        rng = np.random.default_rng(1)
        ext = np.array([-2**31, -2**31 + 1, -46341, -1, 0, 1, 46341, 2**30, 2**31 - 1], np.int64)
        f = np.concatenate([law.probe_bank(6)[:, :256].astype(np.int64), rng.choice(ext, (18, 256)),
                            rng.integers(-2**31, 2**31, (18, 256))], axis=1).astype(np.int32)
        cfg = WorldConfig()
        bc = np.concatenate([law.generate(cfg, s, 8, law.LawBudget(depth_max=6, size_max=16)) for s in range(40)])
        got = jax.jit(law.eval_jax)(bc, f)
        assert got.dtype == jnp.int32, got.dtype
        assert (np.asarray(got) == law.eval_np(bc, f)).all()
        w = rng.integers(-2**31, 2**31, (500, 16)).astype(np.int32)
        assert (np.asarray(jax.jit(law.eval_jax)(w, f)) == law.eval_np_machine(w, f)).all()
        print("ok")
    """).format(x64=x64)
    env = dict(os.environ, JAX_ENABLE_X64=x64, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")
    src = os.path.join(os.path.dirname(__file__), "..", "src")
    env["PYTHONPATH"] = os.path.abspath(src) + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr[-2000:]
