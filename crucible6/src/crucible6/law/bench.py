"""Cost of batched condition evaluation (contract v2.1 section 8), for workstream M's budget.

    CUDA_VISIBLE_DEVICES= taskset -c 80-87 python -m crucible6.law.bench [--out path.json]

Measures ``jit(vmap(world))`` where ``world`` builds the field array from (heat, excite, cell_bond, matter) and
evaluates R conditions of length L on a 32 x 32 grid, for L in (8, 16, 32), R in (8, 16, 32) and B worlds in
(1, 64). Reports microseconds per world-tick and nanoseconds per cell per condition (minimum over interleaved
repeats: the host is shared, and the minimum is the least contended estimate), plus the compile time.
The cost is independent of the program content (branch-free machine), so generated programs of each L are used.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time

import numpy as np

from . import lang
from .budget import LawBudget
from .evaluate import bond_degree, cell_fields
from .generator import _Draws, feasible_sizes, sample_tree  # noqa: F401

BUDGETS = {8: LawBudget(), 16: LawBudget(depth_max=6, size_max=16), 32: LawBudget(depth_max=8, size_max=32)}


def _programs(L, R, B, K, seed=0):
    b = BUDGETS[L]
    sizes = feasible_sizes(b)
    out = np.zeros((B, R, L), np.int32)
    for w in range(B):
        for r in range(R):
            dr = _Draws(seed + w, 1 + r, 22)
            out[w, r] = lang.encode(sample_tree(dr, lang.BOOL, sizes[-1], b.depth_max, K, b), L)
    return out


def run(Ls=(8, 16, 32), Rs=(8, 16, 32), Bs=(1, 64), H=32, W=32, K=6, repeats=9, inner=10):
    import jax
    import jax.numpy as jnp
    from .jax_eval import eval_jax

    def make_world(stack_max):
        def world(bc, heat, excite, bond, matter):
            f = cell_fields(jnp, heat, excite, bond_degree(jnp, bond), matter)
            return eval_jax(bc, f, stack_max) != 0
        return world

    def fields_only(heat, excite, bond, matter):
        return cell_fields(jnp, heat, excite, bond_degree(jnp, bond), matter)

    rng = np.random.default_rng(0)
    rows = []
    for B in Bs:
        heat = jnp.asarray(rng.integers(0, 600, (B, H, W)), jnp.int32)
        excite = jnp.asarray(rng.integers(-3, 2, (B, H, W)), jnp.int32)
        bond = jnp.asarray(rng.integers(0, 4, (B, H, W, 2)), jnp.int32)
        matter = jnp.asarray(rng.integers(0, 12, (B, K, H, W)), jnp.int32)
        ff = jax.jit(jax.vmap(fields_only))
        ff(heat, excite, bond, matter).block_until_ready()
        t_f = _time(lambda: ff(heat, excite, bond, matter), repeats, inner)
        rows.append({"what": "cell_fields+bond_degree", "B": B, "us_per_world_tick": t_f / B * 1e6})
        for L in Ls:
            for R in Rs:
                bc = jnp.asarray(_programs(L, R, B, K))
                fn = jax.jit(jax.vmap(make_world(BUDGETS[L].stack_max)))
                t0 = time.perf_counter()
                fn(bc, heat, excite, bond, matter).block_until_ready()
                tc = time.perf_counter() - t0
                t = _time(lambda: fn(bc, heat, excite, bond, matter), repeats, inner)
                rows.append({"what": "fields+conditions", "B": B, "L": L, "R": R, "compile_s": tc,
                             "us_per_world_tick": t / B * 1e6,
                             "ns_per_cell_condition": t / (B * R * H * W) * 1e9,
                             "ns_per_cell_condition_word": t / (B * R * H * W * L) * 1e9})
                print(json.dumps(rows[-1]), flush=True)
    return {"host": platform.node(), "cpus": sorted(os.sched_getaffinity(0)), "jax": jax.__version__,
            "x64": bool(jax.config.jax_enable_x64), "grid": [H, W], "K": K, "rows": rows}


def _time(f, repeats, inner):
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(inner):
            out = f()
        out.block_until_ready()
        ts.append((time.perf_counter() - t0) / inner)
    return float(np.min(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    res = run(Rs=(8,), Bs=(1,), repeats=3, inner=5) if a.quick else run()
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
