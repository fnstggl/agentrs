"""Reference-backend speed (wall clock, metadata only; never part of world state).

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 taskset -c 24-111 python -m crucible6.ref.bench [--ticks 2000]

Default 32x32 world, 4 agents, uniformly random actions with energy refilled (agents kept alive so the per-agent
path is always exercised), measured with and without the per-tick invariant check.
"""
from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np

from ..config import WorldConfig
from .invariants import invariants
from .step import step


def bench(ticks: int, seed: int = 0, check: bool = False, v2: bool = False) -> float:
    from ..gen import generate, initial_state   # gen is upstream of ref; imported lazily for the benchmark only
    from ..config import M2Config
    from ..schema import n_actions
    cfg = WorldConfig(m2=M2Config()) if v2 else WorldConfig()
    p = generate(cfg, seed)
    s0 = initial_state(cfg, p, seed)
    s0 = dict(s0, agent_energy=np.full(cfg.n_agents, 100_000, np.int32))   # immortal for the benchmark
    acts = np.random.default_rng(seed).integers(0, n_actions(cfg), (ticks, cfg.n_agents)).astype(np.int32)
    s = s0
    t0 = time.perf_counter()
    for t in range(ticks):
        s, _ = step(cfg, p, s, acts[t])
        if check:
            assert invariants(cfg, p, s0, s)["ok"]
    return ticks / (time.perf_counter() - t0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", type=int, default=2000)
    args = ap.parse_args(argv)
    out = {"world": "default WorldConfig (32x32, 4 agents, K=6)", "ticks": args.ticks,
           "ticks_per_s_step_only": round(bench(args.ticks), 1),
           "ticks_per_s_with_invariants": round(bench(args.ticks, check=True), 1),
           "v2_ticks_per_s_step_only": round(bench(args.ticks, v2=True), 1),
           "v2_ticks_per_s_with_invariants": round(bench(args.ticks, check=True, v2=True), 1),
           "host": platform.processor() or platform.machine(), "python": platform.python_version(),
           "numpy": np.__version__}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
