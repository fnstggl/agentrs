"""Throughput of the batched multi-agent observation (jaxb.observe_v3.observe_batch) for v3 and v4 worlds (CPU).

    cd crucible6 && CUDA_VISIBLE_DEVICES="" taskset -c 96-103 env PYTHONPATH=src JAX_PLATFORMS=cpu \
        /workspace/venvs/crucible/bin/python bench/bench_observe.py --out bench/results/jaxb_<date>_observe.json

Workload per (version, n_agents): B = 64 worlds of 32x32 from crucible6.gen (v3: v2 base + default M3Config; v4: the
same plus default M4Config), every agent alive, after `--warm-ticks` ticks of uniformly random actions (v4: records,
readings and reads appear), then `observe_batch(cfg, params, state, agent_major=True)` timed: compile separately,
steady state = best of `--reps` calls (one XLA device). agent observations/s = B * A / time.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import subprocess
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import jax  # noqa: E402

from crucible6 import gen, jaxb  # noqa: E402
from crucible6.config import M2Config, M3Config, M4Config  # noqa: E402
from crucible6.jaxb import m3spec, m4spec, observe_v3  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def run(version: str, n_agents: int, B: int, warm: int, reps: int) -> dict:
    m4 = M4Config() if version == "v4" else None
    cfg = m4spec.make_cfg(m2=M2Config(), m3=M3Config(), m4=m4, n_agents=n_agents, agent_energy_cap=1 << 30)
    ws = []
    for j in range(B):
        p = gen.generate(cfg, 7000 + j)
        s = gen.initial_state(cfg, p, 7000 + j)
        s = dict(s, agent_energy=np.full(n_agents, 1_000_000, np.int32), agent_alive=np.ones(n_agents, np.int32))
        ws.append((jaxb.to_jax(cfg, p), jaxb.to_jax(cfg, s)))
    P, S = jaxb.stack([p for p, _ in ws]), jaxb.stack([s for _, s in ws])
    rng = np.random.default_rng(1)
    Bw = m3spec.bandwidth(cfg)
    for _ in range(warm):
        a = rng.integers(0, m3spec.n_actions(cfg), (B, n_agents)).astype(np.int32)
        u = rng.integers(0, cfg.n_symbols + 1, (B, n_agents, Bw)).astype(np.int32) if Bw else None
        S, _ = jaxb.batch_step(cfg, P, S, a, u)
    t0 = time.perf_counter()
    out = observe_v3.observe_batch(cfg, P, S, agent_major=True)
    jax.block_until_ready(out)
    t_first = time.perf_counter() - t0
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(observe_v3.observe_batch(cfg, P, S, agent_major=True))
        times.append(time.perf_counter() - t0)
    best = min(times)
    return {"version": version, "n_agents": n_agents, "B": B, "grid_shape": list(out["grid"].shape),
            "vec_shape": list(out["vec"].shape), "first_call_s": round(t_first, 3),
            "us_per_call_best": round(best * 1e6, 1), "us_per_world": round(best * 1e6 / B, 2),
            "agent_observations_per_s": round(B * n_agents / best, 1),
            "us_per_call_all": [round(x * 1e6, 1) for x in times]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", default="4,16,64")
    ap.add_argument("--versions", default="v3,v4")
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--warm-ticks", type=int, default=6)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = []
    for a in [int(x) for x in args.agents.split(",")]:
        for v in args.versions.split(","):              # v3 and v4 adjacent: load drift hits both alike
            r = run(v, a, args.B, args.warm_ticks, args.reps)
            print(json.dumps(r), flush=True)
            rows.append(r)
    res = {"schema": "crucible6.bench.jaxb_observe/1",
           "measured_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                         cwd=HERE).stdout.strip(),
           "git_dirty": bool(subprocess.run(["git", "status", "--porcelain", "--", "src", "bench"], capture_output=True,
                                            text=True, cwd=os.path.dirname(HERE)).stdout.strip()),
           "jax": jax.__version__, "python": platform.python_version(),
           "cpus": sorted(os.sched_getaffinity(0)), "loadavg": open("/proc/loadavg").read().split()[:3],
           "workload": __doc__.split("Workload per")[1].strip(), "rows": rows}
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
