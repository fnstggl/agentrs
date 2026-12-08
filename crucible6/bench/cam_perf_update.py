"""CAM-baseline update microbenchmark from a fixed snapshot (WS-PERF, docs/CAM_PERF.md).

    python bench/cam_perf_update.py snapshot --worlds 32 --out SNAP.msgpack      # collect one update's worth of
                                                                                 # Family A experience, save
    python bench/cam_perf_update.py time --snap SNAP.msgpack --impl reference --repeat 3 [--profile torch]

`snapshot` drives CamAdapter through the v5 object-path harness steps (act, VecEnv.step, split_step, observe, resets)
on A-mixed train worlds until the next update() would run, and saves the learner checkpoint (it holds the complete
chunks). `time` loads that checkpoint into a fresh learner, runs exactly one update() and reports its wall time and
the sha256 of the parameters / optimiser state / whole checkpoint afterwards, so implementations can be compared bit
for bit on identical input. Development measurement only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cam_perf import pool_of, params_sha, sha  # noqa: E402


def make(cfg, seed, impl, variant="CAM-baseline", threads=8, flops="calibrated"):
    from crucible6.learners.cam_adapter import CamAdapter
    kw = {} if impl == "reference" else {"impl": impl}
    L = CamAdapter(variant, overrides={"threads": threads, "flops": flops}, **kw)
    L.initialize(cfg, seed)
    return L


def snapshot(a):
    import jax
    from crucible6.env.experience import EpisodeClock, split_step
    from crucible6.env.observation import ObservationLayout
    from crucible6.env.vecenv import VecEnv
    pool = pool_of(a.pool, 4)
    cfg = pool.cfg
    env = VecEnv(cfg, "jax", n_worlds=a.worlds, mode="intake", pool=pool, horizon=cfg.horizon, order="shuffle")
    L = make(cfg, a.seed, "reference", threads=a.threads)
    lay = ObservationLayout(cfg)
    obs = env.reset(jax.random.PRNGKey(0))
    clock = EpisodeClock(env.n_worlds, env.horizon)
    L.reset_episode_state(np.ones(env.n_worlds * env.n_agents, bool))
    done_updates = 0
    steps = 0
    while True:
        act = L.act(lay.split({k: np.asarray(v) for k, v in obs.items()}))
        nxt, r, done, info = env.step(np.asarray(act.physical_action_id).reshape(env.n_worlds, env.n_agents))
        tr, _ = split_step(obs, act, nxt, r, done, info, clock.step(info["world_done"]))
        L.observe(tr)
        L.reset_episode_state(np.asarray(done, bool).reshape(-1))
        tend = np.asarray(info["world_done"], bool)
        if tend.any():
            L.reset_trial_state(np.repeat(tend, env.n_agents))
        obs = nxt
        steps += 1
        if len(L.ready) >= L._rows_needed():
            if done_updates >= a.skip_updates:
                break
            L.update()
            done_updates += 1
    blob = L.save_checkpoint()
    Path(a.out).write_bytes(blob)
    print(json.dumps({"snapshot": a.out, "bytes": len(blob), "sha256": sha(blob), "steps": steps,
                      "ready_chunks": len(L.ready), "updates_before": done_updates, "worlds": a.worlds}))


def time_update(a):
    """One update() from the snapshot, `repeat` times per implementation, implementations alternating in one process
    (cancels machine drift); every run's parameters / Adam state / checkpoint hashed."""
    import torch
    from crucible6.gen import disc
    blob = Path(a.snap).read_bytes()
    cfg = disc.family_config("A-mixed")
    impls = a.impl.split(",")
    learners = {i: make(cfg, 0, i, threads=a.threads, flops=a.flops) for i in impls}
    if a.torch_threads:            # measurement only: a different intra-op thread count changes CAM's numerics
        torch.set_num_threads(a.torch_threads)
    res = {i: [] for i in impls}
    for rep_i in range(a.repeat):
        for impl in impls:
            L = learners[impl]
            L.load_checkpoint(blob)
            tp = None
            if a.profile == "torch" and rep_i == a.repeat - 1:
                from torch.profiler import ProfilerActivity, profile
                tp = profile(activities=[ProfilerActivity.CPU], record_shapes=a.shapes)
                tp.__enter__()
            r0 = resource.getrusage(resource.RUSAGE_SELF)
            t0 = time.perf_counter()
            rep = L.update()
            dt = time.perf_counter() - t0
            r1 = resource.getrusage(resource.RUSAGE_SELF)
            if tp is not None:
                tp.__exit__(None, None, None)
                tab = tp.key_averages(group_by_input_shape=a.shapes).table(sort_by="self_cpu_time_total",
                                                                          row_limit=a.rows)
                Path(f"{a.profile_out}.{impl}.txt").write_text(tab)
            assert rep.performed, rep.skipped_reason
            ck = L.save_checkpoint()
            opt = L.ppo.opt.state_dict()
            h = hashlib.sha256()
            for k in sorted(opt["state"]):
                for kk in sorted(opt["state"][k]):
                    v = opt["state"][k][kk]
                    h.update(v.contiguous().numpy().tobytes() if torch.is_tensor(v) else repr(v).encode())
            res[impl].append({"wall_s": dt, "cpu_s": (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime),
                              "params_sha256": params_sha(L.model), "adam_sha256": h.hexdigest(),
                              "checkpoint_sha256": sha(ck), "mismatch": rep.metrics.get("mismatch"),
                              "kl": rep.metrics.get("kl"), "gradient_updates": rep.gradient_updates})
    ck_all = {r["checkpoint_sha256"] for i in impls for r in res[i]}
    out = {"impls": impls, "snap": a.snap, "snap_sha256": sha(blob), "threads": a.threads,
           "torch_threads_override": a.torch_threads,
           "torch_threads": torch.get_num_threads(), "affinity": sorted(os.sched_getaffinity(0)), "flops": a.flops,
           "allocator": learners[impls[0]].describe_architecture()["allocator"], "runs": res,
           "median_wall_s": {i: float(np.median([r["wall_s"] for r in res[i]])) for i in impls},
           "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
           "identical_across_impls_and_repeats": len(ck_all) == 1, "checkpoint_sha256": sorted(ck_all)}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"median_wall_s": out["median_wall_s"],
                      "walls": {i: [round(r["wall_s"], 2) for r in res[i]] for i in impls},
                      "identical": out["identical_across_impls_and_repeats"], "ckpt": sorted(ck_all)[0][:16],
                      "mismatch": res[impls[0]][-1]["mismatch"]}), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("snapshot", "time"))
    ap.add_argument("--worlds", type=int, default=32)
    ap.add_argument("--pool", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--torch-threads", type=int, default=0, help="override torch threads after loading (scaling "
                    "measurements only; numerics then differ from the snapshot's thread count)")
    ap.add_argument("--skip-updates", type=int, default=1, help="updates run before the snapshot (calibration)")
    ap.add_argument("--snap")
    ap.add_argument("--impl", default="reference")
    ap.add_argument("--flops", default="calibrated")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--profile", choices=("none", "torch"), default="none")
    ap.add_argument("--shapes", action="store_true")
    ap.add_argument("--rows", type=int, default=50)
    ap.add_argument("--profile-out", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    snapshot(a) if a.cmd == "snapshot" else time_update(a)


if __name__ == "__main__":
    main()
