"""Lockstep in-process A/B of CAM implementations on Family A (WS-PERF, docs/CAM_PERF.md).

    python bench/cam_perf_ab.py --impls reference,fast --worlds 32 --steps 400 --out ab.json

One learner per implementation, each with its own VecEnv (A-mixed train pool, signal "intake", same env key), driven
through the v5 object-path step (act, VecEnv.step, split_step, observe, episode / trial resets, update) in lockstep:
at every step each implementation takes its step in turn (the order alternates), so both see the same machine
conditions. Checked live: identical actions at every step and identical parameter sha256 after every update; at the
end the checkpoints must be byte-identical. Reports each implementation's own time per component and its throughput
(active transitions / its own wall time). Development measurement only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cam_perf import params_sha, pool_of, sha  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--impls", default="reference,fast")
    ap.add_argument("--variant", default="CAM-baseline")
    ap.add_argument("--worlds", type=int, default=32)
    ap.add_argument("--pool", type=int, default=64)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import jax
    import torch
    from crucible6.env.experience import EpisodeClock, split_step
    from crucible6.env.observation import ObservationLayout
    from crucible6.env.vecenv import VecEnv
    from crucible6.learners.cam_adapter import CamAdapter

    pool = pool_of(a.pool, 4)
    cfg = pool.cfg
    impls = a.impls.split(",")
    lay = ObservationLayout(cfg)
    S = {}
    for impl in impls:
        L = CamAdapter(a.variant, overrides={"threads": a.threads}, impl=impl)
        L.initialize(cfg, a.seed)
        env = VecEnv(cfg, "jax", n_worlds=a.worlds, mode="intake", pool=pool, horizon=cfg.horizon, order="shuffle")
        obs = env.reset(jax.random.PRNGKey(0))
        L.reset_episode_state(np.ones(a.worlds * cfg.n_agents, bool))
        S[impl] = {"L": L, "env": env, "obs": obs, "clock": EpisodeClock(a.worlds, env.horizon),
                   "t": defaultdict(float), "n": 0, "upd_marks": [], "upd_hash": []}
    mismatch = []
    r0 = resource.getrusage(resource.RUSAGE_SELF)
    for step in range(a.steps):
        order = impls if step % 2 == 0 else impls[::-1]
        acts = {}
        for impl in order:
            s = S[impl]
            L, env, t = s["L"], s["env"], s["t"]
            t0 = time.perf_counter()
            act = L.act(lay.split({k: np.asarray(v) for k, v in s["obs"].items()}))
            t1 = time.perf_counter()
            nxt, r, done, info = env.step(np.asarray(act.physical_action_id).reshape(a.worlds, cfg.n_agents))
            t2 = time.perf_counter()
            tr, _ = split_step(s["obs"], act, nxt, r, done, info, s["clock"].step(info["world_done"]))
            L.observe(tr)
            L.reset_episode_state(np.asarray(done, bool).reshape(-1))
            tend = np.asarray(info["world_done"], bool)
            if tend.any():
                L.reset_trial_state(np.repeat(tend, cfg.n_agents))
            t3 = time.perf_counter()
            rep = L.update()
            t4 = time.perf_counter()
            t["act"] += t1 - t0
            t["env"] += t2 - t1
            t["observe"] += t3 - t2
            t["update"] += t4 - t3
            s["n"] += int(np.asarray(tr.active).sum())
            s["obs"] = nxt
            acts[impl] = np.asarray(act.physical_action_id).tobytes()
            if rep.performed:
                s["upd_hash"].append(params_sha(L.model))
                s["upd_marks"].append((sum(t.values()), s["n"], t["update"]))
                if impl == impls[0]:
                    mismatch.append(rep.metrics.get("mismatch"))
        if len(set(acts.values())) != 1:
            raise AssertionError(f"actions differ at step {step}")
        hs = [S[i]["upd_hash"] for i in impls]
        if any(h != hs[0] for h in hs):
            raise AssertionError(f"parameters differ after an update (step {step})")
    r1 = resource.getrusage(resource.RUSAGE_SELF)
    ck = {i: sha(S[i]["L"].save_checkpoint()) for i in impls}
    out = {"impls": impls, "variant": a.variant, "worlds": a.worlds, "actors": a.worlds * cfg.n_agents,
           "steps": a.steps, "threads": a.threads, "torch_threads": torch.get_num_threads(),
           "affinity": sorted(os.sched_getaffinity(0)), "allocator": S[impls[0]]["L"].describe_architecture()[
               "allocator"], "checkpoint_sha256": ck, "bit_identical": len(set(ck.values())) == 1,
           "update_param_sha256": S[impls[0]]["upd_hash"], "mismatch": mismatch,
           "process_cpu_s": (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime),
           "process_peak_rss_bytes": r1.ru_maxrss * 1024, "per_impl": {}}
    for i in impls:
        s = S[i]
        tot = sum(s["t"].values())
        m = s["upd_marks"]
        steady = None
        if len(m) >= 3:          # from the end of the first (FLOP-calibration) update to the end of the last one
            steady = {"updates": len(m) - 1, "transitions": m[-1][1] - m[0][1], "wall_s": m[-1][0] - m[0][0],
                      "transitions_per_s": (m[-1][1] - m[0][1]) / (m[-1][0] - m[0][0]),
                      "update_s_per_update": (m[-1][2] - m[0][2]) / (len(m) - 1)}
        out["per_impl"][i] = {"seconds": {k: round(v, 3) for k, v in s["t"].items()}, "wall_s": tot,
                              "transitions": s["n"], "transitions_per_s": s["n"] / tot, "updates": len(m),
                              "steady": steady}
    base = out["per_impl"][impls[0]]
    for i in impls[1:]:
        o = out["per_impl"][i]
        o["speedup_total"] = o["transitions_per_s"] / base["transitions_per_s"]
        if o["steady"] and base["steady"]:
            o["speedup_steady"] = o["steady"]["transitions_per_s"] / base["steady"]["transitions_per_s"]
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"bit_identical": out["bit_identical"], "per_impl": out["per_impl"]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
