"""CAM-baseline throughput / profile / equivalence bench in the real v5 object harness (WS-PERF, docs/CAM_PERF.md).

    taskset -c 32-35,88-91 env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 \
        PYTHONPATH=src CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
        XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" \
        python bench/cam_perf.py --worlds 32 --transitions 8448 --impl reference --out run.json

Family A (gen.disc "A-mixed", development train seeds; never sealed) served by VecEnv (jax backend, signal mode
"intake", horizon 256), CAM-baseline (`CamAdapter`) trained by benchmarks.runner.ObjectRunner exactly as a Phase 2 run
(log-spaced checkpoints, run record), with wall-clock timers around every component (harness split, act -> codec /
decide, env step, observe, update -> segment / replay forward / backward / clip / Adam, checkpoint). Records fixed-seed
hashes (per-step actions, parameters after every update, every checkpoint, the final checkpoint) so two
implementations can be compared bit for bit, plus CPU seconds and peak RSS. Development measurement only.
"""
from __future__ import annotations

import argparse
import contextlib
import cProfile
import functools
import hashlib
import io
import json
import os
import pickle
import pstats
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

POOL_DIR = Path("/workspace/crucible6-runs/perf/pools")


def pool_of(n: int, workers: int):
    """A-mixed train pool of n worlds (development seeds), cached (environment side only; records are not kept)."""
    from crucible6.gen import disc
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    f = POOL_DIR / f"A-mixed-train-{n}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    pool, _records = disc.build_pool("A-mixed", n, "train", workers=workers)
    f.write_bytes(pickle.dumps(pool))
    return pool


class Timers:
    def __init__(self):
        self.t = defaultdict(float)
        self.n = defaultdict(int)

    def wrap(self, obj, name: str, key: str):
        fn = getattr(obj, name)

        @functools.wraps(fn)
        def w(*a, **k):
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                self.t[key] += time.perf_counter() - t0
                self.n[key] += 1
        setattr(obj, name, w)
        return fn

    def block(self, key):
        @contextlib.contextmanager
        def cm():
            t0 = time.perf_counter()
            try:
                yield
            finally:
                self.t[key] += time.perf_counter() - t0
                self.n[key] += 1
        return cm()


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def params_sha(model) -> str:
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=32, help="VecEnv worlds (Family A: 2 agents each)")
    ap.add_argument("--pool", type=int, default=64)
    ap.add_argument("--transitions", type=int, default=8448)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--impl", default="reference")
    ap.add_argument("--variant", default="CAM-baseline")
    ap.add_argument("--profile", choices=("none", "cprofile", "torch"), default="none")
    ap.add_argument("--profile-out", default=None)
    ap.add_argument("--budgets", default="1000,3000,10000,30000,100000,300000,1000000")
    ap.add_argument("--fine", action="store_true", help="also time replay forward / backward / clip / Adam")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)

    import jax
    import torch
    from crucible6.benchmarks.runner import ObjectRunner, RunConfig
    from crucible6.env.vecenv import VecEnv
    from crucible6.learners.cam_adapter import CamAdapter

    t_setup = time.perf_counter()
    pool = pool_of(a.pool, a.workers)
    cfg = pool.cfg
    env = VecEnv(cfg, "jax", n_worlds=a.worlds, mode="intake", pool=pool, horizon=cfg.horizon, order="shuffle")
    kw = {} if a.impl == "reference" else {"impl": a.impl}
    L = CamAdapter(a.variant, overrides={"threads": a.threads}, **kw)
    L.initialize(cfg, a.seed)
    setup_s = time.perf_counter() - t_setup

    T = Timers()
    sl = L.sl
    act_hashes, upd, marks = [], [], []
    orig_act = T.wrap(L, "act", "act")
    act_w = L.act

    def act_rec(obs):
        out = act_w(obs)
        with T.block("bench.hash"):
            act_hashes.append(sha(np.asarray(out.physical_action_id, np.int32).tobytes()))
        return out
    L.act = act_rec
    T.wrap(L, "observe", "observe")
    T.wrap(L, "reset_episode_state", "reset_episode_state")
    T.wrap(L, "reset_trial_state", "reset_trial_state")
    T.wrap(L, "save_checkpoint", "checkpoint")
    T.wrap(L.obs_codec, "features", "act.codec_features")
    if hasattr(L, "_decide"):
        T.wrap(L, "_decide", "act.decide")
    upd_w = T.wrap(L, "update", "update")
    upd_timed = L.update

    def update_rec(budget=None):
        r = upd_timed(budget)
        if r.performed:
            with T.block("bench.hash"):
                upd.append({"params_sha256": params_sha(L.model), "mismatch": r.metrics.get("mismatch"),
                            "kl": r.metrics.get("kl"), "rows": r.metrics.get("rows"),
                            "gradient_updates": r.gradient_updates, "update_index": L.counters["updates"]})
            marks.append((time.perf_counter() - T.t["bench.hash"], L.counters["observed_transitions"],
                          T.t["update"], T.t["act"]))
        return r
    L.update = update_rec
    T.wrap(L, "_segment", "update.segment")
    T.wrap(L.ppo, "update", "update.ppo")
    T.wrap(L.ppo, "_replay", "update.ppo.replay_forward")
    T.wrap(env, "step", "env.step")
    if a.fine:
        T.wrap(L.ppo.opt, "step", "update.ppo.adam")
        T.wrap(L.ppo.opt, "zero_grad", "update.ppo.zero_grad")
        orig_bw = torch.autograd.backward

        def bw(*x, **k):
            with T.block("update.ppo.backward"):
                return orig_bw(*x, **k)
        torch.autograd.backward = bw
        orig_clip = torch.nn.utils.clip_grad_norm_

        def clip(*x, **k):
            with T.block("update.ppo.clip_grad_norm"):
                return orig_clip(*x, **k)
        torch.nn.utils.clip_grad_norm_ = clip
        T.wrap(L.model, "encode", "model.encode")
        T.wrap(L.model, "encode_goal", "model.encode_goal")

    budgets = tuple(int(x) for x in a.budgets.split(",") if x)
    out_dir = Path(a.out).with_suffix("")
    rc = RunConfig(run_id=f"camperf-{a.impl}-{a.worlds}w-s{a.seed}", out_dir=out_dir, max_transitions=a.transitions,
                   budgets=budgets, keep_checkpoints=False, world_id=f"A-mixed-train-{a.pool}", signal_mode="intake",
                   horizon=cfg.horizon, development=True, extra={"purpose": "WS-PERF CAM throughput (development)"})
    runner = ObjectRunner(L, env, rc)
    T.wrap(runner.layout, "split", "harness.split")

    r0 = resource.getrusage(resource.RUSAGE_SELF)
    w0 = time.perf_counter()
    prof = None
    if a.profile == "cprofile":
        prof = cProfile.Profile()
        prof.enable()
    if a.profile == "torch":
        from torch.profiler import ProfilerActivity, profile
        tp = profile(activities=[ProfilerActivity.CPU], record_shapes=False)
        tp.__enter__()
    res = runner.run()
    wall = time.perf_counter() - w0
    if prof is not None:
        prof.disable()
        s = io.StringIO()
        pstats.Stats(prof, stream=s).sort_stats("cumulative").print_stats(60)
        s2 = io.StringIO()
        pstats.Stats(prof, stream=s2).sort_stats("tottime").print_stats(60)
        Path(a.profile_out or (str(out_dir) + ".cprofile.txt")).write_text(s.getvalue() + "\n\n" + s2.getvalue())
    if a.profile == "torch":
        tp.__exit__(None, None, None)
        Path(a.profile_out or (str(out_dir) + ".torchprof.txt")).write_text(
            tp.key_averages().table(sort_by="self_cpu_time_total", row_limit=60))
    r1 = resource.getrusage(resource.RUSAGE_SELF)
    final = L.save_checkpoint()
    run = res["experience"]["run"]
    n = run["agent_environment_transitions"]
    comps = {k: round(v, 4) for k, v in sorted(T.t.items())}
    out = {
        "impl": a.impl, "variant": a.variant, "worlds": a.worlds, "agents": cfg.n_agents,
        "actors": a.worlds * cfg.n_agents, "pool": a.pool, "seed": a.seed, "threads": a.threads,
        "torch_threads": torch.get_num_threads(), "affinity": sorted(os.sched_getaffinity(0)),
        "allocator": L.describe_architecture()["allocator"], "env": {k: os.environ.get(k) for k in
                                                                     ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "XLA_FLAGS",
                                                                      "LD_PRELOAD")},
        "setup_s": setup_s, "wall_s": wall, "cpu_s": (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime),
        "bench_hash_s": T.t["bench.hash"], "peak_rss_bytes": r1.ru_maxrss * 1024, "transitions": n,
        "transitions_per_s": n / (wall - T.t["bench.hash"]), "transitions_per_s_incl_hashing": n / wall,
        "steps": len(act_hashes), "updates": len(upd), "components_s": comps, "component_calls": dict(T.n),
        "update_s_each": None, "act_hashes_sha256": sha("".join(act_hashes).encode()),
        "act_hashes": act_hashes, "updates_detail": upd,
        "checkpoints": [{k: c[k] for k in ("targets", "agent_environment_transitions", "checkpoint_sha256", "bytes")}
                        for c in res["checkpoints"]],
        "final_checkpoint_sha256": sha(final), "final_checkpoint_bytes": len(final),
        "counters": dict(L.counters), "harness_steady_rate": res["steady_active_transitions_per_s"],
        # steady state: from the end of the first (FLOP-calibration) update to the end of the last one
        "steady": None if len(marks) < 3 else {
            "updates": len(marks) - 1, "transitions": marks[-1][1] - marks[0][1],
            "wall_s": marks[-1][0] - marks[0][0],
            "transitions_per_s": (marks[-1][1] - marks[0][1]) / (marks[-1][0] - marks[0][0]),
            "update_s_per_update": (marks[-1][2] - marks[0][2]) / (len(marks) - 1),
            "act_s_per_update_cycle": (marks[-1][3] - marks[0][3]) / (len(marks) - 1)},
        "termination": res["termination_reason"], "profile": a.profile, "fine_timers": a.fine,
        "python": sys.version.split()[0], "torch": torch.__version__, "jax": jax.__version__,
    }
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("impl", "actors", "wall_s", "cpu_s", "peak_rss_bytes", "transitions",
                                          "transitions_per_s", "steady", "updates", "components_s",
                                          "final_checkpoint_sha256")},
                     indent=1), flush=True)
    return out


if __name__ == "__main__":
    main()
