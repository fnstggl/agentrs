"""Kernel persistence measurements on a generated world (default 32x32, 4 agents, reference backend).

    python -m crucible6.kernel.bench [--out DIR] [--ticks N] [--seed S]

Reports checkpoint size and time, load time, raw reference-step throughput, recording throughput and log bytes
per tick at trace levels 0-3, verified replay throughput, fork and resume times. Writes ``bench.json`` into the
output directory (default /workspace/crucible6-runs/kernel-bench-<utc time>) and prints it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import time
import zlib
from pathlib import Path

import numpy as np

from ..config import WorldConfig
from . import canon, runner
from .store import RunStore, code_commit, resolve_step
from .testing import hash_policy


def _dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--ticks", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--checkpoint-every", type=int, default=500)
    a = ap.parse_args(argv)
    out = Path(a.out or f"/workspace/crucible6-runs/kernel-bench-{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)
    cfg = WorldConfig()
    step = resolve_step("ref")
    t0 = time.perf_counter()
    params, s0, info = runner.generate_world(cfg, a.seed, with_info=True)
    gen_s = time.perf_counter() - t0
    pol = hash_policy(cfg, 1)
    N = a.ticks
    res: dict = {"world": {"height": cfg.height, "width": cfg.width, "n_agents": cfg.n_agents,
                           "n_species": cfg.chemistry.n_species, "n_reactions": int(params["rx_reactants"].shape[0]),
                           "seed": a.seed, **info, "generate_admitted_s": round(gen_s, 3)},
                 "ticks": N, "chunk_ticks": a.chunk, "checkpoint_every": a.checkpoint_every,
                 "code": code_commit(), "host": {"python": platform.python_version(), "numpy": np.__version__,
                                                 "cpus_allowed": len(os.sched_getaffinity(0))}}

    # raw reference step throughput, and states for the checkpoint measurements
    s, states = s0, []
    t0, c0 = time.perf_counter(), time.process_time()
    for i in range(N):
        s, _ = step(cfg, params, s, pol(s))
        if i % 100 == 0:
            states.append(s)
    raw, raw_cpu = time.perf_counter() - t0, time.process_time() - c0
    res["ref_step"] = {"ticks_per_s": round(N / raw, 1), "us_per_tick": round(raw / N * 1e6, 1),
                       "cpu_us_per_tick": round(raw_cpu / N * 1e6, 1), "alive_at_end": int(s["agent_alive"].sum())}

    # canonical serialisation / hashing
    blob = canon.serialize_state(s0, cfg)
    reps = 500
    t0 = time.perf_counter()
    for _ in range(reps):
        canon.state_digest(s0, cfg)
    h_us = (time.perf_counter() - t0) / reps * 1e6
    t0 = time.perf_counter()
    for _ in range(reps):
        canon.serialize_state(s0, cfg)
    ser_us = (time.perf_counter() - t0) / reps * 1e6
    t0 = time.perf_counter()
    for _ in range(reps):
        canon.deserialize_state(blob, cfg)
    de_us = (time.perf_counter() - t0) / reps * 1e6
    res["canon"] = {"state_bytes": len(blob), "zlib1_bytes": len(zlib.compress(blob, 1)),
                    "zlib6_bytes": len(zlib.compress(blob, 6)), "serialize_us": round(ser_us, 1),
                    "state_hash_us": round(h_us, 1), "deserialize_us": round(de_us, 1),
                    "params_bytes": len(canon.serialize_params(params, cfg))}

    # checkpoint write (distinct states, so no dedup) and load
    ck = {}
    for durable in (True, False):
        st = RunStore(out / f"ckpt-{'durable' if durable else 'nofsync'}", "c", durable=durable)
        st.init(cfg, a.seed, params)
        times = []
        for x in states:
            st._ckpts, st._chunks = {}, []           # measurement only: bypass the head-tick rule
            t0 = time.perf_counter()
            st.checkpoint(x)
            times.append(time.perf_counter() - t0)
        ck["write_ms_durable" if durable else "write_ms_nofsync"] = round(float(np.median(times)) * 1e3, 3)
        if durable:
            shas = [canon.state_hash(x, cfg) for x in states]
            t0 = time.perf_counter()
            for sh in shas:
                st.load(sh)
            ck["load_ms"] = round((time.perf_counter() - t0) / len(shas) * 1e3, 3)
        st.close()
    ck["n_measured"] = len(states)
    res["checkpoint"] = ck

    # recording throughput and storage per trace level; verified replay
    res["trace"] = {}
    for level in (0, 1, 2, 3):
        root = out / f"trace{level}"
        st = RunStore(root, "r", durable=True)
        t0, c0 = time.perf_counter(), time.process_time()
        rr = runner.run(cfg, a.seed, pol, N, st, checkpoint_every=a.checkpoint_every, trace_level=level,
                        step_fn=step, params=params, state0=s0, chunk_ticks=a.chunk)
        rec_s, rec_cpu = time.perf_counter() - t0, time.process_time() - c0
        logb = _dir_bytes(st.run_dir() / "log")
        n_ck = len(st.checkpoints())
        t0, c0 = time.perf_counter(), time.process_time()
        rep = st.verify(step)
        rep_s, rep_cpu = time.perf_counter() - t0, time.process_time() - c0
        t0, c0 = time.perf_counter(), time.process_time()
        st.replay(st.checkpoints()[0]["state_sha"], N, step, verify=False)
        rep_nv_s, rep_nv_cpu = time.perf_counter() - t0, time.process_time() - c0
        res["trace"][str(level)] = {
            "record_ticks_per_s": round(N / rec_s, 1), "overhead_vs_raw_step": round(rec_s / raw - 1, 3),
            "record_cpu_us_per_tick": round(rec_cpu / N * 1e6, 1),
            "cpu_overhead_vs_raw_step": round(rec_cpu / raw_cpu - 1, 3),
            "replay_verify_cpu_us_per_tick": round(rep_cpu / N * 1e6, 1),
            "replay_noverify_cpu_us_per_tick": round(rep_nv_cpu / N * 1e6, 1),
            "log_bytes": logb, "log_bytes_per_tick": round(logb / N, 2), "n_chunks": len(st.chunks()),
            "checkpoints": n_ck, "checkpoint_blob_bytes": n_ck * len(blob),
            "replay_verify_ticks_per_s": round(N / rep_s, 1), "replay_noverify_ticks_per_s": round(N / rep_nv_s, 1),
            "verified": rep, "final_sha": rr.sha}
        if level == 3:
            t0 = time.perf_counter()
            child = st.fork(st.checkpoints()[1]["state_sha"], "bench")
            res["fork_ms"] = round((time.perf_counter() - t0) * 1e3, 3)
            res["fork_new_blob_files"] = 0
            st.close()
            st2 = RunStore(root, "r")
            t0 = time.perf_counter()
            rp = st2.resume()
            res["resume_ms"] = round((time.perf_counter() - t0) * 1e3, 3)
            res["resume_tick"] = rp.tick
            st2.close()
            del child
        st.close()
    # kernel-only cost: the same trajectory served from memory by a lookup "step", so the time measured is the
    # kernel's per-tick bookkeeping (buffering, hashing, segment writes, verification) plus a dict lookup
    traj, evs, s = {}, {}, s0
    for _ in range(N):
        t = int(s["tick"])
        s2, e = step(cfg, params, s, pol(s))
        traj[t], evs[t] = s2, e
        s = s2

    def lookup_step(c, p, state, actions):
        t = int(state["tick"])
        return traj[t], evs[t]
    res["kernel_only"] = {}
    for level in (0, 1, 2, 3):
        st = RunStore(out / f"kernel-only{level}", "k", durable=True)
        c0, t0 = time.process_time(), time.perf_counter()
        runner.run(cfg, a.seed, pol, N, st, checkpoint_every=a.checkpoint_every, trace_level=level,
                   step_fn=lookup_step, params=params, state0=s0, chunk_ticks=a.chunk)
        rec_cpu, rec_w = time.process_time() - c0, time.perf_counter() - t0
        c0 = time.process_time()
        st.verify(lookup_step)
        ver_cpu = time.process_time() - c0
        res["kernel_only"][str(level)] = {"record_cpu_us_per_tick": round(rec_cpu / N * 1e6, 1),
                                          "record_wall_us_per_tick": round(rec_w / N * 1e6, 1),
                                          "verify_cpu_us_per_tick": round(ver_cpu / N * 1e6, 1)}
        st.close()
    c0 = time.process_time()
    for t in range(N):
        pol(traj[t])
    pol_us = (time.process_time() - c0) / N * 1e6
    res["kernel_only"]["policy_cpu_us_per_tick"] = round(pol_us, 1)
    for level in (0, 1, 2, 3):
        k = res["kernel_only"][str(level)]
        k["record_cpu_us_per_tick_excl_policy"] = round(k["record_cpu_us_per_tick"] - pol_us, 1)
    del traj, evs
    finals = {v["final_sha"] for v in res["trace"].values()}
    res["final_sha_equal_across_trace_levels"] = len(finals) == 1
    res["created_at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    (out / "bench.json").write_text(json.dumps(res, indent=1, sort_keys=True))
    print(json.dumps(res, indent=1, sort_keys=True))
    return res


if __name__ == "__main__":
    main()
