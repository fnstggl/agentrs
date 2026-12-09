"""Paired impact study of CAM adapter 6.0 (epoch-aligned segments) vs 5.0 (the Phase 2 pilot's, stale chunks after
deaths): same learner seed, same worlds, same harness, CAM-baseline otherwise unchanged (WS-CAM R1, C6-CAM-1;
docs/CAM_ADAPTER.md 3.5b). DEVELOPMENT data only, never confirmatory.

    run:  taskset -c 32,88 env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 PYTHONPATH=src \
              CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
              XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" \
              python bench/cam_chunks_impact.py run --version 6.0 --seed 0 --threads 2 \
              --out /workspace/crucible6-runs/cam/cam4/impact/v6.0-s0
          (the same command resumes an interrupted run from its state.json and latest checkpoint)
    summarize: python bench/cam_chunks_impact.py summarize --root /workspace/crucible6-runs/cam/cam4/impact \
              --json bench/results/cam_chunks_impact_<date>.json

Worlds: the Phase 2 pilot's Family A training pool (A-mixed, 200 development train worlds, built by
experiments/discovery/phase2/phase2_pilot.py pools; a copy whose npz sha256 is checked), VecEnv jax backend, 32 world
slots x 2 agents = 64 actors, signal "intake", the configuration horizon, order "shuffle", env key 1000 + seed: the
pilot's training environment. The loop is benchmarks.runner.ObjectRunner._advance's per step: act, VecEnv.step,
split_step, observe, reset_episode_state(done), reset_trial_state(world_done), update.

Recorded (evaluator side, never passed to the learner): every agent episode's declared return (info ep_return) and
lifetime in ticks (info ep_len) at its end; per update: sl's PPO statistics (approx KL, clip fraction, mismatch, ...),
early stopping (Adam steps < planned), rows, stale rows (chunks begun before the previous update), dropped
transitions (6.0); wall time split act / env / observe / update.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

POOL_DIR = Path("/workspace/crucible6-runs/cam/cam4/pools")
POOL_SHA256 = "0cbf26b3ff08540f1bb19ad128876b439c4fdad3fcdac91f66624828d6b90a66"   # pilot manifest pool_npz_sha256
N_WORLDS = 32


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_json(p: Path, obj) -> None:
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True))
    os.replace(tmp, p)


def load_pool():
    from crucible6.env.pool import WorldPool
    from crucible6.gen import disc
    got = sha_file(POOL_DIR / "pool-train.npz")
    if got != POOL_SHA256:
        raise RuntimeError(f"pool npz sha256 {got} differs from the pilot's manifest")
    cfg = disc.family_config("A-mixed")
    return cfg, WorldPool._load(cfg, POOL_DIR, "train")


def cmd_run(a) -> None:
    import jax
    import torch
    from crucible6.env import VecEnv
    from crucible6.env.experience import EpisodeClock, split_step
    from crucible6.learners.cam_adapter import CamAdapter
    from crucible6.learners.interface import UpdateBudget

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sp, ck = out / "state.json", out / "learner.ckpt"
    st = json.loads(sp.read_text()) if sp.exists() else None
    if st and st.get("done"):
        print("already done", flush=True)
        return
    cfg, pool = load_pool()
    L = CamAdapter("CAM-baseline", overrides={"threads": a.threads}, impl="fast", adapter_version=a.version)
    L.initialize(cfg, a.seed)
    segment = 0
    prior = {"wall_s": 0.0, "cpu_s": 0.0, "timers_s": {"act": 0.0, "env": 0.0, "observe": 0.0, "update": 0.0}}
    if st:                                    # resume: learner from its latest checkpoint, a fresh env segment
        if st.get("ckpt_sha256"):
            blob = ck.read_bytes()
            if hashlib.sha256(blob).hexdigest() != st["ckpt_sha256"]:
                raise RuntimeError("checkpoint bytes differ from state.json")
            L.load_checkpoint(blob)
            segment = st["segment"] + 1
            prior = st.get("at_ckpt") or prior        # wall / CPU / timers up to the checkpoint (resumed runs)
            for f in ("updates.jsonl", "episodes.jsonl"):      # drop rows logged after the checkpoint
                rows = [ln for ln in (out / f).read_text().splitlines() if json.loads(ln)["run_transitions"] <=
                        st["ckpt_transitions"]]
                (out / f).write_text("".join(r + "\n" for r in rows))
            n_tr, n_steps = st["ckpt_transitions"], st["ckpt_env_steps"]
        else:
            st = None
    if not st:
        for f in ("updates.jsonl", "episodes.jsonl"):
            (out / f).write_text("")
        n_tr, n_steps = 0, 0
    st = {"version": a.version, "seed": a.seed, "threads": a.threads, "budget": a.transitions, "segment": segment,
          "pool_npz_sha256": POOL_SHA256, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
          "resume_command": " ".join([sys.executable] + sys.argv), "done": False, "development": True,
          "ckpt_sha256": (st or {}).get("ckpt_sha256"), "ckpt_transitions": (st or {}).get("ckpt_transitions"),
          "ckpt_env_steps": (st or {}).get("ckpt_env_steps"), "at_ckpt": (st or {}).get("at_ckpt"),
          "cpus": sorted(os.sched_getaffinity(0)),
          "torch_threads": torch.get_num_threads(), "allocator": L.describe_architecture()["allocator"]}
    atomic_json(sp, st)
    env = VecEnv(cfg, "jax", n_worlds=N_WORLDS, mode="intake", pool=pool, horizon=cfg.horizon, order="shuffle")
    obs = env.reset(jax.random.PRNGKey(1000 + a.seed + 7919 * segment))
    clock = EpisodeClock(N_WORLDS, env.horizon)
    A = env.n_agents
    L.reset_episode_state(np.ones(N_WORLDS * A, bool))
    tm = {"act": 0.0, "env": 0.0, "observe": 0.0, "update": 0.0}
    t_start, cpu0 = time.time(), time.process_time()
    fu, fe = open(out / "updates.jsonl", "a"), open(out / "episodes.jsonl", "a")
    next_ck = ((n_tr // a.ckpt_every) + 1) * a.ckpt_every
    while n_tr < a.transitions:
        t0 = time.perf_counter()
        act = L.act(obs)
        t1 = time.perf_counter()
        nxt, r, done, info = env.step(np.asarray(act.physical_action_id))
        hh = clock.step(info["world_done"])
        tr, ev = split_step(obs, act, nxt, r, done, info, hh)
        t2 = time.perf_counter()
        L.observe(tr)
        L.reset_episode_state(np.asarray(done, bool).reshape(-1))
        wd = np.asarray(info["world_done"], bool)
        if wd.any():
            L.reset_trial_state(np.repeat(wd, A))
        t3 = time.perf_counter()
        n_act = int(np.asarray(tr.active).sum())
        n_tr += n_act
        n_steps += 1
        epd = np.asarray(info["ep_done"], bool)
        if epd.any():                          # evaluator-side statistics (never reach the learner)
            fe.write(json.dumps({"run_transitions": n_tr, "env_steps": n_steps,
                                 "ep_return": np.asarray(info["ep_return"])[epd].round(5).tolist(),
                                 "ep_len": np.asarray(info["ep_len"])[epd].astype(int).tolist(),
                                 "terminated": np.asarray(tr.terminated, bool)[epd].tolist()}) + "\n")
        rep = L.update(UpdateBudget())
        t4 = time.perf_counter()
        tm["act"] += t1 - t0
        tm["env"] += t2 - t1
        tm["observe"] += t3 - t2
        tm["update"] += t4 - t3
        if rep.performed:
            m = rep.metrics
            fu.write(json.dumps({"run_transitions": n_tr, "env_steps": n_steps,
                                 "wall_s": round(prior["wall_s"] + time.time() - t_start, 2), "segment": segment,
                                 "gradient_updates": rep.gradient_updates, "consumed": rep.consumed_transitions,
                                 "replayed": rep.replayed_transitions, "update_s": round(t4 - t3, 3),
                                 "inactive_rollbacks": L.counters["inactive_rollbacks"],
                                 "segment_dropped_transitions": L.counters.get("segment_dropped_transitions"),
                                 **{k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in m.items()}})
                     + "\n")
            fu.flush()
            fe.flush()
            if n_tr >= next_ck and L.buffered_steps() == 0:
                blob = L.save_checkpoint()
                tmp = ck.with_suffix(".tmp")
                tmp.write_bytes(blob)
                os.replace(tmp, ck)
                st.update(ckpt_sha256=hashlib.sha256(blob).hexdigest(), ckpt_transitions=n_tr, ckpt_env_steps=n_steps,
                          ckpt_bytes=len(blob), at_ckpt={
                              "wall_s": prior["wall_s"] + time.time() - t_start,
                              "cpu_s": prior["cpu_s"] + time.process_time() - cpu0,
                              "timers_s": {k: prior["timers_s"][k] + v for k, v in tm.items()}})
                atomic_json(sp, st)
                next_ck = ((n_tr // a.ckpt_every) + 1) * a.ckpt_every
        obs = nxt
    fu.close()
    fe.close()
    blob = L.save_checkpoint()
    st.update(done=True, transitions=n_tr, env_steps=n_steps, wall_s=round(prior["wall_s"] + time.time() - t_start, 1),
              cpu_s=round(prior["cpu_s"] + time.process_time() - cpu0, 1),
              timers_s={k: round(prior["timers_s"][k] + v, 1) for k, v in tm.items()},
              counters=dict(L.counters), final_ckpt_sha256=hashlib.sha256(blob).hexdigest(),
              final_ckpt_bytes=len(blob), architecture_adapter_version=L.describe_architecture()["adapter_version"],
              segment_collection=L.describe_architecture()["segment_collection"],
              finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    if ck.exists():                            # resume-only intermediate: its hash stays in state.json
        st["deleted_ckpt"] = {"sha256": st.get("ckpt_sha256"), "transitions": st.get("ckpt_transitions"),
                              "reason": "resume-only intermediate of a completed development run"}
        ck.unlink()
    atomic_json(sp, st)
    print(json.dumps({k: st[k] for k in ("version", "seed", "transitions", "wall_s", "timers_s")}), flush=True)


# ------------------------------------------------------------------------------------------------ summary
def _rows(p: Path) -> list:
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()] if p.exists() else []


def summarize_run(d: Path, bin_size: int, budget: int) -> dict:
    st = json.loads((d / "state.json").read_text())
    ups, eps = _rows(d / "updates.jsonl"), _rows(d / "episodes.jsonl")
    edges = list(range(0, budget + bin_size, bin_size))
    curve = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        rets, lens, term = [], [], []
        for e in eps:
            if lo < e["run_transitions"] <= hi:
                rets += e["ep_return"]
                lens += e["ep_len"]
                term += e["terminated"]
        us = [u for u in ups if lo < u["run_transitions"] <= hi]
        curve.append({"bin": [lo, hi], "episodes": len(rets),
                      "return_mean": float(np.mean(rets)) if rets else None,
                      "lifetime_mean": float(np.mean(lens)) if lens else None,
                      "died_fraction": float(np.mean(term)) if term else None,
                      "updates": len(us), "kl_mean": float(np.mean([u["kl"] for u in us])) if us else None,
                      "clipfrac_mean": float(np.mean([u["clipfrac"] for u in us])) if us else None,
                      "early_stop_rate": float(np.mean([u["early_stopped"] for u in us])) if us else None,
                      "mismatch_max": float(np.max([u["mismatch"] for u in us])) if us else None,
                      "stale_row_fraction": float(sum(u["stale_rows"] for u in us) / max(1, sum(u["rows"] for u in us)))
                      if us else None})
    allr = [x for e in eps for x in e["ep_return"]]
    alll = [x for e in eps for x in e["ep_len"]]
    tot_rows = sum(u["rows"] for u in ups)
    mism = [u["mismatch"] for u in ups]
    learned = sum(u["consumed"] for u in ups)
    n_tr = st.get("transitions") or (ups[-1]["run_transitions"] if ups else 0)
    first_stale = next((i + 1 for i, u in enumerate(ups) if u["stale_rows"] > 0), None)
    half = [e for e in eps if e["run_transitions"] > budget // 2]
    out = {
        "version": st["version"], "seed": st["seed"], "done": st["done"], "transitions": n_tr,
        "env_steps": st.get("env_steps"), "wall_s": st.get("wall_s"), "cpu_s": st.get("cpu_s"),
        "timers_s": st.get("timers_s"), "cpus": st.get("cpus"), "torch_threads": st.get("torch_threads"),
        "allocator": st.get("allocator"),
        "throughput_observed_per_s": (n_tr / st["wall_s"]) if st.get("wall_s") else None,
        "throughput_learned_per_s": (learned / st["wall_s"]) if st.get("wall_s") else None,
        "updates": len(ups), "gradient_updates": sum(u["gradient_updates"] for u in ups),
        "rows_per_update": {"mean": float(np.mean([u["rows"] for u in ups])) if ups else None,
                            "min": min((u["rows"] for u in ups), default=None),
                            "max": max((u["rows"] for u in ups), default=None)},
        "learned_transitions": learned, "learned_fraction": learned / max(1, n_tr),
        "dropped_transitions": sum(u.get("discarded_transitions") or 0 for u in ups),
        "stale_rows": sum(u["stale_rows"] for u in ups), "stale_row_fraction": sum(u["stale_rows"] for u in ups) /
        max(1, tot_rows), "updates_with_stale_rows": sum(u["stale_rows"] > 0 for u in ups),
        "first_update_with_stale_rows": first_stale,
        "max_updates_spanned": max((u["max_updates_spanned"] for u in ups), default=None),
        "mismatch": {"max": max(mism, default=None), "median": float(np.median(mism)) if mism else None,
                     "updates_above_1e-6": sum(m > 1e-6 for m in mism)},
        "kl_mean": float(np.mean([u["kl"] for u in ups])) if ups else None,
        "clipfrac_mean": float(np.mean([u["clipfrac"] for u in ups])) if ups else None,
        "early_stop_rate": float(np.mean([u["early_stopped"] for u in ups])) if ups else None,
        "epoch_env_steps": {"mean": float(np.mean([u["epoch_training_steps"] for u in ups])),
                            "max": max(u["epoch_training_steps"] for u in ups)}
        if ups and "epoch_training_steps" in ups[0] else None,
        "episodes": len(allr), "return_mean_all": float(np.mean(allr)) if allr else None,
        "lifetime_mean_all": float(np.mean(alll)) if alll else None,
        "return_mean_second_half": float(np.mean([x for e in half for x in e["ep_return"]])) if half else None,
        "lifetime_mean_second_half": float(np.mean([x for e in half for x in e["ep_len"]])) if half else None,
        "curve": curve, "final_ckpt_sha256": st.get("final_ckpt_sha256"),
    }
    return out


def cmd_summarize(a) -> None:
    root = Path(a.root)
    runs = {d.name: summarize_run(d, a.bin, a.budget) for d in sorted(root.iterdir())
            if (d / "state.json").exists()}
    pairs = {}
    for name, r in runs.items():
        if r["version"] != "6.0":
            continue
        old = next((o for o in runs.values() if o["version"] == "5.0" and o["seed"] == r["seed"]), None)
        if old is None:
            continue
        diff = lambda k: (None if r[k] is None or old[k] is None else r[k] - old[k])   # noqa: E731
        pairs[f"seed{r['seed']}"] = {k: diff(k) for k in (
            "return_mean_all", "return_mean_second_half", "lifetime_mean_all", "lifetime_mean_second_half",
            "kl_mean", "clipfrac_mean", "early_stop_rate", "throughput_observed_per_s", "learned_fraction")}
    res = {"what": "paired development comparison, CAM adapter 6.0 (epoch-aligned) minus 5.0 (pilot, stale chunks), "
                   "CAM-baseline on the Phase 2 pilot's Family A train pool; DEVELOPMENT data, n = 2 seeds",
           "pool_npz_sha256": POOL_SHA256, "bin_transitions": a.bin, "budget": a.budget, "runs": runs,
           "paired_differences_6_minus_5": pairs}
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, sort_keys=True))
    keys = ("version", "seed", "done", "transitions", "updates", "learned_fraction", "stale_row_fraction",
            "mismatch", "kl_mean", "clipfrac_mean", "early_stop_rate", "return_mean_all", "return_mean_second_half",
            "lifetime_mean_all", "lifetime_mean_second_half", "throughput_observed_per_s")
    for name, r in runs.items():
        print(name, json.dumps({k: r[k] for k in keys}))
    print(json.dumps(pairs, indent=1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--version", required=True, choices=("5.0", "6.0"))
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--threads", type=int, default=2)
    r.add_argument("--transitions", type=int, default=200_000)
    r.add_argument("--ckpt-every", type=int, default=100_000)
    r.add_argument("--out", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--root", required=True)
    s.add_argument("--bin", type=int, default=25_000)
    s.add_argument("--budget", type=int, default=200_000)
    s.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    {"run": cmd_run, "summarize": cmd_summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
