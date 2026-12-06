"""E12 procedure: experiments resume reproducibly after process interruption (SIGKILL).

Each run is a recorded world experiment executed as a separate OS process (``python -m crucible6.evalx.proc_e12
job ...``): ``kernel.runner`` on the reference backend, trace level 3, durable (fsynced) writes, and a stateful
learner (``policies.OnlineLearner``) checkpointed beside the world. An uninterrupted reference execution of the same
command is compared with an execution that is SIGKILLed 2-3 times at preregistered random points, then re-invoked
with the identical command until it completes. Kill kinds: external (the orchestrator watches the store's committed
progress and kills at a random target tick plus a random 0-30 ms delay, i.e. at an arbitrary point of the process's
work) and internal (the job kills itself at the k-th occurrence of a write-protocol stage: between a chunk's payload
files and its commit record, between checkpoint blobs and their record, right after a commit; or mid-tick between
the policy call and the transition). Criteria: crucible6/evidence/PROCEDURES.md (E12).
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .. import rng
from . import provenance as P
from . import worlds as W
from .common import Context, _safe_call, criterion, jsonl_write, load_world, save_world

VERSION = "E12/v1"
FULL = {"counts": {"default": 6, "dense": 3, "ood_chem": 3}, "ticks": 1500, "checkpoint_every": 100,
        "chunk_ticks": 25}
PILOT = {"counts": {"default": 2, "dense": 1, "ood_chem": 1}, "ticks": 1500, "checkpoint_every": 100,
         "chunk_ticks": 25}
QUICK = {"counts": {"default": 1, "dense": 1}, "ticks": 200, "checkpoint_every": 40, "chunk_ticks": 10}
PLANS = {"full": FULL, "pilot": PILOT, "quick": QUICK}
APPEND_STAGES = ("append:actions_written", "append:events_written", "append:hashes_written", "append:committed")
CKPT_STAGES = ("checkpoint:blobs_written", "checkpoint:committed")
INTERNAL_KINDS = APPEND_STAGES + CKPT_STAGES + ("mid_tick",)
KILL_ENV = "CRUCIBLE6_E12_KILL"
LEARNER_SEED_OFFSET = 307


def u(seed: int, k: int) -> float:
    """Preregistered uniform in [0, 1): hash4(seed, 0, STREAM_LEARNER, 10_000_000 + k) / 2**32."""
    return int(rng.hash4(np, np.uint32(seed & 0xFFFFFFFF), np.int64(0), rng.STREAM_LEARNER,
                         np.uint32(10_000_000 + k))) / 4294967296.0


def kill_plan(seed: int) -> list[dict]:
    """2 or 3 kills: one external and one internal in hash-chosen order, plus (half of the runs) a third of a
    hash-chosen kind. Positions are fractions of the REMAINING run at the time of each attempt."""
    n = 2 + int(u(seed, 0) * 2)
    kinds = ["external", "internal"] if u(seed, 1) < 0.5 else ["internal", "external"]
    if n == 3:
        kinds.append("external" if u(seed, 2) < 0.5 else "internal")
    plan = []
    for j, kind in enumerate(kinds):
        k = {"mode": kind, "frac": u(seed, 10 + j)}
        if kind == "external":
            k["delay_s"] = round(0.030 * u(seed, 20 + j), 4)
        else:
            k["stage"] = INTERNAL_KINDS[int(u(seed, 30 + j) * len(INTERNAL_KINDS))]
        plan.append(k)
    return plan


# ---------------------------------------------------------------------- the job (separate process)
def job_main(argv) -> int:
    from ..kernel import runner
    from ..kernel import store as st
    from .policies import OnlineLearner
    root, run_id, world, config = argv[0], argv[1], argv[2], argv[3]
    seed, ticks, ckpt, chunk, lseed = (int(x) for x in argv[4:9])
    cfg = W.CONFIGS[config]
    params, state0 = load_world(Path(world), cfg)
    L = OnlineLearner(cfg, params, lseed)
    policy = L.act
    kill = os.environ.get(KILL_ENV, "")

    def die():
        os.kill(os.getpid(), signal.SIGKILL)
    if kill.startswith("tick:"):
        T = int(kill.split(":")[1])

        def policy(state):
            if int(state["tick"]) == T:
                die()
            return L.act(state)
    elif kill.startswith("stage:"):
        name, k = kill.split(":", 1)[1].rsplit(":", 1)
        k, seen = int(k), [0]

        def hook(stage):
            if stage == name:
                seen[0] += 1
                if seen[0] == k:
                    die()
        st._FAULT_HOOK = hook
    store = st.RunStore(root, run_id)
    res = runner.run(cfg, seed, policy, ticks, store, checkpoint_every=ckpt, trace_level=3, params=params,
                     state0=state0, chunk_ticks=chunk, save_learner=L.save, load_learner=L.load,
                     meta={"procedure": VERSION})
    ck = store.latest_checkpoint()
    print(json.dumps({"tick": res.tick, "sha": res.sha, "history": res.history_digest,
                      "resumed_from": res.resumed_from, "learner_sha": ck.get("learner_sha"), "pid": os.getpid()}))
    return 0


# ---------------------------------------------------------------------- orchestration
def _progress(run_dir: Path, chunk: int) -> int:
    """Committed progress (ticks) visible in a run directory: last chunk record's tick0 + chunk, -1 if none."""
    d = run_dir / "log"
    if not d.is_dir():
        return -1
    best = -1
    for p in d.iterdir():
        n = p.name
        if n.endswith(".json") and not n.startswith(".") and n[:-5].isdigit():
            best = max(best, int(n[:-5]) + chunk)
    return best


def _last_ckpt(run_dir: Path) -> int:
    d = run_dir / "checkpoints"
    ticks = [int(p.name[:-5]) for p in d.glob("*.json") if not p.name.startswith(".") and p.name[:-5].isdigit()] \
        if d.is_dir() else []
    return max(ticks) if ticks else 0


def run_task(task: dict) -> dict:
    raw = Path(task["raw_dir"])
    cfg_name, seed, T = task["config"], task["seed_used"], task["ticks"]
    ck, ch = task["checkpoint_every"], task["chunk_ticks"]
    world = raw / task["world_file"]
    lseed = (seed + LEARNER_SEED_OFFSET) & 0xFFFFFFFF
    base = raw / "stores" / f"{cfg_name}-{seed}"
    env = dict(os.environ, PYTHONPATH=str(P.PKG_DIR.parent))
    env.pop(KILL_ENV, None)

    def cmd(root):
        return [sys.executable, "-m", "crucible6.evalx.proc_e12", "job", str(root), "run", str(world), cfg_name,
                str(seed), str(T), str(ck), str(ch), str(lseed)]
    out = {"config": cfg_name, "seed_used": seed, "ticks": T, "store_base": str(base.relative_to(raw)),
           "plan": task["plan"], "attempts": []}
    t0 = time.time()
    r = subprocess.run(cmd(base / "ref"), capture_output=True, text=True, env=env, timeout=3600)
    out["reference"] = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {
        "error": r.stderr[-2000:]}
    out["reference_wall_s"] = round(time.time() - t0, 2)
    run_dir = base / "int" / "runs" / "run"
    for k in task["plan"]:
        start = _last_ckpt(run_dir) if run_dir.exists() else 0
        remaining = T - start
        att = {"kill": k, "resume_point_before": start}
        e = dict(env)
        target = None
        if k["mode"] == "internal":
            if k["stage"] == "mid_tick":
                target = start + 1 + int(k["frac"] * max(1, remaining - 1))
                e[KILL_ENV] = f"tick:{target}"
            else:
                occ = remaining // ch if k["stage"] in APPEND_STAGES else remaining // ck
                kk = 1 + int(k["frac"] * max(1, int(0.9 * occ)))
                e[KILL_ENV] = f"stage:{k['stage']}:{kk}"
            att["kill_env"] = e[KILL_ENV]
            p = subprocess.Popen(cmd(base / "int"), env=e, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            so, se = p.communicate(timeout=3600)
            att["progress_at_kill"] = _progress(run_dir, ch)
        else:
            target = start + int(k["frac"] * remaining)
            att["target_tick"] = target
            p = subprocess.Popen(cmd(base / "int"), env=e, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            while p.poll() is None and _progress(run_dir, ch) < target:
                time.sleep(0.002)
            if p.poll() is None:
                time.sleep(k["delay_s"])
                att["progress_at_kill"] = _progress(run_dir, ch)
                p.send_signal(signal.SIGKILL)
            so, se = p.communicate(timeout=3600)
        att["returncode"] = p.returncode
        att["checkpoint_after"] = _last_ckpt(run_dir) if run_dir.exists() else 0
        killed = p.returncode == -signal.SIGKILL
        # landed = killed while the recorded run was still incomplete (its final checkpoint not yet committed)
        att["landed"] = killed and att["checkpoint_after"] < T
        att["killed_after_final_checkpoint"] = killed and att["checkpoint_after"] >= T
        att["completed_anyway"] = p.returncode == 0
        att["stderr_tail"] = (se or "")[-500:] if p.returncode not in (0, -signal.SIGKILL) else ""
        out["attempts"].append(att)
    t1 = time.time()
    r = subprocess.run(cmd(base / "int"), capture_output=True, text=True, env=env, timeout=3600)
    out["final_attempt_returncode"] = r.returncode
    out["interrupted_final"] = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {
        "error": r.stderr[-2000:]}
    out["final_wall_s"] = round(time.time() - t1, 2)
    # comparisons
    from ..kernel.store import RunStore
    ref, fin = out["reference"], out["interrupted_final"]
    rd_ref = base / "ref" / "runs" / "run"
    cmp = {"final_hash_equal": "sha" in ref and ref.get("sha") == fin.get("sha"),
           "history_equal": "history" in ref and ref.get("history") == fin.get("history"),
           "learner_equal": ref.get("learner_sha") is not None and ref.get("learner_sha") == fin.get("learner_sha"),
           "tick": fin.get("tick")}
    for sub in ("log", "checkpoints"):
        a = P.tree_digest(rd_ref / sub)
        b = P.tree_digest(run_dir / sub)
        cmp[f"{sub}_identical"] = a == b
        cmp[f"{sub}_files"] = a["files"]
    ab = run_dir / "abandoned"
    cmp["abandoned_files"] = sum(1 for p in ab.rglob("*") if p.is_file()) if ab.exists() else 0
    blobs_ref = {p.name for p in (base / "ref" / "blobs").iterdir()}
    blobs_int = {p.name for p in (base / "int" / "blobs").iterdir()}
    cmp["blobs_missing_vs_reference"] = len(blobs_ref - blobs_int)
    cmp["blobs_extra_vs_reference"] = len(blobs_int - blobs_ref)
    try:
        s = RunStore(base / "int", "run")
        v = s.verify()
        s.close()
        cmp["verify"] = {"ok": True, "ticks": v["ticks"], "tick_hashes": v["tick_hashes"],
                         "checkpoints": v["checkpoints"]}
    except Exception as ex:                                  # noqa: BLE001 - reported
        cmp["verify"] = {"ok": False, "error": repr(ex)[:500]}
    out["compare"] = cmp
    out["wall_s"] = round(time.time() - t0, 2)
    return out


def _gen_task(task: dict) -> dict:
    w = W.generate(task["config"], task["seed"])
    path = os.path.join(task["raw_dir"], "worlds", f"{task['config']}-{w['info']['seed_used']}.npz")
    save_world(path, w["params"], w["state0"])
    return dict(w["info"], world_file=os.path.relpath(path, task["raw_dir"]))


def _safe_run(task):
    return _safe_call((run_task, task))


def run(ctx: Context) -> dict:
    plan = PLANS[ctx.scale]
    seeds = W.world_seeds("E12", plan["counts"], pilot=ctx.pilot)
    os.makedirs(os.path.join(ctx.raw_dir, "worlds"), exist_ok=True)
    gen = W.pool_map(_safe_call, [(_gen_task, {"config": n, "seed": s, "raw_dir": str(ctx.raw_dir)})
                                  for n, s in seeds], ctx.procs)
    failures = [g for g in gen if "error" in g]
    infos = [g for g in gen if "error" not in g]
    tasks = [dict(raw_dir=str(ctx.raw_dir), config=g["config"], seed_used=g["seed_used"], world_file=g["world_file"],
                  ticks=plan["ticks"], checkpoint_every=plan["checkpoint_every"], chunk_ticks=plan["chunk_ticks"],
                  plan=kill_plan(g["seed_used"])) for g in infos]
    ctx.log(f"E12: {len(tasks)} runs x {plan['ticks']} ticks, {sum(len(t['plan']) for t in tasks)} planned kills, "
            f"{min(ctx.procs, max(1, len(tasks)))} concurrent")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=min(ctx.procs, max(1, len(tasks)))) as ex:
        res = list(ex.map(_safe_run, tasks))
    ctx.log(f"E12: runs done in {time.time() - t0:.0f} s")
    failures += [r for r in res if "error" in r]
    rows = [r for r in res if "error" not in r]
    jsonl_write(ctx.path("worlds.jsonl"), infos)
    jsonl_write(ctx.path("runs.jsonl"), rows)
    jsonl_write(ctx.path("failures.jsonl"), failures)
    atts = [a for r in rows for a in r["attempts"]]
    landed = [a for a in atts if a["landed"]]
    land_ext = sum(1 for a in landed if a["kill"]["mode"] == "external")
    land_int = sum(1 for a in landed if a["kill"]["mode"] == "internal")
    every_run_landed = all(any(a["landed"] for a in r["attempts"]) for r in rows)
    n = len(rows)
    expect = len(seeds)
    full = ctx.scale == "full"
    min_runs, min_landed, min_each = (10, 20, 8) if full else (expect, 1, 0)

    def cnt(fn):
        return sum(1 for r in rows if fn(r["compare"]))
    hash_ok = cnt(lambda c: c["final_hash_equal"] and c["tick"] == plan["ticks"])
    hist_ok = cnt(lambda c: c["history_equal"] and c["learner_equal"])
    bytes_ok = cnt(lambda c: c["log_identical"] and c["checkpoints_identical"] and c["blobs_missing_vs_reference"] == 0)
    ver_ok = cnt(lambda c: c["verify"]["ok"])
    criteria = [
        criterion("E12.C1", f">= {min_runs} runs, each interrupted by >= 1 SIGKILL that landed before completion; "
                            f">= {min_landed} landed kills in total, >= {min_each} external (random time) and "
                            f">= {min_each} internal (write-protocol stage or mid-tick)",
                  {"runs": min_runs, "landed": min_landed, "external": min_each, "internal": min_each},
                  {"runs": n, "planned_kills": len(atts), "landed": len(landed), "external": land_ext,
                   "internal": land_int, "every_run_landed": every_run_landed, "failed_units": len(failures)},
                  n >= min_runs and n == expect and every_run_landed and len(landed) >= min_landed and
                  land_ext >= min_each and land_int >= min_each and not failures),
        criterion("E12.C2", "every interrupted run, re-invoked with the identical command, completes with the "
                            "uninterrupted run's final state hash", f"{expect}/{expect}", f"{hash_ok}/{n}",
                  hash_ok == expect),
        criterion("E12.C3", "history digest (hash-chained log) and final learner state equal the uninterrupted run",
                  f"{expect}/{expect}", f"{hist_ok}/{n}", hist_ok == expect),
        criterion("E12.C4", "the committed log and checkpoint directories are byte-identical to the uninterrupted "
                            "run's (abandoned tails set aside), no referenced blob missing", f"{expect}/{expect}",
                  f"{bytes_ok}/{n}", bytes_ok == expect),
        criterion("E12.C5", "every resumed run passes a full verified replay (every tick's state hash)",
                  f"{expect}/{expect}", f"{ver_ok}/{n}", ver_ok == expect),
    ]
    metrics = {"runs": n, "planned_kills": len(atts), "landed_kills": len(landed), "landed_external": land_ext,
               "landed_internal": land_int,
               "landed_by_kind": {kk: sum(1 for a in landed if a["kill"].get("stage", "external") == kk)
                                  for kk in ("external",) + INTERNAL_KINDS},
               "killed_after_final_checkpoint": sum(1 for a in atts if a["killed_after_final_checkpoint"]),
               "kills_that_missed": sum(1 for a in atts if a["completed_anyway"]),
               "abandoned_files_total": int(sum(r["compare"]["abandoned_files"] for r in rows)),
               "per_run": [{"config": r["config"], "seed_used": r["seed_used"],
                            "kills": [{"mode": a["kill"]["mode"], "stage": a["kill"].get("stage"),
                                       "target": a.get("target_tick") or a.get("kill_env"),
                                       "landed": a["landed"], "progress_at_kill": a.get("progress_at_kill"),
                                       "resume_point_before": a["resume_point_before"]} for a in r["attempts"]],
                            "final_hash_equal": r["compare"]["final_hash_equal"],
                            "bytes_identical": r["compare"]["log_identical"] and r["compare"]["checkpoints_identical"],
                            "verify_ok": r["compare"]["verify"]["ok"]} for r in rows]}
    return {"version": VERSION, "plan": plan, "config": {nm: W.CONFIGS[nm].to_json() for nm in plan["counts"]},
            "seeds": {"rule": "worlds.seed_base('E12', config) + i; gen.generate_admitted",
                      "generator_seeds": [s for _, s in seeds], "seeds_used": [g["seed_used"] for g in infos],
                      "learner_seed_rule": "seed_used + 307", "kill_plan_rule": "proc_e12.kill_plan(seed_used)"},
            "metrics": metrics, "criteria": criteria,
            "failures": [{"unit": f.get("arg"), "error": f["error"][-2000:]} for f in failures]}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "job":
        sys.exit(job_main(sys.argv[2:]))
    raise SystemExit("usage: python -m crucible6.evalx.proc_e12 job ROOT RUN WORLD CONFIG SEED TICKS CKPT CHUNK LSEED")
