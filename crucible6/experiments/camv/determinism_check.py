#!/usr/bin/env python
"""WS-CAMV determinism check (lead-approved, D6-112): re-run a pilot CAM run from its recorded seeds, keys and source
commit up to its first kept checkpoint and compare the checkpoint sha256 with the recorded one. EVALUATOR-SIDE; it
writes only under --out (never over the original run tree) and reads the original run record read-only.

    taskset -c 32,88 env ... python experiments/camv/determinism_check.py \\
        --c6 /path/to/crucible6@<recorded commit> --orig /workspace/crucible6-runs/camv/pilot/runs/A2/camed-A2-s0 \\
        --upto 10000 --out /workspace/crucible6-runs/camv/determinism

Everything that feeds the learner is rebuilt exactly as camv_pilot.cmd_train built it (same pool, VecEnv with the
evaluator-side ContextObserver, ConcentrationSink, RunConfig keys, harness). The one difference: the in-process frozen
evaluation is SKIPPED. Its only trace in the training learner's checkpoint is accounting (the harness ledger's
evaluation_transitions / evaluation_environment_ticks, carried in the checkpoint's experience meta), so a stub evaluator
records exactly the counts the original evaluation recorded (from the original run record) and computes nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--c6", required=True, help="crucible6 directory of a checkout at the run's recorded commit")
    ap.add_argument("--orig", required=True, help="original run directory (read-only)")
    ap.add_argument("--upto", type=int, default=10_000, help="budget target whose checkpoint is compared")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    c6 = Path(a.c6).resolve()
    sys.path.insert(0, str(c6 / "src"))
    spec = importlib.util.spec_from_file_location("camv_pilot", c6 / "experiments" / "camv" / "camv_pilot.py")
    CP = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(CP)
    from crucible6.benchmarks.runner import ObjectRunner, RunConfig, provenance
    from crucible6.env.vecenv import VecEnv

    orig = Path(a.orig)
    recs = [json.loads(x) for x in open(orig / "run_record.jsonl")]
    start = recs[0]
    rc0 = start["run_config"]
    ex = rc0["extra"]
    arm, fam, seed = ex["arm"], ex["family"], int(start["learner_seed"])
    prov = provenance()
    if prov["source_commit"] != start["source_commit"] or prov["worktree_dirty"]:
        raise SystemExit(f"checkout {prov['source_commit']} (dirty {prov['worktree_dirty']}) is not the recorded "
                         f"clean commit {start['source_commit']}")
    cks = [r for r in recs if r["record_type"] == "checkpoint"]
    evs = [r for r in recs if r["record_type"] == "evaluation"]
    target = next(c for c in cks if a.upto in c["targets"])
    before = [e for e in evs if e["at_agent_environment_transitions"] < target["agent_environment_transitions"]]

    class AccountingOnly:
        """Stub for the skipped in-process evaluation: returns the ORIGINAL evaluation's transition / tick counts
        (so the harness ledger, and hence the checkpoint's experience meta, is what the original run had) and computes
        nothing."""

        def __init__(self):
            self.by_n = {int(e["at_agent_environment_transitions"]): e for e in before}

        def __call__(self, blob, meta=None):
            n = int((meta or {}).get("agent_environment_transitions", -1))
            e = self.by_n.get(n)
            return {"checkpoint_sha256": hashlib.sha256(blob).hexdigest(),
                    "evaluation_transitions": int(e["evaluation_transitions"]) if e else 0,
                    "evaluation_environment_ticks": int(e["evaluation_environment_ticks"]) if e else 0,
                    "metrics": {"headline": {}}, "wall_s": 0.0, "skipped": "determinism check: evaluation not run"}

    pool, ws, records = CP.load_set(fam, "train")
    if ws.content_sha256() != rc0["world_distribution"]["pool_sha256"]:
        raise SystemExit("training pool differs from the recorded one")
    cfg = pool.cfg
    L = CP.make_learner(arm, cfg, seed)
    out = Path(a.out) / f"{start['run_id']}-upto{a.upto}"
    if (out / "state.json").exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True, exist_ok=True)
    rc = RunConfig(run_id=start["run_id"], out_dir=out, max_transitions=a.upto, budgets=(a.upto,), chunk=1,
                   rollout_steps=rc0["rollout_steps"], keep_checkpoints=True, world_id=rc0["world_id"],
                   world_distribution=rc0["world_distribution"], signal_mode=rc0["signal_mode"],
                   horizon=rc0["horizon"], development=True, experiment_id=rc0["experiment_id"] + "/determinism",
                   condition=rc0["condition"], env_key=rc0["env_key"], rollout_key=rc0["rollout_key"],
                   progress_every_s=300.0, extra=dict(ex, determinism_check_of=str(orig)))
    env = VecEnv(cfg, "jax", n_worlds=CP.N_SLOTS, mode=CP.MODE, pool=pool, horizon=cfg.horizon, order="shuffle",
                 step_observer=CP.ContextObserver(cfg, records))
    sink = CP.ConcentrationSink(start["run_id"], out, L)
    H = CP.make_harness_class(ObjectRunner)(L, env, rc, evaluator=AccountingOnly(), evaluator_stream=sink)
    H.setup(arm=arm, fam=fam, seed=seed, state_path=out / "state.json", resume_cmd="(determinism check)", extra=ex)
    H.run()
    st = json.loads((out / "state.json").read_text())
    got = {int(c["agent_environment_transitions"]): c["checkpoint_sha256"] for c in st["checkpoints"]}
    want = {int(c["agent_environment_transitions"]): c["checkpoint_sha256"] for c in cks
            if int(c["agent_environment_transitions"]) <= int(target["agent_environment_transitions"])}
    res = {"original_run": str(orig), "source_commit": start["source_commit"], "arm": arm, "family": fam,
           "seed": seed, "upto": a.upto, "evaluation": "skipped (accounting counts replayed from the original record)",
           "checkpoints": {str(n): {"recorded": want.get(n), "rerun": got.get(n),
                                    "bit_identical": want.get(n) == got.get(n)} for n in sorted(set(got) | set(want))},
           "ledger_run": st["ledger"]["run"]}
    res["bit_identical"] = all(v["bit_identical"] for v in res["checkpoints"].values())
    (out / "determinism.json").write_text(json.dumps(res, indent=1, sort_keys=True))
    print(json.dumps(res, indent=1, sort_keys=True))
    return res


if __name__ == "__main__":
    main()
