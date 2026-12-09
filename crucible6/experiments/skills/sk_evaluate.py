"""WS-SK: skill verification of the sanity runs' checkpoints (DEVELOPMENT; docs/SKILLS.md sections 3-4, 8).

    python experiments/skills/sk_evaluate.py run option_ppo-C-fuel-s0 [--at 0,1e5,3e5,1e6,final]
    python experiments/skills/sk_evaluate.py summary          # -> experiments/skills/results/learners.json

For a training run of sk_sanity.py: every selected checkpoint (exact transitions from the run record) is loaded into a
FRESH learner of the run's arm and verified with crucible6.skills.verifier on the family's development sets D (val,
24 worlds), V (heldout = test-same, 32) and N (test-novel, 24), two episodes per world. The run's 0-transition
checkpoint (= the matched untrained control: the same architecture at its initial weights, same seed) is evaluated
first and is the control of criterion (vi) for every later checkpoint. Option-PPO: explicit tier (its option index)
and implicit tier; recurrent PPO: implicit tier only. Outputs: the registry (skill-cands / skill-verif), one run
record per training run (run_record-skills-<run>.jsonl, skill_stats per checkpoint: G10 / G11) and a JSON result per
checkpoint, all under /workspace/crucible6-runs/sk (evaluator side).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sk_sanity as SAN  # noqa: E402

ROOT = SAN.ROOT
RESULTS = Path(__file__).resolve().parent / "results"
EPISODES = 2


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def checkpoints(run: str, run_dir: Path | None = None) -> list:
    out = []
    for line in open((run_dir or ROOT / "runs" / run) / "run_record.jsonl"):
        r = json.loads(line)
        if r["record_type"] == "checkpoint":
            out.append({"transitions": int(r["agent_environment_transitions"]), "path": r["path"],
                        "sha256": r["checkpoint_sha256"], "targets": r.get("targets")})
        if r["record_type"] == "run_start":
            start = r
    return start, out


def select(cks: list, at: str) -> list:
    want = [x.strip() for x in at.split(",")]
    sel = []
    for w in want:
        if w == "final":
            c = cks[-1]
        else:
            t = int(float(w))
            c = min(cks, key=lambda c: (abs(c["transitions"] - t), c["transitions"]))
        if c not in sel:
            sel.append(c)
    return sorted(sel, key=lambda c: c["transitions"])


def cmd_run(a):
    from crucible6.skills import rollout as RO
    from crucible6.skills import verifier as VF
    from crucible6.skills.records import SkillRegistry, close_skill_run, dumps, open_skill_run, write_skill_stats
    from crucible6.evalx.l2.isolation import private_dir
    run = a.run
    if a.external:                          # another workstream's run (read only): arm / family / seed given
        run_dir = Path(a.external)
        arm, fam, seed = a.arm, a.family, int(a.seed)
        run = f"ext-{run_dir.parent.parent.name}-{run_dir.name}" if run is None else run
    else:
        run_dir = ROOT / "runs" / run
        st = json.loads((run_dir / "state.json").read_text())
        arm, fam, seed = st["arm"], st["family"], int(st["seed"])
    start, cks = checkpoints(run, run_dir)
    sel = select(cks, a.at)
    if sel[0]["transitions"] != 0:
        sel = [cks[0]] + sel
    sets = {k: SAN.load_pool(fam, n)[1] for k, n in (("D", "D"), ("V", "heldout"), ("N", "N"))}
    cfg = sets["D"].cfg
    out_dir = private_dir(ROOT / "skills" / run)
    reg = SkillRegistry(ROOT / "skills" / "registry")
    rec_path = ROOT / "records" / f"run_record-skills-{run}.jsonl"
    if rec_path.exists():
        rec_path.unlink()            # a re-evaluation writes a fresh record (the old one is regenerable)
    fam_arch = {"option_ppo": "hierarchical", "ppo": "ppo_rnn"}[SAN.split_arm(arm)[0]]
    w = open_skill_run(rec_path, run, arm, fam_arch, seed, phase="development", experiment_id=SAN.EXPERIMENT_ID,
                       condition=f"{arm}/{fam}", world_distribution={"family": fam, "split": "test-same",
                                                                    "n_worlds": len(sets["V"])},
                       architecture={"learner": arm, "family": fam_arch, "name": arm,
                                     "parameter_count": (start.get("architecture") or {}).get("parameter_count")},
                       source_commit=start.get("source_commit"), worktree_dirty=start.get("worktree_dirty"))
    control, first_seen, rows = None, {}, []
    prev_t = None
    for c in sel:
        blob = Path(c["path"]).read_bytes()
        if hashlib.sha256(blob).hexdigest() != c["sha256"]:
            raise RuntimeError(f"checkpoint {c['path']} differs from its recorded sha256")
        mk = lambda: SAN.make_learner(arm, cfg, seed)  # noqa: E731
        t0 = time.time()
        res = VF.verify_policy(lambda: RO.LearnerPolicy(mk, blob, run), cfg, sets, episodes=EPISODES,
                               label=f"{run}@{c['transitions']}", implicit=True, control=control, learner=True)
        if c["transitions"] == 0:
            control = {"_full": res["_full"]}           # criterion (vi) for every later checkpoint
            res["role"] = "matched untrained control (initial weights)"
        ids = reg.add(res, c)
        for cid, cc in res["candidates"].items():
            if cc["verdict"] == "VERIFIED" and cid not in first_seen:
                first_seen[cid] = {"interval": [prev_t, c["transitions"]], "checkpoint_sha256": c["sha256"]}
        res["metrics"]["acquisition_intervals"] = dict(first_seen)
        write_skill_stats(w, res, c["transitions"], ids, str(reg.root), c["sha256"])
        full = res.pop("_full")
        res["checkpoint"] = c
        res["option_usage_V"] = {cid: {"segments": r["V"]["n_segments"], "time_share": r["V"]["time_share"],
                                       "median_extent": r["V"]["median_extent"],
                                       "learner_terminated_fraction": r["V"]["switch_end_fraction"]}
                                 for cid, r in full.items() if r["candidate"]["tier"] == "explicit" and "V" in r}
        f = out_dir / f"skills-{c['transitions']:012d}.json"
        f.write_text(dumps(res))
        os.chmod(f, 0o600)
        v = {cid: cc["verdict"] for cid, cc in res["candidates"].items() if cc["verdict"] not in ("UNUSED",
                                                                                                 "NOT_EVALUATED")}
        print(f"[{utc()}] {run}@{c['transitions']}: {time.time() - t0:.0f}s verified="
              f"{res['metrics']['n_validated_skills']} {v}", flush=True)
        rows.append({"transitions": c["transitions"], "file": str(f)})
        prev_t = c["transitions"]
    close_skill_run(w)
    print(json.dumps({"run": run, "record": str(rec_path), "evaluated": rows}))


def cmd_summary(a):
    out = {"schema": "crucible6/sk-learners/v1", "development": True, "utc": utc(), "runs": {}}
    for d in sorted((ROOT / "skills").glob("*-s*")):
        runs = []
        for f in sorted(d.glob("skills-*.json")):
            r = json.loads(f.read_text())
            m = r["metrics"]
            runs.append({"transitions": r["checkpoint"]["transitions"], "checkpoint_sha256": r["checkpoint"]["sha256"],
                         "file_sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                         "verdicts": {cid: c["verdict"] for cid, c in r["candidates"].items()
                                      if c["verdict"] not in ("UNUSED", "NOT_EVALUATED")},
                         "metrics": {k: v for k, v in m.items() if k not in ("per_skill",)},
                         "option_usage_V": r.get("option_usage_V"),
                         "rejection_reasons": {cid: c["verdict_reasons"] for cid, c in r["candidates"].items()
                                               if c["verdict"] in ("REJECTED", "INCONCLUSIVE")
                                               and c["candidate"]["tier"] == "explicit"}})
        out["runs"][d.name] = runs
    sanity = {}
    for d in sorted((ROOT / "runs").glob("*-s*")):
        p = d / "state.json"
        if p.exists():
            s = json.loads(p.read_text())
            sanity[d.name] = {k: s.get(k) for k in ("status", "arm", "family", "seed", "transitions", "wall_seconds",
                                                    "cpu_seconds", "evaluations")}
    out["sanity_training"] = sanity
    RESULTS.mkdir(parents=True, exist_ok=True)
    from crucible6.skills.records import dumps
    (RESULTS / "learners.json").write_text(json.dumps(json.loads(dumps(out)), indent=1, sort_keys=True))
    print(json.dumps({k: [(x["transitions"], x["metrics"]["n_validated_skills"]) for x in v]
                      for k, v in out["runs"].items()}))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("run", nargs="?", default=None)
    p.add_argument("--external", default=None, help="a run directory of another workstream (read only)")
    p.add_argument("--arm", default=None)
    p.add_argument("--family", default=None)
    p.add_argument("--seed", default=None)
    p.add_argument("--at", default="0,1e5,3e5,1e6,final")
    sub.add_parser("summary")
    a = ap.parse_args(argv)
    {"run": cmd_run, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    main()
