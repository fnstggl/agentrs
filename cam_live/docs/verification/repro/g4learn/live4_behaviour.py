"""G4-learn: what do attempt 4's 'updates with a measured behavioural change' measure, and could CAM's learned
weights move its choices at all? Read-only on the run directory.
  * learning_updates.jsonl: per timescale, how many records have a non-empty prediction_change (what
    runtime/plan_report.py counts as 'with a measured behavioural change'), the learner's own behaviour_changed flag,
    changed parameter groups, and which probe keys were measured;
  * decisions.jsonl: the selection rule and CAM's learned residual weight / share under rule backbone_prior.
Usage: python -I live4_behaviour.py <run_dir>"""
import json, os, sys
from collections import Counter, defaultdict
R = sys.argv[1]
rows = [json.loads(l)["data"] for l in open(os.path.join(R, "learning_updates.jsonl"))]
c, keys = Counter(), defaultdict(Counter)
for r in rows:
    ts = r["timescale"]
    kind = ts
    try:
        n = json.loads(r["notes"]) if r.get("notes") else {}
    except ValueError:
        n, kind = {}, "frequent(live policy update)"
    pc = r.get("prediction_change") or {}
    c[(kind, "records")] += 1
    c[(kind, "non_empty_prediction_change (plan_report count)")] += bool(pc)
    c[(kind, "learner behaviour_changed flag")] += bool(n.get("behaviour_changed"))
    c[(kind, "parameter groups changed")] += bool(r.get("param_groups"))
    for k in pc:
        keys[kind][k] += 1
out = {"updates": {f"{a} | {b}": v for (a, b), v in sorted(c.items())}, "probe_keys": {k: dict(v) for k, v in keys.items()}}
dec = [json.loads(l)["data"] for l in open(os.path.join(R, "decisions.jsonl"))]
rules, w, tv = Counter(), Counter(), []
for d in dec:
    s = d["decision"]["diagnostics"].get("selection", {}) or {}
    rules[str(s.get("rule"))] += 1
    pr = s.get("prior_residual") or {}
    if pr:
        w[str((pr.get("weight") or {}).get("weight"))] += 1
        if pr.get("share_tv") is not None:
            tv.append(float(pr["share_tv"]))
out["decisions"] = {"n": len(dec), "rules": dict(rules), "cam_residual_weight": dict(w),
                    "max_residual_share_tv": max(tv) if tv else None}
print(json.dumps(out, indent=1))
