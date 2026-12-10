"""Record a finished run json (dni/teams/A/runs/*.json) into dni/lab/LOG.jsonl with a decision.
usage: PYTHONPATH=src:. python dni/teams/A/rec.py <run.json> <hyp> <decision> "<reason>" ["<notes>"]"""
import json, os, sys
from dni.lab.record import record
fn, hyp, dec, reason = sys.argv[1:5]
notes = sys.argv[5] if len(sys.argv) > 5 else ""
r = json.load(open(fn))
c = r["config"]
name = f"{c['method']} {os.path.basename(fn)[:-5]}"
card = dict(r["scorecard"])
# recompute with the fresh-learner reference if it exists now (fresh may have run after this method)
import numpy as np
from dni.lab.scorecard import scorecard
base = os.path.basename(fn).split("_" + c["method"] + "_")[0]
fp = os.path.join(os.path.dirname(fn), base + "_fresh_diag.json")
if os.path.exists(fp):
    A = np.array(r["A"], float)
    fresh = json.load(open(fp))["fresh"]
    new = scorecard(A, list(range(A.shape[0])), fresh=fresh, **r["architecture"])
    for k in ("by_kind", "cpu_s"):
        if k in card:
            new[k] = card[k]
    for kd, v in new.get("by_kind", {}).items():
        pass
    card = new
ex = r.get("extra") or {}
if ex:
    card["crg_diagnostics"] = {k: v for k, v in ex.items() if k != "events"}
    card["crg_events"] = ex.get("events")
rid = record(team="A", hypothesis=hyp, name=name, config=c, card=card, decision=dec, reason=reason,
             split="validation", seeds=[c["seed"]], cpu_s=r["scorecard"].get("cpu_s"),
             artifacts=[os.path.relpath(fn, os.getcwd())], notes=notes)
print(rid)
