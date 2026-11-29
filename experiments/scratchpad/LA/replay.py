"""Offline replay of LA's local calibrator over a finished run's chosen-candidate predictions (decision order)."""
import json, sys, glob, os
from cam_live.predict import trust as T
from cam_live.predict.heads import canonical_query
from cam_live.contracts import OutcomeQuery
run = sys.argv[1]
res = {}
for line in open(os.path.join(run, "agent/learner/prediction_registry.jsonl")):
    r = json.loads(line); d = r.get("data") or {}
    if r.get("op") == "resolve": res[d["prediction_id"]] = d
cal = T.LocalCalibrator(0.05, 12, 8.0)
kinds = {"bernoulli": "binary", "neg_binomial": "count", "poisson": "count", "normal": "real", "student_t": "real"}
traj = []
for od in sorted(glob.glob(os.path.join(run, "obj*"))):
    for line in open(os.path.join(od, "decisions.jsonl")):
        d = (json.loads(line).get("data") or {}).get("decision")
        if not d: continue
        c = d["candidates"][d["chosen_index"]]
        for p in c["predictions"]:
            rr = res.get(p["prediction_id"])
            k = kinds.get(p["dist"]["family"])
            if not rr or rr["resolved_status"] != "observed" or rr["nll"] is None or not k: continue
            q = OutcomeQuery.from_dict(p["query"])
            f = canonical_query(q, [c["action"]["action_id"]]).metric
            cal.observe(f, k, c["action"]["operation"], json.dumps([c["action"]["operation"], c["action"]["arguments"]], sort_keys=True),
                        int(c.get("extras", {}).get("la_region", 0)), -float(rr["nll"]), float(rr["resolved_value"]), float(p["dist"]["mean"]))
import math
if len(sys.argv) > 2:
    cm = cal.maps[sys.argv[2]]; print(cm.pairs[:20]); print(cm._fit())
for f, d in cal.skill().items():
    print("%-30s n=%3d rho_raw=%.3f rho_cal=%.3f slope=%.2f gain_ref=%+.3f cal_gain=%+.3f auc=%s" % (f[:30], d["n"], d["rho_raw"] or 0, d["rho_cal"] or 0, d["slope"], d["gain_vs_reference"], d["cal_gain_vs_reference"], ("%.2f" % d["auc"]) if d.get("auc") is not None else "-"))
