"""C6-REC-1 probe: run the capacity scenario of tests/test_v5_innovation_needs.py and print the supply need's history."""
import json, sys
import crucible
crucible.load_all_modules()
from crucible.innovation import scenarios as SC
from crucible.innovation import measure as M
r = SC.capacity(counterfactual=False)
w = r["world"]
sup = [n for _, n in w.state.scan("needs_open") if n["kind"] == "supply"]
out = {"needs": []}
for n in sup:
    hist = []
    for ev in w.log:
        if ev.type in ("needs.evidence", "needs.changed", "needs.addressed", "needs.resolved", "needs.derived") and ev.payload.get("id") == n["id"]:
            p = ev.payload
            hist.append([round(ev.t / 3600, 1), ev.type.split(".")[1], p.get("evidence"), p.get("magnitude"), p.get("absent")])
    out["needs"].append({"id": n["id"], "target": n["target"], "status": n["status"], "t_h": n["t"] / 3600,
                         "addressed_t_h": (n["addressed_t"] or 0) / 3600, "resolved_t_h": (n["resolved_t"] or 0) / 3600,
                         "hist": hist})
out["addressed_by_new"] = [{k: v for k, v in a.items() if k in ("host", "holders_adopting")} for a in M.needs_addressed_by_new_services(w)]
# per-host hourly CU on anaroute's instance
mod = w.modules["needs"]
for h in ("anaroute", "boroute"):
    try:
        o = mod.svc_obs(w, h)
        out[h] = {"unmet": o["unmet"], "demand": o["demand"], "hourly_cu_max": max(o["hourly_cu"].values()) if o["hourly_cu"] else 0,
                  "hourly_cu_last": sorted(o["hourly_cu"].items())[-6:]}
    except Exception as e:
        out[h] = repr(e)
print("RESULT " + json.dumps(out, default=str))
SC.close(r)
