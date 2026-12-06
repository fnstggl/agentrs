"""Build docs/v5/evidence/recovered/baseline.json and print the count tables for BASELINE.md."""
import json, os, re, sys, collections
import xml.etree.ElementTree as ET
sys.path.insert(0, os.path.dirname(__file__))
from classes_nongate import CLS as CLS_NG
from classes_gate import classify_gate, NOT_RUN_REASON

W = "/workspace/crucible6-work/tmp-a"
OUT = sys.argv[1]

def junit(path, run):
    res = {}
    for tc in ET.parse(path).getroot().iter("testcase"):
        if tc.get("classname") is None:          # empty entries the interrupted xdist run wrote
            continue
        nid = tc.get("classname").replace(".", "/") + ".py::" + tc.get("name")
        st, msg, txt = "passed", "", ""
        for tag in ("failure", "error", "skipped"):
            e = tc.find(tag)
            if e is not None:
                st = {"failure": "failed", "error": "error", "skipped": "skipped"}[tag]
                msg, txt = (e.get("message") or ""), (e.text or "")
                break
        res[nid] = {"run": run, "outcome": st, "time_s": round(float(tc.get("time") or 0), 1), "msg": msg, "txt": txt}
    return res

ng = junit(f"{W}/run1-nongate/junit.xml", "nongate")
gt = junit(f"{W}/run2-gate/junit.xml", "gate")
declared = json.load(open(f"{OUT}/gate_declared_timeouts.json"))
out = {}
for nid, r in ng.items():
    rec = {"run": "nongate", "outcome": r["outcome"], "time_s": r["time_s"]}
    if r["outcome"] in ("failed", "error"):
        c, why, d = CLS_NG[nid]
        rec.update({"class": c, "diagnosis": why, **({"defect": d} if d else {})})
    elif r["outcome"] == "skipped":
        rec.update({"class": "INFRA_GPU", "diagnosis": r["msg"][:200]})
    out[nid] = rec
for nid, r in gt.items():
    rec = {"run": "gate", "outcome": r["outcome"], "time_s": r["time_s"], "declared_timeout_s": declared.get(nid, {}).get("declared_timeout")}
    if r["outcome"] in ("failed", "error", "skipped"):
        c, why, d, outcome = classify_gate(nid, r, declared.get(nid, {}))
        rec.update({"class": c, "diagnosis": why, **({"defect": d} if d else {})})
        if outcome:
            rec["outcome"] = outcome
    out[nid] = rec
for nid, v in declared.items():
    if nid not in gt:
        out[nid] = {"run": "gate", "outcome": "not_run", "declared_timeout_s": v["declared_timeout"],
                    "class": "NOT_RUN", "diagnosis": NOT_RUN_REASON(nid, v)}
json.dump({"schema": "crucible.c6.recovered-baseline/1", "commit": "7d37da03987705b1bfe522d4c3fc306281a23cfc",
           "tests": dict(sorted(out.items()))}, open(f"{OUT}/baseline.json", "w"), indent=1)
tot = collections.Counter((v["run"], v["outcome"]) for v in out.values())
cls = collections.Counter((v["run"], v.get("class")) for v in out.values() if v.get("class"))
print("TOTALS", sorted(tot.items()))
print("CLASSES", sorted(cls.items(), key=str))
print("N", len(out))
