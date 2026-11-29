import json, sys, os, re
import xml.etree.ElementTree as ET
G = "/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/G4/learn"
W = "/workspace/camlive/cam_live/docs/verification"
sys.path.insert(0, G + "/work")
import verdicts_src as vs

def junit(name):
    p = f"{G}/junit/{name}.xml"
    if not os.path.exists(p):
        return None
    t = ET.parse(p).getroot()
    ts = t if t.tag == "testsuite" else t.find("testsuite")
    res = {}
    for tc in t.iter("testcase"):
        st = "passed"
        for c in tc:
            if c.tag in ("failure", "error"):
                st = "failed"
            elif c.tag == "skipped":
                st = "skipped:" + (c.get("message") or "")[:80]
        res[tc.get("name")] = st
    return ts.get("tests"), ts.get("failures"), ts.get("errors"), ts.get("skipped"), float(ts.get("time")), res

integ = junit("integ"); gpu = junit("gpu")
def summ(j):
    if j is None:
        return "not run", "-"
    n, f, e, s, t, res = j
    passed = sum(1 for v in res.values() if v == "passed")
    sk = sum(1 for v in res.values() if v.startswith("skipped"))
    fa = sum(1 for v in res.values() if v == "failed")
    return f"{passed} passed" + (f", {fa} failed" if fa else "") + (f", {sk} skipped" if sk else ""), f"{t:.0f} s"
ir, iw = summ(integ); gr, gw = summ(gpu)
gres = gpu[5] if gpu else {}
def g(name):
    for k, v in gres.items():
        if k.startswith(name):
            return v
    return "not run"
gmap = {"GPUMR04": g("test_meta_update_cost_at_the_50m_preset_on_the_gpu"),
        "GPUMR09": g("test_reworded_goals_are_closer_than_different_goals_in_the_real_embedding"),
        "GPUCL03": g("test_real_configuration_one_frequent_and_one_slow_adapter_update"),
        "GPUCL10": g("test_checkpoint_of_a_gpu_model_is_stored_on_cpu")}
for k, v in vs.V.items():
    for ph, val in gmap.items():
        v["notes"] = v["notes"].replace(ph, val)
# type-I table
rows = []
for f in sorted(os.listdir(G + "/out")):
    if f.startswith("rw_gate_type1_") and f.endswith(".log"):
        for l in open(G + "/out/" + f):
            try:
                rows.append(json.loads(l))
            except ValueError:
                pass
seen, tab = set(), ["| case | bootstrap | decisions | promoted / runs | rate (95 % upper bound if 0) | R_psi best of all 40 controls in the population | R_psi beat the mixture (x+ test) |", "|---|---|---|---|---|---|---|"]
order = {"exact_null": 0, "frozen": 1, "exchangeable": 2, "tie_best": 3}
for r in sorted(rows, key=lambda r: (order.get(r["case"], 9), r["bootstrap"], r["decisions"])):
    key = (r["case"], r["bootstrap"], r["decisions"])
    if key in seen:
        continue
    seen.add(key)
    rate = f"{r['rate']:.4f}" if r["promoted"] else f"0 (<= {r['upper_95_exact_if_zero']:.4f})"
    tab.append(f"| {r['case']} | {r['bootstrap']} | {r['decisions']} | {r['promoted']} / {r['reps']} | {rate} | {r['R_psi_population_best_of_controls']} / {r['reps']} | {r['R_psi_beats_mixture_test']} / {r['reps']} |")
md = open(W + "/G4_learn.md").read()
md = md.replace("INTEG_RESULT", ir).replace("INTEG_WALL", iw).replace("GPU_RESULT", gr + " — " + "; ".join(f"{k.split('::')[-1][:40]}: {v}" for k, v in gres.items())).replace("GPU_WALL", gw)
md = md.replace("TYPE1_TABLE", "\n".join(tab))
ms = sys.argv[1] if len(sys.argv) > 1 else ""
md = md.replace("MILESTONE_NOTE", ms)
per = ["| id | status | reason |", "|---|---|---|"]
for k, v in vs.V.items():
    per.append(f"| {k} | {v['status']} | {v['notes']} |")
md = md.replace("PER_REQ_TABLE", "\n".join(per))
open(W + "/G4_learn.md", "w").write(md)
json.dump(vs.V, open(W + "/verdicts_g4learn.json", "w"), indent=1)
print(ir, iw, gr, gw, gmap)
from collections import Counter
print(Counter(v["status"] for v in vs.V.values()))
