"""REPRO-2 item 6: summarise x3_posthoc.py outputs (identification-window audit + independent planner)."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import fmt
C = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "x3", "posthoc"))
V = ["oracle30", "oracle10", "oracle5", "contam15", "stale", "online"]


def A(rows, k, o="oracle", r="random"):
    return sum(x[k] - x[r] for x in rows) / sum(x[o] - x[r] for x in rows)


def Bm(rows, k, o="oracle", r="random"):
    return float(np.median([(x[k] - x[r]) / (x[o] - x[r]) for x in rows]))


res = {}
for p in sorted(glob.glob(os.path.join(C, "posthoc_s[0-9]*.json"))):
    d = json.load(open(p)); s = d["seed"]
    rows_b = [x for x in d["plan"] if x["src"] == "builder"]; rows_all = d["plan"]
    e = dict(modules=d["n_modules"])
    for v in V[:-1]:
        e[f"nmse_past_median_{v}"] = float(np.median(d["nmse"][v]["past"]))
        e[f"nmse_unseen_median_{v}"] = float(np.median(d["nmse"][v]["unseen"]))
        e[f"share_past_lt005_{v}"] = float(np.mean(np.array(d["nmse"][v]["past"]) < 0.05))
    for v in V:
        e[f"A_builder6_{v}"] = A(rows_b, "FML_" + v)
        e[f"A_all_{v}"] = A(rows_all, "FML_" + v)
        e[f"B_all_{v}"] = Bm(rows_all, "FML_" + v)
    e["A_all_indepPlanner_FML_oracle30"] = A(rows_all, "indep_FML_oracle30", "indep_oracle", "indep_random")
    e["B_all_indepPlanner_FML_oracle30"] = Bm(rows_all, "indep_FML_oracle30", "indep_oracle", "indep_random")
    e["A_all_indepPlanner_oracle_vs_CEMoracle"] = A(rows_all, "indep_oracle", "oracle", "random")
    e["n_tasks"] = len(rows_all)
    res[s] = e
keys = list(next(iter(res.values())).keys())
for k in keys:
    vals = [res[s][k] for s in sorted(res)]
    print(f"{k}: {[round(v, 3) for v in vals]}  mean[95%CI] {fmt(vals)}")
json.dump(res, open(os.path.join(C, "posthoc_summary.json"), "w"), indent=1)
