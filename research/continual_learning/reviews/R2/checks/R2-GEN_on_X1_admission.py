"""R2-GEN check X1-e (analysis of X1's own saved R matrices; no new training).

G1 guarantees: predictor == joint ridge on the CURRENT ledger. AEN-1 changes the ledger by admitting families; the
admission gate checks only the AVERAGE held-out error ('commit if validation error drops >= 2%'). Question: does an
accepted admission raise the fresh-sample error of individual old tasks, i.e. is representation growth itself a
source of old-task degradation that G1 cannot see?
For each seed's Exp2 AEN-1 run (proto/results/exp2_seed*_*.json: full R[t, i] after every task, MSE vs the
noiseless target on fresh test samples, and the consolidation events), compare the per-old-task change
dR_i = R[t, i] - R[t-1, i] (i < t) at rows where an admission was ACCEPTED with ordinary rows (no consolidation).
Run: taskset -c 50 /workspace/venvs/clr/bin/python reviews/R2/checks/R2-GEN_on_X1_admission.py
"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "..", "..", "proposals", "X1", "proto", "results"))
OUT = os.path.join(HERE, "R2-GEN_on_X1_admission.json")


def analyse(R, events):
    R = np.asarray(R, float)
    T = R.shape[0]
    acc_rows = {e["t"] - 1 for e in events if e["accepted"]}
    cons_rows = {e["t"] - 1 for e in events}
    rec = {"accepted": [], "ordinary": {}}
    ordinary_inc, ordinary_max = [], []
    for t in range(1, T):
        d = R[t, :t] - R[t - 1, :t]
        rel = d / np.maximum(R[t - 1, :t], 1e-12)
        if t in acc_rows:
            rec["accepted"].append({"row": t, "frac_old_tasks_worse": float(np.mean(d > 0)),
                                    "max_increase": float(d.max()), "max_rel_increase": float(rel.max()),
                                    "mean_change": float(d.mean()),
                                    "n_old_worse_by_gt_10pct": int(np.sum(rel > 0.10))})
        elif t not in cons_rows:
            ordinary_inc.append(float(np.mean(d > 0)))
            ordinary_max.append(float(rel.max()))
    rec["ordinary"] = {"n_rows": len(ordinary_inc), "frac_old_tasks_worse_mean": float(np.mean(ordinary_inc)),
                       "max_rel_increase_median": float(np.median(ordinary_max)),
                       "max_rel_increase_p95": float(np.percentile(ordinary_max, 95))}
    # where does each task's max forgetting (final - best) come from? attribute to the row of the largest increase
    worst_rows = []
    for i in range(T - 1):
        col = R[i:, i]
        d = np.diff(col)
        if len(d):
            worst_rows.append(int(i + 1 + np.argmax(d)))
    rec["frac_tasks_whose_largest_single_increase_is_an_admission_row"] = float(
        np.mean([r in acc_rows for r in worst_rows]))
    rec["admission_rows_fraction_of_all_rows"] = len(acc_rows) / (T - 1)
    return rec


def main():
    out = {}
    for f in sorted(glob.glob(os.path.join(RES, "exp2_seed[0-2]_*.json"))):
        d = json.load(open(f))
        for name, m in d["methods"].items():
            if not name.startswith("AEN1") or "R" not in m:
                continue
            key = f"{name}/seed{d['seed']}"
            out[key] = analyse(m["R"], m["events"])
            a = out[key]
            print(key, "accepted rows:", [(r["row"], round(r["frac_old_tasks_worse"], 2), round(r["max_rel_increase"], 2),
                                           r["n_old_worse_by_gt_10pct"]) for r in a["accepted"]],
                  "| ordinary: frac worse %.2f, max rel inc median %.3f p95 %.3f" % (
                      a["ordinary"]["frac_old_tasks_worse_mean"], a["ordinary"]["max_rel_increase_median"],
                      a["ordinary"]["max_rel_increase_p95"]),
                  "| largest-single-increase at admission: %.2f (admission rows are %.2f of rows)" % (
                      a["frac_tasks_whose_largest_single_increase_is_an_admission_row"],
                      a["admission_rows_fraction_of_all_rows"]))
    tmp = OUT + ".tmp"
    json.dump(out, open(tmp, "w"), indent=1)
    os.replace(tmp, OUT)


if __name__ == "__main__":
    main()
