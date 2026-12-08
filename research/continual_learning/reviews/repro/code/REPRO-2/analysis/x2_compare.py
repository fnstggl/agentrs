"""REPRO-2 item 5: compare X2 exp_a reruns with the builder's JSON and compute per-seed metrics from raw R rows."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import fmt
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
B = os.path.join(R, "proposals", "X2", "proto", "results")
C = os.path.join(R, "reviews", "repro", "code", "REPRO-2", "x2")


def metrics(r):
    """forgetting computed independently from the raw rows: best over (diag R[i,i], checkpoint rows) - final."""
    rows = r["R"]; fin = np.array(rows[-1]); T = len(fin)
    best = fin.copy()
    for row in rows:
        for i, v in enumerate(row):
            best[i] = max(best[i], v)
    if r["diag"]:
        for i, v in enumerate(r["diag"]):
            best[i] = max(best[i], v)
    f = best - fin
    return dict(final=fin.mean(), worst=fin.min(), held=r["heldout"][-1], held5=r["heldout"][r["ckpts"].index(5)],
                held10=r["heldout"][r["ckpts"].index(10)], fmean=f[:T - 1].mean(), fmax=f[:T - 1].max(),
                struct=r.get("structure_recovery", [None])[-1], minR=min(min(row) for row in rows))


out = {}
for exp in ("a", "a2"):
    for s in (0, 1, 2):
        mine = json.load(open(os.path.join(C, exp, f"lace_s{s}.json")))
        theirs = json.load(open(os.path.join(B, exp, f"lace_s{s}.json")))
        same = all(mine[k] == theirs[k] for k in ("R", "diag", "heldout", "size", "structure_recovery"))
        print(exp, s, "identical R/diag/heldout/size/struct to builder JSON:", same)
for exp, d, seeds in (("A builder seeds", "a", (0, 1, 2)), ("A fresh seeds", "a_fresh", (3, 4, 5, 6, 7)),
                      ("A2 builder seeds", "a2", (0, 1, 2)), ("A2 fresh seeds", "a2_fresh", (3, 4, 5))):
    ms = [metrics(json.load(open(os.path.join(C, d, f"lace_s{s}.json")))) for s in seeds
          if os.path.exists(os.path.join(C, d, f"lace_s{s}.json"))]
    print(f"\n{exp}: n={len(ms)}")
    for k in ms[0]:
        print(f"  {k}: per-seed {[round(float(m[k]), 4) if m[k] is not None else None for m in ms]}  mean[95%CI] {fmt([m[k] for m in ms], 4)}")
