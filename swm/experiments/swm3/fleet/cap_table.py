"""Investigators against tuned conventional learners on the same 128 problems per exam. Paired differences, unit = table or kind of function (problems of one table are not
independent). python cap_table.py N [NAME ..]"""
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

RUNS, OLD = os.environ["FLEET_RUNS"], "/workspace/runs/classic/runs"
n, KINDS = sys.argv[1], ("known", "tables", "mech", "newmech")
C = {k: json.load(open(f"{OLD}/cmp_{k}_{n}_1000.json")) for k in KINDS}
for a in ("logistic", "forest", "boosting", "network"):
    print(f"{a:34s}" + "".join(f"{np.mean(C[k][a]):9.4f}" for k in KINDS))


def ci(d, unit):
    u = np.array([d[[x == y for x in unit]].mean() for y in sorted(set(unit))])
    h = stats.t.ppf(0.975, len(u) - 1) * u.std(ddof=1) / np.sqrt(len(u)) if len(u) > 1 else float("nan")
    return f"{u.mean():+.3f}±{h:.3f}({len(u)})"


for f in sorted(glob.glob(f"{RUNS}/capacity_*.json")):
    d = json.load(open(f))
    if len(sys.argv) > 2 and d["name"] not in sys.argv[2:] or d["name"] == "smoke":
        continue
    E = d["exam"]
    print(f"\n{d['name']} seed {d['seed']}: {d['params'] / 1e6:.1f} M numbers, {d['steps']} steps of {d['B']}, practice loss {d['curve'][-1]}, unusable steps {d['bad']}")
    for dep in E["known"][n]:
        for s in E["known"][n][dep]:
            print(f"  depth {dep} learning steps {s:3s}          " + "".join(f"{np.mean(E[k][n][dep][s]):9.4f}" for k in KINDS))
    best = min(((np.mean([np.mean(E[k][n][a][s]) for k in KINDS]), a, s) for a in E["known"][n] for s in E["known"][n][a]))
    print(f"  best cell (chosen on this exam) depth {best[1]}, steps {best[2]}, minus forest: " + "  ".join(k + " " + ci(np.array(E[k][n][best[1]][best[2]]) - np.array(C[k]["forest"]), C[k]["unit"]) for k in KINDS))
