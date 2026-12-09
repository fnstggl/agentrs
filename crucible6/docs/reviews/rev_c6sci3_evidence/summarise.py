"""WS-REV: summary of the reviewer's supplementary probe cells (rates with Clopper-Pearson 95% intervals)."""
import glob, json, os, sys
import numpy as np
from scipy.stats import beta
R = sys.argv[1]
def cp(k, n):
    return (0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1)), 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k)))
out = {}
cpu = 0.0
for d in ("supp", "supp2", "supp3", "supp4"):
    for f in sorted(glob.glob(f"{R}/{d}/*.npz")):
        z = np.load(f); meta = json.loads(str(z["meta"]))
        q = z["lfc"].astype(bool); k, n = int(q.sum()), q.size
        lo, hi = cp(k, n)
        b = z["boot"].astype(bool)
        out[f"{meta['type']}/{meta['cell']}"] = {"group": d, "x": meta.get("x", meta.get("solution", {}).get("x")), "n": n, "k": k,
            "rate_pct": round(100 * k / n, 3), "cp95_pct": [round(100 * lo, 3), round(100 * hi, 3)],
            "bootstrap_only_pct": round(100 * b.mean(), 3), "lfc_equals_bootstrap_only": bool(np.array_equal(q, b)),
            "class_5pct": "HOLDS" if hi <= .05 else ("VIOLATED" if lo > .05 else "UNRESOLVED"),
            "class_3.75pct": "HOLDS" if hi <= .0375 else ("VIOLATED" if lo > .0375 else "UNRESOLVED"),
            **({"solution": meta["solution"]} if "solution" in meta else {}), **({"truth": meta["truth"]} if "truth" in meta else {})}
        cpu += meta.get("cpu_s", 0.0)
# pool FH4 (part 2, i 0-1999) with FH4x (part 4, i 2000-5999): same labels, fresh indices
for t in ("intake", "thermal", "ignition", "mixing", "catalysis"):
    a, b = out.get(f"{t}/FH4"), out.get(f"{t}/FH4x")
    if a and b:
        k, n = a["k"] + b["k"], a["n"] + b["n"]
        lo, hi = cp(k, n)
        out[f"{t}/FH4_pooled"] = {"group": "pooled", "n": n, "k": k, "rate_pct": round(100 * k / n, 3),
            "cp95_pct": [round(100 * lo, 3), round(100 * hi, 3)],
            "class_5pct": "HOLDS" if hi <= .05 else ("VIOLATED" if lo > .05 else "UNRESOLVED"),
            "class_3.75pct": "HOLDS" if hi <= .0375 else ("VIOLATED" if lo > .0375 else "UNRESOLVED"),
            "lfc_equals_bootstrap_only": None}
grp = {}
for k, v in out.items():
    grp.setdefault(v["group"], []).append((v["rate_pct"], v["cp95_pct"][1], k, v["class_5pct"], v["class_3.75pct"]))
for g, L in grp.items():
    L.sort(reverse=True)
    print(g, "cells", len(L), "max", L[0], "| all HOLD 5%:", all(x[3] == "HOLDS" for x in L), "| all HOLD 3.75%:", all(x[4] == "HOLDS" for x in L))
L = [v["lfc_equals_bootstrap_only"] for v in out.values() if v["lfc_equals_bootstrap_only"] is not None]
print("lfc == bootstrap-only in", sum(L), "of", len(L))
print(f"probe cpu {cpu/3600:.2f} h")
json.dump({"schema": "crucible6/ws-rev/c6sci3-probes/v1", "development": True, "cells": out, "probe_cpu_h": round(cpu / 3600, 3)},
          open(sys.argv[2], "w"), indent=1, sort_keys=True)
