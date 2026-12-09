"""WS-REV: recompute headline cells from the committed per-subsample records and compare with results.json."""
import json, sys
import numpy as np
from scipy.stats import beta

EV = sys.argv[1]
TYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")
r = json.load(open(f"{EV}/results.json"))

def cp(k, n):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return lo, hi

def cls(k, n, bar):
    lo, hi = cp(k, n)
    return "HOLDS" if hi <= bar else ("VIOLATED" if lo > bar else "UNRESOLVED")

mism = 0
ncls = 0
rows = []
for t in TYPES:
    z = np.load(f"{EV}/records_{t}.npz")
    cells = r["types"][t]["cells"]
    names = sorted({k.split("|")[0] for k in z.files})
    for name, c in cells.items():
        spec = c["cell"]
        if name not in names:
            rows.append((t, name, "NOT IN RECORDS", c.get("status")))
            continue
        if spec["rule"] in ("repro", "gen_novel"):
            tgt = spec["target"].split(":")[-1]
            q = z[f"{name}|{tgt}:lfc"] == 1
        else:
            q = z[f"{name}|verdict"] == 2
        k, n = int(q.sum()), int(q.size)
        p = c["primary"]
        if (k, n) != (p["k"], p["n"]):
            mism += 1
            print("MISMATCH", t, name, (k, n), (p["k"], p["n"]))
        if "classification" in c:
            ncls += 1
            bar = 0.01 if (spec["role"] == "primary" and spec["k"] == 0 and spec["target"] != "survival") else 0.05
            mine = cls(k, n, bar)
            if mine != c["classification"] or abs(c["bar"] - bar) > 1e-12:
                mism += 1
                print("CLASS MISMATCH", t, name, mine, c["classification"])
            lo, hi = cp(k, n)
            if not (np.allclose([lo, hi], p["ci95"], atol=1e-9)):
                mism += 1
                print("CI MISMATCH", t, name, (lo, hi), p["ci95"])
        rows.append((t, name, spec["role"], k, n, 100 * k / n, 100 * cp(k, n)[1], c.get("classification"),
                     c.get("secondary_3.75pct")))
print("classified cells:", ncls, "mismatches:", mism)
for t in TYPES:
    v = r["types"][t]
    print(t, v["verdict"], "infeasible", v["infeasible"], "missing", v["primary_missing"], "unres", v["unresolved"],
          "viol", v["violated"])
print("overall", r["overall"])
# per role maxima
import collections
mx = collections.defaultdict(list)
for row in rows:
    if len(row) > 4:
        mx[(row[2])].append(row)
for role in ("primary", "lfc", "stress", "bank", "power"):
    L = sorted(mx[role], key=lambda x: -x[5])[:8]
    print("==", role, "top:")
    for x in L:
        print("   ", x[0], x[1], f"{x[5]:.2f}% hi {x[6]:.2f}% n={x[4]}", x[7], x[8])
# secondary statements
print("== secondary 3.75% not HOLDS:")
for row in rows:
    if len(row) > 4 and row[8] not in (None, "HOLDS"):
        print("   ", row)
