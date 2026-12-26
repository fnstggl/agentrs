"""(a) The value of the third example, disentangled from the repair round. Numbers only."""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict

sys.path.insert(0, __import__("os").path.dirname(__file__))
from common_sm import HAIKU, fam_boot, group, load  # noqa: E402

P = load()
fams = sorted({p["fam"] for p in P})
cap = {}
for p in P:
    cap[p["fam"]] = max(cap.get(p["fam"], 0), p["n_pos"])
print("families by max examples held:", Counter(cap.values()))
print("families by n_pairs_known:", Counter({p['fam']: p['n_pairs_known'] for p in P}.values()))

# cell table pooled
print("\nround x n_held: calls, cons_held%, good_held%, good3%, right% (Haiku arms, 240 instances)")
for (r, n), L in sorted(group(P, lambda p: (p["round"], p["n_held"])).items()):
    c = len(L)
    print(f"  r{r} n{n}: {c:5d}  cons {100*sum(p['cons_held'] for p in L)/c:5.1f}  good {100*sum(p['good_held'] for p in L)/c:5.2f}"
          f"  good3 {100*sum(p['good3'] for p in L)/c:5.2f}  right {100*sum(p['right_output'] for p in L)/c:5.2f}")

# 1. within-family: round-1 replies with n=3 vs round-1 with n=2 (only families with both)
def within(P, sel_a, sel_b, y):
    byf = group(P, lambda p: p["fam"])
    diffs = {}
    for f, L in byf.items():
        a = [p for p in L if sel_a(p)]
        b = [p for p in L if sel_b(p)]
        if a and b:
            diffs[f] = (sum(y(p) for p in a) / len(a), sum(y(p) for p in b) / len(b), len(a), len(b))
    return diffs


def report(name, diffs):
    fs = sorted(diffs)
    if not fs:
        print(name, "no families"); return
    st = lambda s: sum(diffs[f][0] - diffs[f][1] for f in s) / len(s)
    lo, hi = fam_boot(fs, st)
    up = sum(diffs[f][0] > diffs[f][1] for f in fs); dn = sum(diffs[f][0] < diffs[f][1] for f in fs)
    na = sum(diffs[f][2] for f in fs); nb = sum(diffs[f][3] for f in fs)
    print(f"{name}: {len(fs)} fams, calls {na} vs {nb}: mean A {100*sum(diffs[f][0] for f in fs)/len(fs):.2f}% "
          f"B {100*sum(diffs[f][1] for f in fs)/len(fs):.2f}%  diff {100*st(fs):+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]  up/down {up}/{dn}")

print()
for y, yn in ((lambda p: p["good_held"], "good_held"), (lambda p: p["cons_held"], "cons_held"),
              (lambda p: p["good3"], "good3")):
    report(f"[{yn}] round1 n3 vs round1 n2", within(P, lambda p: p["round"] == 1 and p["n_held"] == 3,
                                                   lambda p: p["round"] == 1 and p["n_held"] == 2, y))
    report(f"[{yn}] round2 n3 vs round2 n2", within(P, lambda p: p["round"] == 2 and p["n_held"] == 3,
                                                   lambda p: p["round"] == 2 and p["n_held"] == 2, y))
    report(f"[{yn}] round3 n3 vs round3 n2", within(P, lambda p: p["round"] == 3 and p["n_held"] == 3,
                                                   lambda p: p["round"] == 3 and p["n_held"] == 2, y))
    report(f"[{yn}] round4 n3 vs round4 n2", within(P, lambda p: p["round"] == 4 and p["n_held"] == 3,
                                                   lambda p: p["round"] == 4 and p["n_held"] == 2, y))
    report(f"[{yn}] fresh conv (round1, no old prog) n3 vs n2",
           within(P, lambda p: p["round"] == 1 and p["n_held"] == 3 and not p["old_prog"],
                  lambda p: p["round"] == 1 and p["n_held"] == 2, y))
    print()

# 2. who are the round-1 n=3 calls?
L = [p for p in P if p["round"] == 1 and p["n_held"] == 3]
print("round-1 n3 calls: waves", Counter(p["wave"] for p in L), "old_prog", Counter(p["old_prog"] for p in L),
      "wrong_note", Counter(p["wrong_note"] for p in L), "instances", len({(p['run'], p['step']) for p in L}),
      "families", len({p['fam'] for p in L}))

# 3. within-conversation diff-in-diff: conversations whose round-3 reply came after a purchase (n 2->3) vs not (2->2)
by_inst = group(P, lambda p: (p["run"], p["step"]))
dd = defaultdict(lambda: {"buy": [], "nobuy": []})
for k, L in by_inst.items():
    for p in L:
        if p["round"] == 3 and p["parent"] is not None:
            q = L[p["parent"]]
            if q["n_held"] == 2:
                dd[p["fam"]]["buy" if p["n_held"] == 3 else "nobuy"].append(p)
print("\nround-3 continuation after round-2 failure (n 2->3 vs 2->2):")
for yn in ("good_held", "good3", "cons_held"):
    d = {f: (sum(p[yn] for p in v["buy"]) / len(v["buy"]), sum(p[yn] for p in v["nobuy"]) / len(v["nobuy"]),
             len(v["buy"]), len(v["nobuy"])) for f, v in dd.items() if v["buy"] and v["nobuy"]}
    report(f"  [{yn}]", d)

# 4. fixed-effects logit: good_held ~ fam*arm FE + round + [n=3]; conditional (within-stratum) via simple IRLS
try:
    import numpy as np
    strata = sorted({(p["fam"], p["arm"]) for p in P})
    sidx = {s: i for i, s in enumerate(strata)}
    def fit(yname, rows):
        X, y = [], []
        for p in rows:
            v = [0.0] * len(strata)
            v[sidx[(p["fam"], p["arm"])]] = 1.0
            v += [1.0 if p["round"] == r else 0.0 for r in (2, 3, 4)] + [1.0 if p["n_held"] >= 3 else 0.0]
            X.append(v); y.append(1.0 if p[yname] else 0.0)
        X, y = np.array(X), np.array(y)
        keep = [j for j in range(X.shape[1]) if X[:, j].any()]
        # drop strata with no events (non-identified FE)
        ev = defaultdict(float)
        for p, yy in zip(rows, y):
            ev[sidx[(p["fam"], p["arm"])]] += yy
        rowsel = np.array([ev[sidx[(p["fam"], p["arm"])]] > 0 for p in rows])
        X, y = X[rowsel], y[rowsel]
        keep = [j for j in range(X.shape[1]) if X[:, j].any()]
        X = X[:, keep]
        b = np.zeros(X.shape[1])
        for _ in range(50):
            mu = 1 / (1 + np.exp(-X @ b))
            W = mu * (1 - mu) + 1e-9
            H = X.T @ (X * W[:, None]) + 1e-4 * np.eye(X.shape[1])
            b = b + np.linalg.solve(H, X.T @ (y - mu))
        return b[-4:], X.shape[0]
    for yname in ("good_held", "cons_held", "good3"):
        b, n = fit(yname, P)
        # family-clustered bootstrap of the n=3 coefficient
        import random
        rng = random.Random(1)
        byf = group(P, lambda p: p["fam"])
        bs = []
        for _ in range(200):
            s = [fams[rng.randrange(len(fams))] for _ in fams]
            rows = []
            for j, f in enumerate(s):
                for p in byf[f]:
                    q = dict(p); q["fam"] = (f, j); rows.append(q)
            strata = sorted({(p["fam"], p["arm"]) for p in rows}); sidx = {s_: i for i, s_ in enumerate(strata)}
            bs.append(fit(yname, rows)[0][-1])
        bs.sort()
        strata = sorted({(p["fam"], p["arm"]) for p in P}); sidx = {s: i for i, s in enumerate(strata)}
        print(f"FE logit [{yname}] rows {n}: round2 {b[0]:+.2f} round3 {b[1]:+.2f} round4 {b[2]:+.2f}  n3 {b[3]:+.2f} "
              f"(OR {math.exp(b[3]):.2f}; family-cluster 95% [{math.exp(bs[5]):.2f}, {math.exp(bs[194]):.2f}])")
except ImportError:
    print("numpy missing")
