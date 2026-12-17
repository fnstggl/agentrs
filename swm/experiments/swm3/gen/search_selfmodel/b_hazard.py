"""(b) Per-round success of a conversation (hazard), staleness, restart vs repair. Family-clustered. Numbers only."""
from __future__ import annotations

import sys
from collections import defaultdict

sys.path.insert(0, __import__("os").path.dirname(__file__))
from common_sm import fam_boot, group, load  # noqa: E402

P = load()
byfam = group(P, lambda p: p["fam"])
fams = sorted(byfam)


def rate_stat(sel, y):
    def st(s):
        num = den = 0
        for f in s:
            L = [p for p in byfam[f] if sel(p)]
            num += sum(y(p) for p in L); den += len(L)
        return num / den if den else None
    return st


print("hazard by (round, n_held): P(reply consistent with held examples) / P(consistent and right on test); pooled over"
      " calls, family-clustered 95% CI")
for n in (2, 3):
    for r in (1, 2, 3, 4):
        sel = lambda p, r=r, n=n: p["round"] == r and min(p["n_held"], 3) == n and not p["old_prog"]
        N = sum(1 for p in P if sel(p))
        if not N:
            continue
        nf = sum(1 for f in fams if any(sel(p) for p in byfam[f]))
        c = rate_stat(sel, lambda p: p["cons_held"]); g = rate_stat(sel, lambda p: p["good_held"])
        ci_c, ci_g = fam_boot(fams, c), fam_boot(fams, g)
        print(f"  n={n} round {r}: calls {N:4d} fams {nf:2d}  consistent {100*c(fams):5.2f} [{100*ci_c[0]:.2f},{100*ci_c[1]:.2f}]"
              f"  good {100*g(fams):5.2f} [{100*ci_g[0]:.2f},{100*ci_g[1]:.2f}]")

# staleness: within a conversation, does a round-r failure predict round-r+1 failure more than a fresh start would?
# compare (i) repairs at wave w vs (ii) restarts (new conversations, old program shown) in the SAME instance
print("\nrestart (new conversation after 4 rounds, old program shown) vs repair, same instance, n>=3:")
d = {}
for (run, st), L in group(P, lambda p: (p["run"], p["step"])).items():
    rs = [p for p in L if p["round"] == 1 and p["old_prog"] and p["n_held"] >= 3]
    rp = [p for p in L if p["round"] == 4 and p["n_held"] >= 3]
    if rs and rp:
        f = L[0]["fam"]
        a = d.setdefault(f, [0, 0, 0, 0])
        a[0] += sum(p["good_held"] for p in rs); a[1] += len(rs); a[2] += sum(p["good_held"] for p in rp); a[3] += len(rp)
fs = sorted(d)
if fs:
    st_ = lambda s: (sum(d[f][0] for f in s) / max(1, sum(d[f][1] for f in s))) - (sum(d[f][2] for f in s) / max(1, sum(d[f][3] for f in s)))
    lo, hi = fam_boot(fs, st_)
    print(f"  families {len(fs)}; restart good {sum(d[f][0] for f in fs)}/{sum(d[f][1] for f in fs)}, round-4 repair good "
          f"{sum(d[f][2] for f in fs)}/{sum(d[f][3] for f in fs)}; diff {100*st_(fs):+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]")

# within-conversation persistence: P(good at r+1 | reply at r was consistent-on-held but not right / was inconsistent)
print("\npersistence: next-round outcome by the parent's outcome (n unchanged):")
tab = defaultdict(lambda: [0, 0])
for (run, st), L in group(P, lambda p: (p["run"], p["step"])).items():
    for p in L:
        if p["parent"] is None:
            continue
        q = L[p["parent"]]
        if q["n_held"] != p["n_held"]:
            continue
        sc = sum(q["pair_exact"][:q["n_held"]])
        cls = "parent no program" if not q["has_prog"] else f"parent passed {sc}/{q['n_held']}"
        tab[cls][0] += p["good_held"]; tab[cls][1] += 1
for k in sorted(tab):
    print(f"  {k:22s}: child good {tab[k][0]}/{tab[k][1]} = {100*tab[k][0]/tab[k][1]:.2f}%")

# P(any good in 20 calls) under iid draws per family, by depth (family-level heterogeneity)
print("\nfamily heterogeneity: families with >=1 good call in any cell:", sum(1 for f in fams if any(p["good_held"] for p in byfam[f])),
      "of", len(fams), "; with >=1 right output:", sum(1 for f in fams if any(p["right_output"] for p in byfam[f])))
