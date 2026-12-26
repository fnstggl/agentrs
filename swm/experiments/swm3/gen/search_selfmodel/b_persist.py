"""(b) Staleness as a function of what the learner SEES: the repair value of a conversation given how many held
examples its last program reproduced, vs a fresh conversation. Within family, family-clustered. Numbers only."""
from __future__ import annotations

import sys
from collections import defaultdict

sys.path.insert(0, __import__("os").path.dirname(__file__))
from common_sm import fam_boot, group, load  # noqa: E402

P = load()
inst = group(P, lambda p: (p["run"], p["step"]))
cells = defaultdict(lambda: defaultdict(lambda: [0, 0]))   # fam -> class -> [good, n]
for L in inst.values():
    for p in L:
        if p["n_held"] != 2:
            continue
        if p["round"] == 1:
            c = "fresh"
        elif p["parent"] is not None and L[p["parent"]]["n_held"] == 2:
            q = L[p["parent"]]
            c = "rep_part" if (q["has_prog"] and sum(q["pair_exact"][:2]) >= 1) else "rep_zero"
        else:
            continue
        for y, nm in ((p["good_held"], "good"), (p["cons_held"], "cons")):
            cells[p["fam"]][(c, nm)][0] += y
            cells[p["fam"]][(c, nm)][1] += 1
fams = sorted(cells)
for nm in ("good", "cons"):
    for c in ("fresh", "rep_zero", "rep_part"):
        g = sum(cells[f][(c, nm)][0] for f in fams); n = sum(cells[f][(c, nm)][1] for f in fams)
        print(f"n=2 {c:9s} {nm}: {g}/{n} = {100*g/max(n,1):.2f}%  families with calls {sum(1 for f in fams if cells[f][(c, nm)][1])}")
    for a, b in (("rep_zero", "fresh"), ("rep_part", "fresh"), ("rep_part", "rep_zero")):
        fs = [f for f in fams if cells[f][(a, nm)][1] and cells[f][(b, nm)][1]]
        st = lambda s: sum(cells[f][(a, nm)][0] / cells[f][(a, nm)][1] - cells[f][(b, nm)][0] / cells[f][(b, nm)][1] for f in s) / len(s)
        lo, hi = fam_boot(fs, st)
        up = sum(cells[f][(a, nm)][0] / cells[f][(a, nm)][1] > cells[f][(b, nm)][0] / cells[f][(b, nm)][1] for f in fs)
        dn = sum(cells[f][(a, nm)][0] / cells[f][(a, nm)][1] < cells[f][(b, nm)][0] / cells[f][(b, nm)][1] for f in fs)
        print(f"   [{nm}] {a} - {b}: {len(fs)} fams, mean within-family diff {100*st(fs):+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] up/down {up}/{dn}")
# share of n=2 repairs that are of zero-pass parents
z = sum(cells[f][("rep_zero", "good")][1] for f in fams); t = z + sum(cells[f][("rep_part", "good")][1] for f in fams)
print(f"share of n=2 repairs whose parent reproduced 0 examples: {z}/{t}")
