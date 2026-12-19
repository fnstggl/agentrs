"""Ceiling of ANY re-allocation of the same generator's calls: per family, the best (round, examples) cell's rate of
replies that are consistent with the held examples and right on the test, applied to all 20 calls (iid). Numbers only."""
import sys
from collections import defaultdict
sys.path.insert(0, __import__("os").path.dirname(__file__))
from common_sm import fam_boot, load
P = load()
cell = defaultdict(lambda: defaultdict(lambda: [0, 0]))
right_any = defaultdict(int)
for p in P:
    c = cell[p["fam"]][(p["round"], min(p["n_held"], 3))]
    c[0] += p["good_held"]; c[1] += 1
    right_any[p["fam"]] += p["right_output"]
fams = sorted(cell)
best = {f: max((g / n for g, n in cell[f].values() if n >= 10), default=0) for f in fams}
ceil = {f: 1 - (1 - best[f]) ** 20 for f in fams}
st = lambda s: sum(ceil[f] for f in s) / len(s)
lo, hi = fam_boot(fams, st)
print(f"allocation ceiling (best cell, 20 iid calls): {st(fams):.3f} [{lo:.3f}, {hi:.3f}];"
      f" families with best-cell rate 0: {sum(1 for f in fams if best[f] == 0)}; with no right output in any call:"
      f" {sum(1 for f in fams if right_any[f] == 0)}")
