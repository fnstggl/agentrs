"""Cross-examination: is the 'seeded restart with 3 examples' cell better than what the current policy does in the
same state? Within-instance and within-family comparisons, family-clustered. Numbers only."""
import sys
from collections import defaultdict
sys.path.insert(0, __import__("os").path.dirname(__file__))
from common_sm import fam_boot, group, load

P = load()
inst = group(P, lambda p: (p["run"], p["step"]))


def comp(name, sel_a, sel_b, scope="instance"):
    d = defaultdict(lambda: [0, 0, 0, 0])
    for L in inst.values():
        a = [p for p in L if sel_a(p, L)]
        b = [p for p in L if sel_b(p, L)]
        if scope == "instance" and not (a and b):
            continue
        f = L[0]["fam"]
        d[f][0] += sum(p["good_held"] for p in a); d[f][1] += len(a)
        d[f][2] += sum(p["good_held"] for p in b); d[f][3] += len(b)
    fs = [f for f in d if d[f][1] and d[f][3]]
    st = lambda s: sum(d[f][0] / d[f][1] - d[f][2] / d[f][3] for f in s) / len(s)
    lo, hi = fam_boot(fs, st)
    print(f"{name}: {len(fs)} fams; A {sum(d[f][0] for f in fs)}/{sum(d[f][1] for f in fs)} vs B "
          f"{sum(d[f][2] for f in fs)}/{sum(d[f][3] for f in fs)}; mean within-family diff {100*st(fs):+.1f} "
          f"[{100*lo:+.1f}, {100*hi:+.1f}]; up/down {sum(d[f][0]/d[f][1] > d[f][2]/d[f][3] for f in fs)}/"
          f"{sum(d[f][0]/d[f][1] < d[f][2]/d[f][3] for f in fs)}")


rs = lambda p, L: p["round"] == 1 and p["old_prog"] and p["n_held"] >= 3
part3 = lambda p, L: (p["round"] >= 2 and p["n_held"] >= 3 and p["parent"] is not None and not p["old_prog"]
                      and L[p["parent"]]["has_prog"] and sum(L[p["parent"]]["pair_exact"][:p["n_held"]]) >= 1)
rep3 = lambda p, L: p["round"] >= 2 and p["n_held"] >= 3
r1n2 = lambda p, L: p["round"] == 1 and p["n_held"] == 2
comp("seeded restart (n>=3) vs round-1 n=2, same FAMILY (adversary's comparator)", rs, r1n2, scope="family")
comp("seeded restart (n>=3) vs round-1 n=2, same INSTANCE", rs, r1n2)
comp("seeded restart (n>=3) vs any n>=3 repair, same INSTANCE", rs, rep3)
comp("seeded restart (n>=3) vs n>=3 repair of a partially passing parent, same FAMILY", rs, part3, scope="family")
comp("n>=3 repair of partially passing parent vs round-1 n=2, same FAMILY", part3, r1n2, scope="family")
# selection: instances that contain a restart vs those that do not, same family: round-1 n=2 good rate
comp("round-1 n=2 good in instances WITH a restart vs WITHOUT (same family): instance selection",
     lambda p, L: r1n2(p, L) and any(rs(q, L) for q in L), lambda p, L: r1n2(p, L) and not any(rs(q, L) for q in L),
     scope="family")
