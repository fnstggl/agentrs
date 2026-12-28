"""Boundary of E21: the shared parts are smaller than what the memory keeps. The law of every channel is the sum of two of the twelve laws of ``mixes``, one per input. 44 of the 66 pairs occur in practice, 22 never.

  python blends.py build | open | exam <from> <to> <out.json> | show <out.json> ...
"""
import itertools
import json
import sys

import numpy as np
import torch

from swm2.discovery2 import arrangements as A
from swm2.discovery2 import mixes as M
from swm2.discovery2 import packs, recall
from swm2.discovery2.rec import rng

torch.set_num_threads(1)


def pair(a, b):
    fa, fb = M.PARTS[a], M.PARTS[b]
    n = 5                                                                                    # room for the numbers of the first law
    return (2, lambda r: (*(fa[1](r) + (0.0,) * n)[:n], *fb[1](r)), lambda s, x, y, p: 0.6 * (fa[2](s, x, y, p[:n]) + fb[2](s, y, x, p[n:])))


ALL = list(itertools.combinations(M.PARTS, 2))
ALL = [ALL[i] for i in rng("blends").permutation(len(ALL))]
KNOWN, NEW = ({f"{a}+{b}": pair(a, b) for a, b in q} for q in (ALL[:44], ALL[44:]))
M.register("ble", "blend", 60, parts=KNOWN, tag=("blends",))                                 # ble000-039 practice, ble050-059 new arrangements of pairs that were met
M.register("new", "blend", 12, parts=NEW, tag=("blends, new",))                              # pairs that never occurred; both laws did, with other partners
PRACTICE, SAME, FRESH = [f"ble{q:03d}" for q in range(40)], [f"ble{q:03d}" for q in range(50, 60)], [f"new{q:03d}" for q in range(10)]
FILES = [f"L_proto.blend.{q}.pkl" for q in range(5)]

if __name__ == "__main__":
    what = sys.argv[1]
    if what == "build":
        print({"laws in both sets": len({x for a in KNOWN for x in a.split("+")} & {x for a in NEW for x in a.split("+")})})
        print(packs.build("proto_blend", "blend", PRACTICE, 16, first=1000))
        for q in range(5):
            r = recall.school(FILES[q], q, 5, levels=(16,), dataset="proto_blend", **A.LEARN)
            print(q, str(r)[:200], flush=True)
    if what == "open":
        print(A.openness("O_proto.blend.pkl", FILES, "proto_blend"))
    if what == "exam":
        lo, hi, out = int(sys.argv[2]), int(sys.argv[3]), []
        for f in [f for q in zip(SAME, FRESH) for f in q][lo:hi]:
            out += A.exam(f, "blend", 500000, 2, FILES, "O_proto.blend.pkl", known=PRACTICE, levels=(0, 10, 40), control=A.SCHOOL)["rows"]
            json.dump(out, open(sys.argv[4], "w"))
            print(f, flush=True)
    if what == "show":
        from swm2.discovery2.claims import boot
        from swm2.discovery2.sustain import cost
        R_ = [r for p in sys.argv[2:] for r in json.load(open(p))]
        for name, t in (("pairs that were met, new arrangement", "ble"), ("pairs never met, both laws met", "new")):
            q = [r for r in R_ if r["family"].startswith(t)]
            f = [r["family"] for r in q]
            X = {a: np.array([r["x"][a] for r in q]) for a in q[0]["x"]}
            c = {a: np.log([cost([0.01, *e], [0, *A.KS], -2) for e in x]) for a, x in X.items() if a != "familiar"}
            print("==", name, len(q), "worlds; familiar", X["familiar"].mean(0).round(2))
            for a in c:
                print("  ", a.ljust(10), round(float(np.exp(c[a].mean())), 2), X[a].mean(0).round(2), "cost against none", np.round(boot(c["0"] - c[a], f), 2), "error", np.round(boot((X["0"] - X[a]).mean(1), f), 2))
