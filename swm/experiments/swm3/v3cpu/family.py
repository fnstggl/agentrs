"""Learning what kinds of operations a world is made of (results/swm3/v3cpu/DESIGN_FAMILY.md)
  family.py room SALT OUT.jsonl FROM TO     privileged: kernels around the best points of 16 other members of the family
  family.py read OUT.jsonl ..."""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src")]
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import ask as AS                                                             # noqa: E402
from swm2.v3cpu import family as FA                                                          # noqa: E402
from swm2.v3cpu import lives as LI                                                           # noqa: E402
from swm2.v3cpu import pins                                                                  # noqa: E402
from swm2.v3cpu import practice as PR                                                        # noqa: E402
from swm2.v3cpu import revise as RV                                                          # noqa: E402
from swm2.v3cpu import space as SP                                                           # noqa: E402

AT, MEMBERS = (1, 2, 4), 16
ARMS = ("blank", "told family", "other family")


def room(salt, out, a, b):
    space = SP.load("space.waves12")
    with open(out, "a") as h:
        for i in range(int(a), int(b)):
            pts = {}
            for f in FA.FAMILIES:
                r = LI.S.rng("v3 family", salt, f, i)
                pts[f] = [FA.closest(space, FA.member(f, r), seed=j) for j in range(MEMBERS)]
            for j, f in enumerate(FA.FAMILIES):
                t, key, op = time.process_time(), ("family", salt, f, i), FA.member(f, LI.S.rng("v3 family new", salt, f, i))
                LI.UNKNOWN["new member"] = op                                                # known by name to the maker of problems only
                O = FA.lived(key, "new member", E.HELD_FAM, max(AT))
                P = {"blank": FA.Prior(space.d), "told family": FA.Prior(space.d, [p for p, _ in pts[f]]), "other family": FA.Prior(space.d, [p for p, _ in pts[FA.FAMILIES[(j + 1) % 4]]])}
                words = {f"{a_} {n}": FA.invent(space, O[:n], p, seed=i) for a_, p in P.items() for n in AT}
                best, share = FA.closest(space, op, seed=99)
                m = PR.load(f"rel.learned.{1 + i % 4}", True)
                loss = AS.worth(m, {**words, "true": op, "best point": SP.Point(space, best), "none": lambda a, b: 0 * a}, key, "new member", E.HELD_FAM)
                h.write(json.dumps(dict(family=f, history=i, loss=loss, kernels={a_: [p.width, p.share] for a_, p in P.items()}, explained=[round(share, 3), round(float(np.mean([s for _, s in pts[f]])), 3)], seconds=round(time.process_time() - t))) + "\n")
                h.flush()
                del LI.UNKNOWN["new member"]


def read(*files):
    R = [json.loads(l) for f in files for l in open(f)]
    H = sorted({r["history"] for r in R})
    L = lambda n: np.array([[next(r["loss"][n] for r in R if r["family"] == f and r["history"] == i) for f in FA.FAMILIES] for i in H])
    mean = lambda a: np.mean([L(f"{a} {n}") for n in AT], 0)
    blank, true = mean("blank"), L("true")
    o = {"histories of a family": len(H), "loss at 32 rows in fresh origins": {n: {**{q: round(float(v), 4) for q, v in zip(FA.FAMILIES, L(n).mean(0))}, "mean": round(float(L(n).mean()), 4)} for n in R[0]["loss"]},
         "told family over blank": {"mean of 1, 2, 4 origins": RV.interval((blank - mean("told family")).ravel()), **{n: RV.interval((L(f"blank {n}") - L(f"told family {n}")).ravel()) for n in AT},
                                    **{q: RV.interval((blank - mean("told family"))[:, j]) for j, q in enumerate(FA.FAMILIES)}},
         "told family over other family": RV.interval((mean("other family") - mean("told family")).ravel()), "other family over blank": RV.interval((blank - mean("other family")).ravel()),
         "true operation over blank": RV.interval((blank - true).ravel()), "best point of the space over blank": RV.interval((blank - L("best point")).ravel()),
         "kernels told family (width, share)": {q: np.mean([r["kernels"]["told family"] for r in R if r["family"] == q], 0).round(2).tolist() for q in FA.FAMILIES}, "share of the spread the space can write": {q: float(np.mean([r["explained"][1] for r in R if r["family"] == q]).round(3)) for q in FA.FAMILIES}}
    g = o["told family over blank"]["mean of 1, 2, 4 origins"]
    o["share of what the true operation would still save"] = round(g[0] / float((blank - true).mean()), 3)
    o["room by the rule of DESIGN_FAMILY.md"] = bool(o["share of what the true operation would still save"] >= .1 and g[1] > 0 and o["told family over other family"][1] > 0)
    o["seconds a history and family"] = round(float(np.mean([r["seconds"] for r in R])))
    return o


if __name__ == "__main__":
    receipt = pins.preflight()
    torch.set_num_threads(1)
    room(*sys.argv[2:]) if sys.argv[1] == "room" else print(json.dumps({"read_with": receipt, **read(*sys.argv[2:])}, indent=1))
