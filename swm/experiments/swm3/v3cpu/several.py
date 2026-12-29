"""Is there room for a learned proposer of edits when several happen at once? (results/swm3/v3cpu/DESIGN_REVISE.md, third part)
  several.py run practice|test GROUPS SALT OUT.jsonl ; several.py read OUT.jsonl"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src")]

from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import compose as CP, pins, revise as RV                                     # noqa: E402

LOTS = (2, 4, 6)


def work(calls, d, k, nets=6, width=64):
    """Operations of ``calls`` rows given to the donor's function, in GFLOP"""
    return calls * 2 * nets * (d * width + width * width + width * k) / 1e9


def recipient(f, D, i, prv, r):
    """Losses and calls of every policy on one recipient, without the price of the lots (it is the same for all)"""
    X, k, d = D["X"], D["k"], D["d"]
    at, yq, t = D["asked"][i], prv["yq"][i], int(prv["telling"])
    away = prv["side"] * X[at][:, prv["column"]] > 0                                         # visible from the lots' inputs (checked in the first screen: always recognised)
    base, true = f(X[at]), (tuple(int(q) for q in prv["src"][i][:d]), tuple(int(q) for q in prv["sign"][i][:d]))
    m, out = prv["map"][i][:k], {}
    told = np.zeros((len(at), k))
    q = f(CP.view(X[at], true))
    for a in range(k):
        told[:, m[a]] += q[:, a]
    say = lambda p: RV.loss(np.where(away[:, None], p, base), yq)
    for n in LOTS:
        rows, y = D["lots"][t][:n * RV.LOT], D["host"][i, t][:n * RV.LOT]
        S = lambda: CP.Search(f, X[rows], y, k)
        far, o = X[at][away], {}

        def full(p):
            q = np.zeros((len(at), k))
            q[away] = p
            return q
        o["told"], o["keep"] = [say(.98 * told + .02 / k), 0], [say(base), 0]
        for name, make in (("listed", lambda: S().beam(1, 1)), ("greedy", lambda: S().beam(1)), ("beam 8", lambda: S().beam(8)), ("beam 32", lambda: S().beam(32))):
            s = make()
            calls = s.calls
            o[name] = [say(full(s.answer(far))), calls]
        depth = {"holds": 0, "two edits": 2, "four edits": 3, "no value": 3}[CP.SEVERAL[prv["kind"][i]]]
        found = max(v.max() for v in s.seen.values())
        s.value([true], depth)
        o["beam 32 with the truth among its states"] = [say(full(s.answer(far, extra=(true,)))), calls]
        mine = s.seen[true].max()
        z = S().random(calls, r)
        o["random"] = [say(full(z.answer(far))), z.calls]
        o["search found at least as good as the truth"], o["best minus truth"] = bool(found >= mine - 1e-9), float(found - mine)
        out[n] = o
    return out


def group(part, salt, i):
    fams = {"practice": E.TRAIN_FAM, "test": E.HELD_FAM}[part]
    pub, host, prv = CP.group((part, "several", int(salt), i), fams)
    X, k = RV.inputs(pub["seed"], pub["d"], RV.DONOR + 2048), int(pub["k"])
    f = CP.donor(X[:RV.DONOR], pub["donor_y"], k)
    D = dict(X=X, k=k, d=int(pub["d"]), asked=pub["asked"], lots=pub["lots"], host=host)
    return dict(group=i, d=D["d"], k=k, kinds={CP.SEVERAL[prv["kind"][r]]: recipient(f, D, r, prv, np.random.default_rng([i, r])) for r in range(4) if CP.SEVERAL[prv["kind"][r]] != "no value"})


def read(f):
    R = [json.loads(l) for l in open(f)]
    P, o = ("told", "keep", "listed", "greedy", "beam 8", "beam 32", "beam 32 with the truth among its states", "random"), {"groups": len(R)}
    for q in R[0]["kinds"]:
        for n in map(str, LOTS):
            V = {p: np.array([r["kinds"][q][n][p][0] for r in R]) for p in P}
            o[f"{q}, {n} lots"] = {"loss": {p: round(float(v.mean()), 3) for p, v in V.items()}, "GFLOP": {p: round(float(np.mean([work(r["kinds"][q][n][p][1], r["d"], r["k"]) for r in R])), 2) for p in P},
                                   "told over beam 32": RV.interval(V["beam 32"] - V["told"]), "told, share of beam 32's loss": round(float(1 - V["told"].mean() / V["beam 32"].mean()), 3), "beam 32 over greedy": RV.interval(V["greedy"] - V["beam 32"]), "beam 32 over random": RV.interval(V["random"] - V["beam 32"]),
                                   "the truth added": RV.interval(V["beam 32"] - V["beam 32 with the truth among its states"]), "search found at least as good as the truth": round(float(np.mean([r["kinds"][q][n]["search found at least as good as the truth"] for r in R])), 3)}
    return o


if __name__ == "__main__":
    receipt = pins.preflight()
    import torch
    torch.set_num_threads(1)
    if sys.argv[1] == "run":
        with open(sys.argv[5], "a") as h:
            for i in range(int(sys.argv[3])):
                h.write(json.dumps(group(sys.argv[2], sys.argv[4], i)) + "\n")
                h.flush()
    else:
        print(json.dumps({"read_with": receipt, **read(sys.argv[2])}, indent=1))
