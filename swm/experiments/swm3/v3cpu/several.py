"""Is there room for a learned proposer of edits when several happen at once? (results/swm3/v3cpu/DESIGN_REVISE.md, third part)
  several.py run practice|test GROUPS SALT OUT.jsonl ; several.py read OUT.jsonl
  several.py bound GROUPS SALT OUT.jsonl     what many labels would give the same averaging search (*told* is no upper bound: averaging calibrates); same groups as ``run test``"""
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


def bound(salt, i):
    """Outside questions in halves: 96 of them with their labels go to the search, the other 96 judge; beside it the search with 2, 4, 6 lots and *told*, judged on the same half"""
    pub, host, prv = CP.group(("test", "several", int(salt), i), E.HELD_FAM)
    X, k, d, t, out = RV.inputs(pub["seed"], pub["d"], RV.DONOR + 2048), int(pub["k"]), int(pub["d"]), int(prv["telling"]), {}
    f = CP.donor(X[:RV.DONOR], pub["donor_y"], k)
    for r in range(4):
        kind = CP.SEVERAL[prv["kind"][r]]
        if kind == "no value":
            continue
        at, y = pub["asked"][r], prv["yq"][r].astype(int)
        o = np.flatnonzero(prv["side"] * X[at][:, prv["column"]] > 0)
        a, b = o[::2], o[1::2]
        true, m = (tuple(int(q) for q in prv["src"][r][:d]), tuple(int(q) for q in prv["sign"][r][:d])), prv["map"][r][:k]
        told, q = np.zeros((len(b), k)), f(CP.view(X[at[b]], true))
        for c in range(k):
            told[:, m[c]] += q[:, c]
        v = {"told": RV.loss(.98 * told + .02 / k, y[b])}
        for n in LOTS:
            v[str(n)] = RV.loss(CP.Search(f, X[pub["lots"][t][:n * RV.LOT]], host[r, t][:n * RV.LOT], k).beam(32).answer(X[at[b]]), y[b])
        rows, lab = np.r_[pub["lots"][t], at[a]], np.r_[host[r, t], prv["yq"][r][a]]
        v["many"] = RV.loss(CP.Search(f, X[rows], lab, k).beam(32).answer(X[at[b]]), y[b])
        out[kind] = v
    return dict(group=i, kinds=out)


def read_bound(f):
    R = [json.loads(l) for l in open(f)]
    c = lambda q, a: np.array([r["kinds"][q][a] for r in R])
    return {q: {"loss": {a: round(float(c(q, a).mean()), 3) for a in ("told", "2", "4", "6", "many")}, **{f"many over {n} lots": [*RV.interval(c(q, n) - c(q, "many")), f"{100 * (1 - c(q, 'many').mean() / c(q, n).mean()):.0f}%"] for n in ("2", "4", "6")}} for q in R[0]["kinds"]}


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
    elif sys.argv[1] == "bound":
        with open(sys.argv[4], "a") as h:
            for i in range(int(sys.argv[2])):
                h.write(json.dumps(bound(sys.argv[3], i)) + "\n")
                h.flush()
        print(json.dumps({"read_with": receipt, **read_bound(sys.argv[4])}, indent=1))
    else:
        print(json.dumps({"read_with": receipt, **read(sys.argv[2])}, indent=1))
