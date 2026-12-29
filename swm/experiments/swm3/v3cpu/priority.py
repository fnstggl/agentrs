"""Packet V7, buying for what is asked (R000054/F102, results/swm3/v3cpu/DESIGN_PRIORITY.md)
  priority.py dev GROUPS SALT              ordinary arms on practice laws
  priority.py pack KEY GROUPS PUBLIC REPLIES PRIVATE ; priority.py own PUBLIC REPLIES ANSWERS ; priority.py judge PUBLIC PRIVATE ANSWERS [MORE ...]"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import revise as ROOM                                                                        # noqa: E402
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import pins, priority as PO, revise as RV                                    # noqa: E402

ARMS = ("never buy", "first name", "overlap rule", "overlap rule, other questions", "expected gain", "both, one lot each", "both, three lots each")


def sides(X, pub):
    """[rows]: 0 like the first lot, 1 like the second, .5 between: along the one column in which the lots lie on two sides of the first eight rows (inputs only, open to everybody)"""
    a, b, f = (X[q] for q in (pub["lots"][0], pub["lots"][1], pub["first"]))
    gap = lambda lo, hi: np.minimum(hi.min(0), 9) - lo.max(0)
    up, down = np.minimum(gap(a, f), gap(f, b)), np.minimum(gap(b, f), gap(f, a))            # how far the three are apart, in either direction
    c = int(np.argmax(np.maximum(up, down)))
    lo, hi = (a, b) if up[c] >= down[c] else (b, a)
    t1, t2 = (lo[:, c].max() + f[:, c].min()) / 2, (hi[:, c].min() + f[:, c].max()) / 2
    v = np.where(X[:, c] < t1, 0., np.where(X[:, c] > t2, 1., .5))
    return v if up[c] >= down[c] else 1 - v


def group(pub, host, twin):
    X, k = RV.inputs(pub["seed"], pub["d"], PO.DONOR + 4096), int(pub["k"])
    P = ROOM.fit(X[:PO.DONOR], pub["donor_y"].astype(int), k)(X)
    side, first = sides(X, pub), P[pub["first"]].argmax(1)
    # who is the reverse of whom: classes have names only, so every order of them is an explanation, weighed by nothing at first
    orders = [p for p in ROOM.relations(k) if (p != np.arange(k)).any() and (p[p] == np.arange(k)).all()]
    out = {a: ([], []) for a in ARMS}

    def answer(at, bought):
        """Every region by itself: the donor's law (one half) or one of the exchanges of its classes, weighed by the labels bought there"""
        q = P[at].copy()
        for name, y in bought.items():
            rows = pub["lots"][name][:len(y)]
            e = np.array([np.log(.5) + np.log(P[rows, y]).sum(), *(np.log(.5 / len(orders)) + np.log(P[rows][:, o][np.arange(len(y)), y]).sum() for o in orders)])
            w = np.exp(e - e.max()) / np.exp(e - e.max()).sum()
            here = side[at] == name
            q[here] = w[0] * P[at][here] + sum(v * P[at][here][:, o] for v, o in zip(w[1:], orders))
        for name in {0, 1} - set(bought):                                                    # nothing heard there: half and half
            here = side[at] == name
            q[here] = .5 * P[at][here] + .5 * np.mean([P[at][here][:, o] for o in orders], 0)
        return q

    def gain(at, name):
        """How much less the forecast of the questions would be spread after a lot of this name, averaged over its answers under the explanations (400 draws)"""
        g, H = np.random.default_rng(0), lambda q: -(q * np.log(np.clip(q, 1e-9, 1))).sum(1).mean()
        rows, now, later = pub["lots"][name][:PO.LOT], H(answer(at, {})), []
        for _ in range(40):
            o = np.arange(k) if g.random() < .5 else orders[int(g.integers(len(orders)))]
            y = np.array([g.choice(k, p=p / p.sum()) for p in P[rows][:, o]])
            later.append(H(answer(at, {name: y})))
        return now - np.mean(later)
    for r in range(len(PO.CASES)):
        at, y = pub["asked"][r], host[r].astype(int)
        over = lambda q: int((side[q] == 1).mean() > (side[q] == 0).mean())
        best = [gain(at, n) for n in (0, 1)]
        plans = {"never buy": {}, "first name": {0: 1}, "overlap rule": {over(at): 1}, "overlap rule, other questions": {over(pub["asked"][twin[r]]): 1}, "expected gain": {int(np.argmax(best)): 1} if max(best) > PO.PRICE else {}, "both, one lot each": {0: 1, 1: 1}, "both, three lots each": {0: 3, 1: 3}}
        for a, plan in plans.items():
            p = np.clip(answer(at, {n: y[n, :m * PO.LOT] for n, m in plan.items()}), 1e-6, None)
            l = np.full((PO.ASKED, 4), -np.inf)
            l[:, :k] = np.log(p / p.sum(1, keepdims=True))
            out[a][0].append(l)
            out[a][1].append([plan.get(0, 0), plan.get(1, 0)])
    return np.stack([out[a][0] for a in ARMS]), np.array([out[a][1] for a in ARMS])


def own(pub, rep):
    Z = [group({q: v[g] for q, v in pub.items()}, rep["replies"][g], rep["twin"][g]) for g in range(len(pub["seed"]))]
    return dict(logp=np.stack([z[0] for z in Z], 1).astype(np.float32), lots=np.stack([z[1] for z in Z], 1).astype(np.int8), arms=np.array(ARMS))


def judge(pub, prv, *answers):
    arms = [str(a) for z in answers for a in z["arms"]]
    return {"groups": len(pub["seed"]), **PO.judged(pub, prv, np.concatenate([z["logp"] for z in answers]), np.concatenate([z["lots"] for z in answers]), arms, [a for a in arms if a in ARMS[:6] or "blind" in a or "other questions" in a])}


if __name__ == "__main__":
    receipt, a, load = pins.preflight(), sys.argv[2:], lambda f: dict(np.load(f))
    if sys.argv[1] == "dev":
        pub, rep, prv = PO.pack(("dev", a[1]), a[0], E.TRAIN_FAM)
        print(json.dumps({"read_with": receipt, **judge(pub, prv, own(pub, rep))}, indent=1))
    elif sys.argv[1] == "pack":
        secret = open(a[0], "rb").read()
        P = PO.pack(secret, a[1], E.HELD_FAM)
        for f, d in zip(a[2:5], P):
            np.savez_compressed(f, **d)
        print(json.dumps({"groups": int(a[1]), **{f"{n}_digest": ROOM.digest(d) for n, d in zip(("public", "replies", "private"), P)}, "key_sha256": hashlib.sha256(secret).hexdigest()}, indent=1))
    elif sys.argv[1] == "own":
        np.savez_compressed(a[2], **own(load(a[0]), load(a[1])))
    else:
        print(json.dumps({"read_with": receipt, "answers_sha256": [hashlib.sha256(open(f, "rb").read()).hexdigest() for f in a[2:]], **judge(load(a[0]), load(a[1]), *(load(f) for f in a[2:]))}, indent=1))
