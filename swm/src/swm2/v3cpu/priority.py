"""Packet V7: eight recipients with the same history and the same offers; which lot is worth its price depends only on what is asked (R000054/F102, results/swm3/v3cpu/DESIGN_PRIORITY.md)"""
import hashlib
import itertools

import numpy as np

from . import revise as RV

CASES = tuple(itertools.product((0, 1), (0, 1), (0, 1)))                                      # left reversed, right reversed, asked on the right
FIRST, LOT, LOTS, ASKED, DONOR, PRICE, EDGE = 8, 4, 6, 256, 1024, .01, .5


def region(a):
    """0 left, 1 middle, 2 right"""
    return 1 + (a > EDGE).astype(int) - (a < -EDGE).astype(int)


def group(key, fams):
    """-> what is open, the labels of the lots (host) [recipients, 2, rows], the rest (judge). Rows are numbers of rows of revise.inputs(seed, d, ...)"""
    for t in range(400):
        r = np.random.default_rng(int.from_bytes(hashlib.sha256(repr(("priority", key, t)).encode()).digest()[:8], "big"))
        d, k, seed = int(r.integers(6, 11)), int(r.integers(2, 5)), int(r.integers(2 ** 62))
        X = RV.inputs(seed, d, DONOR + 4096 + RV.REF)
        c, side = int(r.integers(d)), int(r.choice([-1, 1]))
        where, s = region(side * X[:, c]), RV._law(r, X, fams)
        f, names, pool = np.searchsorted(np.quantile(s[-RV.REF:], np.arange(1, k) / k), s), r.permutation(k), np.arange(DONOR, DONOR + 4096)
        left, middle, right = (pool[where[pool] == i] for i in range(3))
        first = middle[:FIRST]
        if len(np.unique(f[first])) < 2 or np.bincount(f[:DONOR], minlength=k).min() < DONOR / k / 3 or min((f[q] != k - 1 - f[q]).mean() for q in (left, right)) < .4 or min(len(np.unique(f[q[:LOT * LOTS]])) for q in (left, right)) < 2:
            continue
        swap, order = bool(r.integers(2)), r.permutation(len(CASES))
        lots = np.stack([left[:LOT * LOTS], right[:LOT * LOTS]][::-1 if swap else 1])
        at = lambda q, n: q[LOT * LOTS:][:n]
        asked = [np.sort(np.r_[at(left, 3 * ASKED // 4), at(right, ASKED // 4)]), np.sort(np.r_[at(left, ASKED // 4), at(right, 3 * ASKED // 4)])]
        laws = [np.where((where == 0) & (a == 1) | (where == 2) & (b == 1), k - 1 - f, f) for a, b, _ in CASES]
        pub = dict(seed=seed, d=d, k=k, donor_y=names[f[:DONOR]].astype(np.uint8), first=first, first_y=names[f[first]].astype(np.uint8), lots=lots, asked=np.stack([asked[CASES[j][2]] for j in order]))
        host = np.stack([names[laws[j][lots]] for j in order]).astype(np.uint8)
        prv = dict(case=order, right=np.array(0 if swap else 1), yq=np.stack([names[laws[j][q]] for j, q in zip(order, pub["asked"])]).astype(np.uint8), column=np.array(c), side=np.array(side))
        return pub, host, prv
    raise RuntimeError("no group found")


def other(case, what):
    """Position of the recipient that differs in one thing only: ``what`` 0 the left law, 1 the right law, 2 the questions"""
    at = {int(j): i for i, j in enumerate(case)}
    return np.array([at[CASES.index(tuple(1 - v if i == what else v for i, v in enumerate(CASES[j])))] for j in case])


def pack(secret, n, fams):
    """The file of replies also says whose questions a recipient gets when only they are exchanged (``twin``)"""
    G = [group((secret, i), fams) for i in range(int(n))]
    pub, prv = ({q: np.stack([g[i][q] for g in G]) for q in G[0][i]} for i in (0, 2))
    return pub, dict(replies=np.stack([g[1] for g in G]), twin=np.stack([other(g[2]["case"], 2) for g in G])), prv


def judged(pub, prv, logp, lots, arms, against):
    """``logp`` [arms, groups, 8, ASKED, 4], ``lots`` [arms, groups, 8, 2]: loss and price, every arm over every arm of ``against``, donors as units; how often the only or larger purchase is the lot of the asked region"""
    lp, G = np.asarray(logp, float), len(prv["case"])
    if lp.shape[1:] != (G, len(CASES), ASKED, 4) or np.abs(np.exp(lp).sum(-1) - 1).max() > .001 or np.min(lots) < 0 or np.max(lots) > LOTS:
        raise RV.Refused("shape, sum of probabilities or number of lots")
    l = -np.maximum(np.take_along_axis(lp, np.broadcast_to(prv["yq"][None, ..., None].astype(int), (*lp.shape[:-1], 1)), -1)[..., 0], np.log(1e-4)).mean(-1)
    n = np.asarray(lots, float)
    cost, ask = l + PRICE * n.sum(-1), np.array([[CASES[j][2] for j in c] for c in prv["case"]])
    name = np.where(ask == 1, prv["right"][:, None], 1 - prv["right"][:, None])              # [groups, 8]: which name the lot of the asked region has
    right = np.take_along_axis(n, np.broadcast_to(name[None, ..., None], (*n.shape[:-1], 1)), -1)[..., 0]
    rest, bought = n.sum(-1) - right, n.sum(-1) > 0
    o = {"loss with price": {a: round(float(cost[i].mean()), 4) for i, a in enumerate(arms)}, "loss": {a: round(float(l[i].mean()), 4) for i, a in enumerate(arms)}, "lots": {a: round(float(n[i].sum(-1).mean()), 2) for i, a in enumerate(arms)},
         "share of buying recipients that prefer the lot of the asked region (half is chance)": {a: RV.interval(((right[i] > rest[i]) + .5 * (right[i] == rest[i])).mean(1)) for i, a in enumerate(arms) if bought[i].all()}}
    o["over, loss with price"] = {f"{a} over {b}": RV.interval((cost[arms.index(b)] - cost[i]).mean(1)) for i, a in enumerate(arms) for b in against if a != b}
    return o
