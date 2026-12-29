"""Is the reading new or are the features? Outside the donor's region the same two quantities are read by another function, or one quantity is another one, or labels change at random (R000055/F103, results/swm3/v3cpu/DESIGN_PRIORITY.md)"""
import hashlib

import numpy as np

from ..investigation import episodes as E
from . import bank as BK, revise as RV

KINDS, ROWS = ("holds", "new readout", "changed feature", "noise"), RV.LOT * RV.LOTS


def group(key, fams, words, points):
    """-> open part, labels of both lots [recipients, 2, rows], judge's part. Three slots, the law uses two of them"""
    for t in range(2000):
        r = np.random.default_rng(int.from_bytes(hashlib.sha256(repr(("features", key, t)).encode()).digest()[:8], "big"))
        d, k, seed, n = int(r.integers(8, 12)), int(r.integers(2, 5)), int(r.integers(2 ** 62)), RV.DONOR + 2048 + RV.REF
        X = RV.inputs(seed, d, n).astype(float)
        ops, slots = [str(o) for o in r.permutation(BK.OPS)[:3]], r.permutation(d)[:6]
        idle, node = int(r.integers(3)), None
        used = [i for i in range(3) if i != idle]
        node = int(r.choice(used))
        new = str(r.choice([o for o in BK.OPS if o != ops[node]]))
        rest = [q for q in range(d) if q not in slots]
        c, side = int(r.choice(rest)), int(r.choice([-1, 1]))
        inside, fams_, pairs = side * X[:, c] < 0, [str(f) for f in r.choice(list(fams), 2)], slots.reshape(3, 2)
        Z = np.stack([BK.read(BK.true(ops[i]), X, pairs[i]) for i in used], 1)
        Z2 = Z.copy()
        Z2[:, used.index(node)] = BK.read(BK.true(new), X, pairs[node])
        s = E._score(fams_[0], r, np.concatenate([Z, Z2])).reshape(2, n)                     # one function for both sets of quantities
        s2 = E._score(fams_[1], r, Z)                                                        # another function of the same quantities
        cut = lambda v, ref: np.searchsorted(np.quantile(ref[-RV.REF:], np.arange(1, k) / k), v)
        f, g, h = cut(s[0], s[0]), cut(s[1], s[0]), cut(s2, s2)
        pool = np.arange(RV.DONOR, RV.DONOR + 2048)
        ins, outs = pool[inside[pool]], pool[~inside[pool]]
        first, rate = ins[:RV.FIRST], [float((f[outs] != v[outs]).mean()) for v in (h, g)]
        if len(np.unique(f[first])) < 2 or np.bincount(f[:RV.DONOR], minlength=k).min() < RV.DONOR / k / 3 or min(rate) < .2 or abs(rate[0] - rate[1]) > .08 or min(len(np.unique(v[outs[:ROWS]])) for v in (g, h)) < 2:
            continue
        noise = np.where(r.random(n) < np.mean(rate), (f + r.integers(1, k, n)) % k, f)
        laws = {"holds": f, "new readout": np.where(inside, f, h), "changed feature": np.where(inside, f, g), "noise": np.where(inside, f, noise)}
        names, swap, order = r.permutation(k), bool(r.integers(2)), r.permutation(len(KINDS))
        lots = np.stack([ins[RV.FIRST:RV.FIRST + ROWS], outs[:ROWS]][::-1 if swap else 1])
        asked = np.sort(np.r_[ins[200:200 + RV.ASKED // 2], outs[200:200 + RV.ASKED // 2]])
        tables, what = BK.shelf(r, words, points)
        pub = dict(seed=seed, d=d, k=k, donor_y=names[f[:RV.DONOR]].astype(np.uint8), first=first, first_y=names[f[first]].astype(np.uint8), lots=lots, asked=asked, slots=slots, bank=tables)
        host = np.stack([names[laws[KINDS[j]][lots]] for j in order]).astype(np.uint8)
        prv = dict(kind=order, telling=np.array(0 if swap else 1), yq=np.stack([names[laws[KINDS[j]][asked]] for j in order]).astype(np.uint8), away=~inside[asked], column=np.array(c), side=np.array(side), ops=np.array(ops), node=np.array(node), idle=np.array(idle), new=np.array(new), what=what, rate=np.array(rate))
        return pub, host, prv
    raise RuntimeError("no group found")


def pack(secret, n, fams, words, points, hide=False):
    """``hide``: which columns belong together and where the slots are stays with the judge (R000057/F105); the bank may hold any number of versions of the same words (four, new, replay: R000056/F104)"""
    G = [group((secret, i), fams, words, points) for i in range(int(n))]
    pub, prv = ({q: np.stack([g[i][q] for g in G]) for q in G[0][i]} for i in (0, 2))
    if hide:
        prv["slots"] = pub.pop("slots")
    return pub, dict(replies=np.stack([g[1] for g in G])), prv
