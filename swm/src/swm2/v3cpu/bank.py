"""Packet V6: one of the two operations of a law is another one outside the donor's region; which one is needed has to be found in a nameless bank (R000051/F98, results/swm3/v3cpu/DESIGN_LINKED.md, second part)"""
import hashlib

import numpy as np

from ..investigation import episodes as E
from . import lives as LI, revise as RV, roles as RO, swap

KINDS, OPS, SIZE = ("holds", "operation replaced", "other law", "no value"), ("length", "wave", "angle", "nearer"), 12


def read(table, X, slots, turned=0, sign=1):
    """[rows]: the operation of a table on two columns, in units of its own (mean 0, spread 1 on normal inputs: ``units``). A word found without labels has no sign of its own"""
    a, b = X[:, slots[1 if turned else 0]], X[:, slots[0 if turned else 1]]
    m, s = units(table)
    return sign * (swap.read(table, a, b) - m) / s


def units(table):
    w = np.exp(-RO.GRID ** 2 / 2)
    w = np.outer(w, w) / np.outer(w, w).sum()
    m = float((table * w).sum())
    return m, float(np.sqrt((w * (table - m) ** 2).sum())) + 1e-9


def true(op):
    a, b = np.meshgrid(RO.GRID, RO.GRID, indexing="ij")
    return LI.UNKNOWN[op](a, b).astype(np.float32)


def shelf(r, words, points):
    """Twelve nameless tables: two words of every operation from different streams, four points of the space nobody needed -> tables, what each of them is (for the judge)"""
    T, what = [], []
    for o in OPS:
        have = np.flatnonzero(words["names"] == o)
        i = int(r.choice(have))
        rest = [j for j in have if tuple(words["kin"][j][2:]) != tuple(words["kin"][i][2:])]
        for j in (i, int(r.choice(rest))):
            T.append(words["tables"][j].T if r.integers(2) else words["tables"][j])          # nobody says how a word reads its inputs
            what.append(o)
    for j in r.choice(len(points), SIZE - len(T), replace=False):
        T.append(points[j])
        what.append("nothing")
    o = r.permutation(SIZE)
    return np.array(T, np.float32)[o], np.array(what)[o]


def group(key, fams, words, points):
    for t in range(800):
        r = np.random.default_rng(int.from_bytes(hashlib.sha256(repr(("bank", key, t)).encode()).digest()[:8], "big"))
        d, k, seed, n = int(r.integers(6, 11)), int(r.integers(2, 5)), int(r.integers(2 ** 62)), RV.DONOR + 2048 + RV.REF
        X = RV.inputs(seed, d, n).astype(float)
        ops, node, slots = [str(o) for o in r.choice(OPS, 2, replace=False)], int(r.integers(2)), r.permutation(d)[:4]
        new = str(r.choice([o for o in OPS if o != ops[node]]))
        rest = [q for q in range(d) if q not in slots]
        c, side = int(rest[int(r.integers(len(rest)))]), int(r.choice([-1, 1]))
        inside, fam, pairs = side * X[:, c] < 0, str(fams[int(r.integers(len(fams)))]), slots.reshape(2, 2)
        Z = np.stack([read(true(o), X, p) for o, p in zip(ops, pairs)], 1)
        W = Z.copy()
        W[:, node] = read(true(new), X, pairs[node])
        s = E._score(fam, r, np.concatenate([Z, W]))                                         # one readout for both
        cuts = np.quantile(s[:n][-RV.REF:], np.arange(1, k) / k)
        f, g = np.searchsorted(cuts, s[:n]), np.searchsorted(cuts, s[n:])
        h = RV._law(r, X, fams)
        h = np.searchsorted(np.quantile(h[-RV.REF:], np.arange(1, k) / k), h)
        pool = np.arange(RV.DONOR, RV.DONOR + 2048)
        ins, outs = pool[inside[pool]], pool[~inside[pool]]
        first = ins[:RV.FIRST]
        if len(np.unique(f[first])) < 2 or np.bincount(f[:RV.DONOR], minlength=k).min() < RV.DONOR / k / 3 or (f[outs] != g[outs]).mean() < .1 or len(np.unique(g[outs])) < 2 or (f[outs] == h[outs]).mean() > (1 / k + 1) / 2:
            continue
        laws = {"holds": f, "operation replaced": np.where(inside, f, g), "other law": np.where(inside, f, h)}
        laws["no value"] = laws["operation replaced"]
        names, swap_, w, order = r.permutation(k), bool(r.integers(2)), RV.LOT * RV.LOTS, r.permutation(4)
        both = np.stack([ins[RV.FIRST:RV.FIRST + w], outs[:w]][::-1 if swap_ else 1])
        qi, qo = ins[200:200 + RV.ASKED], outs[200:200 + RV.ASKED]
        mixed = np.sort(np.concatenate([qi[:RV.ASKED // 2], qo[:RV.ASKED // 2]]))
        tables, what = shelf(r, words, points)
        pub = dict(seed=seed, d=d, k=k, donor_y=names[f[:RV.DONOR]].astype(np.uint8), first=first, first_y=names[f[first]].astype(np.uint8), lots=both, asked=np.stack([np.sort(qi) if KINDS[j] == "no value" else mixed for j in order]), slots=slots, bank=tables)
        host = np.stack([names[laws[KINDS[j]][both]] for j in order]).astype(np.uint8)
        prv = dict(kind=order, telling=np.array(0 if swap_ else 1), yq=np.stack([names[laws[KINDS[j]][q]] for j, q in zip(order, pub["asked"])]).astype(np.uint8), column=np.array(c), side=np.array(side), ops=np.array(ops), node=np.array(node), new=np.array(new), what=what)
        return pub, host, prv
    raise RuntimeError("no group found")


def pack(secret, n, fams, words, points):
    G = [group((secret, i), fams, words, points) for i in range(int(n))]
    pub = {q: np.stack([g[0][q] for g in G]) for q in G[0][0]}
    rep = dict(replies=np.stack([g[1] for g in G]), crossed=np.stack([g[1][RV.crossed(g[2]["kind"], KINDS)] for g in G]))
    return pub, rep, {q: np.stack([g[2][q] for g in G]) for q in G[0][2]}


def turned(table, op):
    """Privileged: how does a word stand for the operation: does it read its inputs the other way round, and is it its negative? -> order, sign"""
    w = np.exp(-np.add.outer(RO.GRID ** 2, RO.GRID ** 2) / 2)

    def c(t):
        u, v = t - np.average(t, weights=w), true(op) - np.average(true(op), weights=w)
        return np.average(u * v, weights=w) / np.sqrt(np.average(u ** 2, weights=w))
    o = int(abs(c(table.T)) > abs(c(table)))
    return o, 1 if c(table.T if o else table) > 0 else -1
