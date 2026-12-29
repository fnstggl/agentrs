"""Packet V6: one of the two operations of a law is another one outside the donor's region; which one is needed has to be found in a nameless bank (R000051/F98, R000052/F99, results/swm3/v3cpu/DESIGN_LINKED.md, second part)"""
import hashlib

import numpy as np

from ..investigation import episodes as E
from . import linked as LK, lives as LI, revise as RV, roles as RO, swap

KINDS, OPS, SIZE = ("holds", "replaced A", "replaced B", "other law", "no value"), ("length", "wave", "angle", "nearer"), 12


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
    """Twelve nameless tables: two words of every operation from different streams, four points of the space nobody needed -> tables [banks, 12, ..], what each of them is (for the judge). ``words["tables"]`` may be [banks, words, ..]: the same words, more or less ripe"""
    T, what, W = [], [], words["tables"]
    W = W if W.ndim == 4 else W[None]
    for o in OPS:
        have = np.flatnonzero(words["names"] == o)
        i = int(r.choice(have))
        rest = [j for j in have if tuple(words["kin"][j][2:]) != tuple(words["kin"][i][2:])]
        for j in (i, int(r.choice(rest))):
            T.append(W[:, j].swapaxes(1, 2) if r.integers(2) else W[:, j])                   # nobody says how a word reads its inputs
            what.append(o)
    for j in r.choice(len(points), SIZE - len(T), replace=False):
        T.append(np.repeat(points[j][None], len(W), 0))
        what.append("nothing")
    o = r.permutation(SIZE)
    return np.stack(T, 1).astype(np.float32)[:, o], np.array(what)[o]


HEARS = {"holds": "replaced A", "replaced A": "replaced B", "replaced B": "replaced A", "other law": "holds", "no value": "replaced B"}


def group(key, fams, words, points):
    for t in range(800):
        r = np.random.default_rng(int.from_bytes(hashlib.sha256(repr(("bank", key, t)).encode()).digest()[:8], "big"))
        d, k, seed, n = int(r.integers(6, 11)), int(r.integers(2, 5)), int(r.integers(2 ** 62)), RV.DONOR + 2048 + RV.REF
        X = RV.inputs(seed, d, n).astype(float)
        ops, node, slots = [str(o) for o in r.choice(OPS, 2, replace=False)], int(r.integers(2)), r.permutation(d)[:4]
        new = [str(o) for o in r.permutation([o for o in OPS if o != ops[node]])[:2]]        # A and B need different words in the same place
        rest = [q for q in range(d) if q not in slots]
        c, side = int(rest[int(r.integers(len(rest)))]), int(r.choice([-1, 1]))
        inside, fam, pairs = side * X[:, c] < 0, str(fams[int(r.integers(len(fams)))]), slots.reshape(2, 2)
        Z = [np.stack([read(true(o), X, p) for o, p in zip(ops, pairs)], 1)]
        for o in new:
            Z.append(Z[0].copy())
            Z[-1][:, node] = read(true(o), X, pairs[node])
        s = E._score(fam, r, np.concatenate(Z)).reshape(3, n)                                # one readout for all three
        cuts = np.quantile(s[0][-RV.REF:], np.arange(1, k) / k)
        f, g, u = np.searchsorted(cuts, s)
        h = RV._law(r, X, fams)
        h = np.searchsorted(np.quantile(h[-RV.REF:], np.arange(1, k) / k), h)
        pool = np.arange(RV.DONOR, RV.DONOR + 2048)
        ins, outs = pool[inside[pool]], pool[~inside[pool]]
        first = ins[:RV.FIRST]
        if len(np.unique(f[first])) < 2 or np.bincount(f[:RV.DONOR], minlength=k).min() < RV.DONOR / k / 3 or min((a[outs] != b[outs]).mean() for a, b in ((f, g), (f, u), (g, u))) < .1:
            continue
        if min(len(np.unique(q[outs])) for q in (g, u)) < 2 or (f[outs] == h[outs]).mean() > (1 / k + 1) / 2:
            continue
        laws = {"holds": f, "replaced A": np.where(inside, f, g), "replaced B": np.where(inside, f, u), "other law": np.where(inside, f, h)}
        laws["no value"] = laws["replaced A"]
        names, swap_, w, order = r.permutation(k), bool(r.integers(2)), RV.LOT * RV.LOTS, r.permutation(len(KINDS))
        both = np.stack([ins[RV.FIRST:RV.FIRST + w], outs[:w]][::-1 if swap_ else 1])
        qi, qo = ins[200:200 + RV.ASKED], outs[200:200 + RV.ASKED]
        mixed = np.sort(np.concatenate([qi[:RV.ASKED // 2], qo[:RV.ASKED // 2]]))
        tables, what = shelf(r, words, points)
        pub = dict(seed=seed, d=d, k=k, donor_y=names[f[:RV.DONOR]].astype(np.uint8), first=first, first_y=names[f[first]].astype(np.uint8), lots=both, asked=np.stack([np.sort(qi) if KINDS[j] == "no value" else mixed for j in order]), slots=slots, bank=tables)
        host = np.stack([names[laws[KINDS[j]][both]] for j in order]).astype(np.uint8)
        prv = dict(kind=order, telling=np.array(0 if swap_ else 1), yq=np.stack([names[laws[KINDS[j]][q]] for j, q in zip(order, pub["asked"])]).astype(np.uint8), column=np.array(c), side=np.array(side), ops=np.array(ops), node=np.array(node), new=np.array(new), what=what)
        return pub, host, prv
    raise RuntimeError("no group found")


def crossed(kind):
    """Whom a recipient hears when feedback is crossed: A and B hear each other"""
    at = {KINDS[j]: i for i, j in enumerate(kind)}
    return np.array([at[HEARS[KINDS[j]]] for j in kind])


def twins(kind):
    """The position of the recipient whose law needs another word in the same node, -1 for everybody who has none"""
    at = {KINDS[j]: i for i, j in enumerate(kind)}
    return np.array([at[HEARS[KINDS[j]]] if KINDS[j].startswith("replaced") else -1 for j in kind])


def losses(pub, prv, logp, split=True):
    """``logp`` [arms, groups, recipients, questions, 4] -> mean loss {side: [arms, groups, kinds]}, nan where a kind has no question on that side; not ``split``: [arms, groups, kinds], all questions together"""
    lp, G = np.asarray(logp, float), len(prv["kind"])
    if lp.shape[1:] != (G, len(KINDS), RV.ASKED, 4) or np.abs(np.exp(lp).sum(-1) - 1).max() > .001:
        raise RV.Refused("shape or sum of probabilities")
    l = -np.maximum(np.take_along_axis(lp, np.broadcast_to(prv["yq"][None, ..., None].astype(int), (*lp.shape[:-1], 1)), -1)[..., 0], np.log(1e-4))
    s, order, out = LK.sides(pub, prv), np.argsort(prv["kind"], 1), {}
    if not split:
        return np.take_along_axis(l.mean(-1), np.broadcast_to(order[None], l.shape[:-1]), 2)
    for side, m in (("inside", ~s), ("outside", s)):
        with np.errstate(invalid="ignore"):
            v = (l * m[None]).sum(-1) / np.where(m.sum(-1), m.sum(-1), np.nan)[None]
        out[side] = np.take_along_axis(v, np.broadcast_to(order[None], v.shape), 2)
    return out


def pack(secret, n, fams, words, points):
    G = [group((secret, i), fams, words, points) for i in range(int(n))]
    pub = {q: np.stack([g[0][q] for g in G]) for q in G[0][0]}
    rep = dict(replies=np.stack([g[1] for g in G]), crossed=np.stack([g[1][crossed(g[2]["kind"])] for g in G]), twin=np.stack([twins(g[2]["kind"]) for g in G]))
    return pub, rep, {q: np.stack([g[2][q] for g in G]) for q in G[0][2]}


def compact(pub, seed):
    """Every table once, in an order that says nothing, and where it stands: small enough for the repository; ``opened`` gives the packet back bit for bit"""
    B = pub["bank"]
    T = B.swapaxes(1, 2).reshape(-1, *np.delete(B.shape, [0, 2]))                            # [groups x tables, banks, 65, 65]
    _, one, at = np.unique(T.reshape(len(T), -1), axis=0, return_index=True, return_inverse=True)
    o = np.random.default_rng(seed).permutation(len(one))
    return {**{q: v for q, v in pub.items() if q != "bank"}, "pool": T[one][o], "place": np.argsort(o)[at.reshape(B.shape[0], B.shape[2])].astype(np.int16)}


def opened(pub):
    return {**{q: v for q, v in pub.items() if q not in ("pool", "place")}, "bank": pub["pool"][pub["place"]].swapaxes(1, 2)} if "pool" in pub else pub


def turned(table, op):
    """Privileged: how does a word stand for the operation: does it read its inputs the other way round, and is it its negative? -> order, sign"""
    w = np.exp(-np.add.outer(RO.GRID ** 2, RO.GRID ** 2) / 2)

    def c(t):
        u, v = t - np.average(t, weights=w), true(op) - np.average(true(op), weights=w)
        return np.average(u * v, weights=w) / np.sqrt(np.average(u ** 2, weights=w))
    o = int(abs(c(table.T)) > abs(c(table)))
    return o, 1 if c(table.T if o else table) > 0 else -1
