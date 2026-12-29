"""Packet V4: an exchange of two active inputs changes their roles, not the set of inputs (R000049/F96, results/swm3/v3cpu/DESIGN_REVISE.md, fourth part)"""
import hashlib

import numpy as np

from ..investigation import episodes as E
from . import lives as LI, revise as RV, swap

ROLES = ("holds", "roles exchanged", "other law", "no value")
ORDERED, EVEN = ("angle", "wave"), ("length", "nearer")
GRID = np.linspace(-4, 4, 65)


def quantities(X, ops, slots, orders=(0, 0)):
    """[rows, 2]: A(a, b) and B(c, d); an order of 1 reads the two slots the other way round. ``ops``: tables of 65 x 65 values (or names)"""
    out = []
    for op, s, o in zip(ops, np.asarray(slots).reshape(2, 2), orders):
        a, b = X[:, s[o]], X[:, s[1 - o]]
        out.append(LI.UNKNOWN[op](a, b) if isinstance(op, str) else swap.read(op, a, b))
    return np.stack(out, 1)


def group(key, fams, even=False, half=False):
    """Like ``revise.group`` with kinds ROLES; open besides: tables of both operations and the donor's slots. For packet V5: ``even``, the first operation has no order either; ``half``, as many questions inside as outside"""
    for t in range(800):
        r = np.random.default_rng(int.from_bytes(hashlib.sha256(repr(("roles", key, t)).encode()).digest()[:8], "big"))
        d, k, seed, n = int(r.integers(6, 11)), int(r.integers(2, 5)), int(r.integers(2 ** 62)), RV.DONOR + 2048 + RV.REF
        X = RV.inputs(seed, d, n).astype(float)
        ops, slots = (ORDERED[int(r.integers(2))], EVEN[int(r.integers(2))]), r.permutation(d)[:4]
        if even:
            ops = (EVEN[1 - EVEN.index(ops[1])], ops[1])
        rest = [q for q in range(d) if q not in slots]
        c, side = int(rest[int(r.integers(len(rest)))]), int(r.choice([-1, 1]))             # the side is told by a column that has no other part in the law
        inside = side * X[:, c] < 0
        fam = str(fams[int(r.integers(len(fams)))])
        a, b = np.meshgrid(GRID, GRID, indexing="ij")
        tables = np.stack([LI.UNKNOWN[o](a, b) for o in ops]).astype(np.float32)             # the law is made from the tables themselves
        for i in (0, 1) if even else (1,):
            tables[i] = (tables[i] + tables[i].T) / 2                                        # *nearer* is not even where |a| = |b|
        Q = [quantities(X, tables, slots, o) for o in ((0, 0), (1, 0), (0, 1))]
        assert np.allclose(Q[0], Q[2], atol=1e-5)                                            # the even operation does not know an order
        mean, sd = Q[0][-RV.REF:].mean(0), Q[0][-RV.REF:].std(0) + 1e-9
        Z = np.concatenate([(q - mean) / sd for q in Q[:2]])
        s = E._score(fam, r, Z)
        cuts = np.quantile(s[:n][-RV.REF:], np.arange(1, k) / k)
        f, g = np.searchsorted(cuts, s[:n]), np.searchsorted(cuts, s[n:])
        h = RV._law(r, X, fams)
        h = np.searchsorted(np.quantile(h[-RV.REF:], np.arange(1, k) / k), h)
        pool = np.arange(RV.DONOR, RV.DONOR + 2048)
        ins, outs = pool[inside[pool]], pool[~inside[pool]]
        first = ins[:RV.FIRST]
        if len(np.unique(f[first])) < 2 or np.bincount(f[:RV.DONOR], minlength=k).min() < RV.DONOR / k / 3 or (f[outs] != g[outs]).mean() < .15 and not even or len(np.unique(g[outs])) < 2 or (f[outs] == h[outs]).mean() > (1 / k + 1) / 2:
            continue
        laws = {"holds": f, "roles exchanged": np.where(inside, f, g), "other law": np.where(inside, f, h)}
        laws["no value"] = laws["roles exchanged"]
        names, swap_, w, order = r.permutation(k), bool(r.integers(2)), RV.LOT * RV.LOTS, r.permutation(4)
        both = np.stack([ins[RV.FIRST:RV.FIRST + w], outs[:w]][::-1 if swap_ else 1])
        qi, qo = ins[200:200 + RV.ASKED], outs[200:200 + RV.ASKED]
        mixed = np.sort(np.concatenate([qi[:RV.ASKED // 2], qo[:RV.ASKED // 2]] if half else [qi[:RV.ASKED // 4], qo[:3 * RV.ASKED // 4]]))
        pub = dict(seed=seed, d=d, k=k, donor_y=names[f[:RV.DONOR]].astype(np.uint8), first=first, first_y=names[f[first]].astype(np.uint8), lots=both, asked=np.stack([np.sort(qi) if ROLES[j] == "no value" else mixed for j in order]),
                   slots=slots, tables=tables)
        host = np.stack([names[laws[ROLES[j]][both]] for j in order]).astype(np.uint8)
        prv = dict(kind=order, telling=np.array(0 if swap_ else 1), yq=np.stack([names[laws[ROLES[j]][q]] for j, q in zip(order, pub["asked"])]).astype(np.uint8), column=np.array(c), side=np.array(side), op=np.array([(ORDERED + EVEN).index(o) for o in ops]))
        return pub, host, prv
    raise RuntimeError("no group found")


def pack(secret, n, fams):
    G = [group((secret, i), fams) for i in range(int(n))]
    pub = {q: np.stack([g[0][q] for g in G]) for q in G[0][0] if q != "tables"}
    pub["tables"] = np.stack([g[0]["tables"] for g in G])
    rep = dict(replies=np.stack([g[1] for g in G]), crossed=np.stack([g[1][RV.crossed(g[2]["kind"], ROLES)] for g in G]))
    return pub, rep, {q: np.stack([g[2][q] for g in G]) for q in G[0][2]}
