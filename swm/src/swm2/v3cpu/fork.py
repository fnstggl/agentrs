"""A donor's law under shifted sensors; beyond a border it holds, or one of its quantities comes from another pair of columns: twins that only replies tell apart, with the words of a learner's own history (results/swm3/v3cpu/DESIGN_FORK.md)"""
import hashlib

import numpy as np

from ..investigation import episodes as E
from . import revise as RV

BANKS, PLACES, OWN, KINDS, FIRST, PAID, HALF, DONOR = ("four", "new", "replay", "foreign"), 8, 4, ("stable", "rebound"), 8, 24, 128, 1024
STATE = {"four": "after 4", "new": "after 16", "replay": "replay"}


def _rng(*key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:8], "big"))


def shelf(r, h, words, use):
    """``words[history][state] = {name: table}``, ``use``: how often each was used -> tables [banks, places, 65, 65], what each is (for the judge)"""
    most = lambda i, s: sorted(words[i][s], key=lambda m: (-use[i][s].get(m, 0), m))[:OWN]
    others = [int(i) for i in r.permutation([i for i in range(len(words)) if i != h])]
    keep, seat = [m for s in STATE.values() for m in most(h, s)], {}
    order = [int(i) for i in r.permutation(PLACES)]
    fill = [(i, m) for i in others[1:] + others[:1] for m in most(i, "after 4")]
    far = [(i, m) for i in others[:1] for m in most(i, "after 16")]
    B, what = [], []
    for b in BANKS:
        row, tell = [None] * PLACES, [None] * PLACES
        if b == "foreign":
            for j, (i, m) in enumerate(far):
                row[order[j]], tell[order[j]] = words[i]["after 16"][m], (i, m)
        else:
            at = {}                                                                          # a word keeps its place from bank to bank, unless two that were never there together have the same
            for m in most(h, STATE[b]):
                if m in seat and seat[m] not in at.values():
                    at[m] = seat[m]
            for m in most(h, STATE[b]):
                if m not in at:
                    at[m] = next(q for q in order[:OWN] if q not in at.values())
                    seat.setdefault(m, at[m])
            for m, j in at.items():
                row[j], tell[j] = words[h][STATE[b]][m], (h, m)
        spare = iter(fill)
        for j in order[::-1]:                                                                # the same strangers from the back in every bank
            if row[j] is None:
                i, m = next(spare)
                row[j], tell[j] = words[i]["after 4"][m], (i, m)
        B.append(np.stack(row))
        what.append([f"{i}|{m}" for i, m in tell])
    assert keep
    return np.stack(B).astype(np.float32), np.array(what)


def group(key, h, fams, F, tables, what):
    """``F``: the two operations of this history {name: function} -> open part, replies, judge's part"""
    for t in range(4000):
        r = _rng("fork", key, h, t)
        d, k, n = int(r.integers(8, E.D + 1)), int(r.integers(2, 5)), DONOR + 2048 + RV.REF
        X = r.normal(size=(n, d))
        names = [str(o) for o in r.permutation(list(F))]
        cols = r.permutation(d)[:7]
        old, new, c, node = cols[:4].reshape(2, 2), cols[4:6], int(cols[6]), int(r.integers(2))
        reb = old.copy()
        reb[node] = new
        side = int(r.choice([-1, 1]))
        inside = side * X[:, c] < 0

        def values(b):
            v = np.stack([np.asarray(F[o](X[:, p[0]], X[:, p[1]]), float) for o, p in zip(names, b)], 1)
            return v
        Z, Z2 = values(old), values(reb)
        m, s = Z[-RV.REF:].mean(0), Z[-RV.REF:].std(0) + 1e-9
        f2 = E._score(str(r.choice(list(fams))), r, np.concatenate([(Z - m) / s, (Z2 - m) / s])).reshape(2, n)
        edges = np.quantile(f2[0][-RV.REF:], np.arange(1, k) / k)
        f, g = np.searchsorted(edges, f2[0]), np.searchsorted(edges, f2[1])
        pool = np.arange(DONOR, DONOR + 2048)
        ins, out = pool[inside[pool]], pool[~inside[pool]]
        first, lots = ins[:FIRST], out[:PAID]
        rate = float((f[out] != g[out]).mean())
        if len(np.unique(f[first])) < 2 or np.bincount(f[:DONOR], minlength=k).min() < DONOR / k / 3 or not .2 <= rate <= .8 or min(len(np.unique(v[lots])) for v in (f, g)) < 2 or (f[lots] == g[lots]).all():
            continue
        asked = np.sort(np.r_[ins[200:200 + HALF], out[200:200 + HALF]])
        q = r.permutation(k)
        turn = lambda x: [(int(b), int(a)) if r.integers(2) else (int(a), int(b)) for a, b in x]
        same = turn(old)
        other = [same[i] if i != node else turn([new])[0] for i in range(2)]                 # the node that stays is written the same way
        first_is_old = bool(r.integers(2))
        zero, unit = r.normal(0, 3, (2, d)), np.exp(r.normal(0, 1, (2, d)))
        see = lambda i, x: ((x + zero[i]) * unit[i]).astype(np.float32)
        pad = lambda x: np.concatenate([x, np.zeros((len(x), E.D - d), np.float32)], 1)
        order = r.permutation(2)
        laws = [f, np.where(inside, f, g)]
        y = np.stack([q[laws[i][lots]] for i in order]).astype(np.uint8)
        shuffle = np.tile(np.arange(PAID), (2, 1))
        for i in range(2):
            for v in np.unique(y[i]):
                at = np.flatnonzero(y[i] == v)
                shuffle[i, at] = r.permutation(at)
        pub = dict(d=d, k=k, donor_X=pad(see(0, X[:DONOR])), donor_y=q[f[:DONOR]].astype(np.uint8), first=pad(see(1, X[first])), first_y=q[f[first]].astype(np.uint8), lots=pad(see(1, X[lots])), asked=pad(see(1, X[asked])),
                   bindings=np.array([same, other] if first_is_old else [other, same]), away=~inside[asked], bank=tables, history=h)
        prv = dict(kind=order, yq=np.stack([q[laws[i][asked]] for i in order]).astype(np.uint8), donor_binding=np.array(0 if first_is_old else 1), node=np.array(node), column=np.array(c), side=np.array(side),
                   ops=np.array(names), what=what, rate=np.array(rate), zero=np.pad(zero, ((0, 0), (0, E.D - d))), unit=np.pad(unit, ((0, 0), (0, E.D - d))))
        return pub, dict(replies=y, shuffle=shuffle), prv
    raise RuntimeError("no group found")


def pack(secret, each, fams, F, words, use):
    """``F[history]``: {name: function}; ``words``, ``use`` as in ``shelf`` -> open part, replies, judge's part"""
    G = []
    for h in range(len(words)):
        for i in range(each):
            T, what = shelf(_rng("fork shelf", secret, h, i), h, words, use)
            G.append(group((secret, i), h, fams, F[h], T, what))
    return tuple({q: np.stack([g[i][q] for g in G]) for q in G[0][i]} for i in range(3))


def judge(pub, prv, logp):
    """``logp`` [arms, groups, recipients, questions, 4] -> mean loss [arms, groups, kinds (stable, rebound), side (inside, beyond, all)]"""
    lp = np.asarray(logp, float)
    if lp.shape[1:] != (len(prv["kind"]), 2, 2 * HALF, 4) or np.abs(np.exp(lp).sum(-1) - 1).max() > .001:
        raise RV.Refused("shape or sum of probabilities")
    l = -np.maximum(np.take_along_axis(lp, np.broadcast_to(prv["yq"][None, ..., None].astype(int), (*lp.shape[:-1], 1)), -1)[..., 0], np.log(1e-4))
    a = pub["away"][None, :, None]
    v = np.stack([(l * ~a).sum(-1) / HALF, (l * a).sum(-1) / HALF, l.mean(-1)], -1)
    return np.take_along_axis(v, np.argsort(prv["kind"], 1)[None, ..., None], 2)
