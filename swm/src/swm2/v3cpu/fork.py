"""A donor's law under shifted sensors; beyond a border it holds, or one of its quantities comes from another pair of columns, or is computed by the other operation on the same pair: triplets that only replies tell apart, with the words of a learner's own history (results/swm3/v3cpu/DESIGN_FORK.md)"""
import hashlib

import numpy as np

from ..investigation import episodes as E
from . import population as PO, revise as RV, swap

BANKS, PLACES, OWN, KINDS, FIRST, PAID, HALF, DONOR = ("four", "new", "replay", "foreign"), 8, 4, ("stable", "rebound", "swapped"), 8, 24, 128, 1024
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


def like(tables, fs):
    """How much of each operation's variance a function of each table explains, the better order (a diagnosis of the host) -> [places, operations]"""
    a, b = np.random.default_rng(11).normal(size=(2, 6000))
    V = [np.asarray(f(a, b), float) for f in fs]
    return np.array([[max(PO.explained(v, swap.read(t, *x)) for x in ((a, b), (b, a))) for v in V] for t in tables])


def group(key, h, fams, F, tables, what, stranger=None):
    """``F``: the two operations of this history {name: function}; ``stranger``: (name, function) of an operation that is in neither quantity of the donor but in the bank -> open part, replies, judge's part"""
    for t in range(4000):
        r = _rng("fork", key, h, t)
        d, k, n = int(r.integers(8, E.D + 1)), int(r.integers(2, 5)), DONOR + 2048 + RV.REF
        X = r.normal(size=(n, d))
        names, F_ = [str(o) for o in r.permutation(list(F))], {**F, **({stranger[0]: stranger[1]} if stranger else {})}
        cols = r.permutation(d)[:7]
        old, new, c, node = cols[:4].reshape(2, 2), cols[4:6], int(cols[6]), int(r.integers(2))
        reb = old.copy()
        reb[node] = new
        side = int(r.choice([-1, 1]))
        inside = side * X[:, c] < 0

        of = {o: (lambda v: (float(v.mean()), float(v.std()) + 1e-9))(np.asarray(F_[o](X[-RV.REF:, 0], X[-RV.REF:, 1]), float)) for o in F_}

        def values(b, ops):                                                                  # every operation in units of its own, so that a swapped one speaks the language of the law
            return np.stack([(np.asarray(F_[o](X[:, p[0]], X[:, p[1]]), float) - of[o][0]) / of[o][1] for o, p in zip(ops, b)], 1)
        now = stranger[0] if stranger else names[1 - node]
        swapped = [now if i == node else o for i, o in enumerate(names)]
        turns = bool(r.integers(2))                                                          # the other operation reads the pair in either order
        old2 = np.array([p[::-1] if i == node and turns else p for i, p in enumerate(old)])
        score = E._score(str(r.choice(list(fams))), r, np.concatenate([values(old, names), values(reb, names), values(old2, swapped)])).reshape(3, n)
        edges = np.quantile(score[0][-RV.REF:], np.arange(1, k) / k)
        f, g, h_ = (np.searchsorted(edges, v) for v in score)
        pool = np.arange(DONOR, DONOR + 2048)
        ins, out = pool[inside[pool]], pool[~inside[pool]]
        first, lots = ins[:FIRST], out[:PAID]
        rate = [float((a[out] != b[out]).mean()) for a, b in ((f, g), (f, h_), (g, h_))]
        if len(np.unique(f[first])) < 2 or np.bincount(f[:DONOR], minlength=k).min() < DONOR / k / 3 or not all(.2 <= v <= .8 for v in rate) or min(len(np.unique(v[lots])) for v in (f, g, h_)) < 2 or any((a[lots] == b[lots]).all() for a, b in ((f, g), (f, h_), (g, h_))):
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
        order = r.permutation(3)
        laws = [f, np.where(inside, f, g), np.where(inside, f, h_)]
        y = np.stack([q[laws[i][lots]] for i in order]).astype(np.uint8)
        shuffle = np.tile(np.arange(PAID), (3, 1))
        for i in range(3):
            for v in np.unique(y[i]):
                at = np.flatnonzero(y[i] == v)
                shuffle[i, at] = r.permutation(at)
        pub = dict(d=d, k=k, donor_X=pad(see(0, X[:DONOR])), donor_y=q[f[:DONOR]].astype(np.uint8), first=pad(see(1, X[first])), first_y=q[f[first]].astype(np.uint8), lots=pad(see(1, X[lots])), asked=pad(see(1, X[asked])),
                   binding=np.array(same), away=~inside[asked], bank=tables, history=h)
        prv = dict(kind=order, yq=np.stack([q[laws[i][asked]] for i in order]).astype(np.uint8), on_menu=np.array(0 if first_is_old else 1), other=np.array(other), node=np.array(node), column=np.array(c), side=np.array(side),
                   ops=np.array(names), now=np.array(now), copied=np.array(stranger is None), turned=np.array(turns), what=what, rate=np.array(rate), zero=np.pad(zero, ((0, 0), (0, E.D - d))), unit=np.pad(unit, ((0, 0), (0, E.D - d))))
        return pub, dict(replies=y, shuffle=shuffle, menu=np.array([same, other] if first_is_old else [other, same])), prv
    raise RuntimeError("no group found")


def pack(secret, each, fams, F, words, use):
    """``F[history]``: {name: function}; ``words``, ``use`` as in ``shelf`` -> open part, replies, judge's part"""
    G = []
    for h in range(len(words)):
        for i in range(each):
            T, what = shelf(_rng("fork shelf", secret, h, i), h, words, use)
            # every second group: the new operation is one of a stranger whose word stands in all banks, not the donor's other one; no rule "copy the other quantity" can know it (R000070/F118)
            also, best = {}, None
            if i % 2:
                for j in np.flatnonzero((what == what[0]).all(0)):
                    s = int(what[0, j].split("|")[0])
                    others = {o: f for o, f in F[s].items() if o not in F[h]}
                    if s != h and others:
                        also.update(others)
                        l = like(T[0, j:j + 1], others.values())[0]
                        if best is None or l.max() > best[0]:
                            best = (float(l.max()), list(others)[int(l.argmax())])
            new = (best[1], also[best[1]]) if best and best[0] > .5 else None
            pub, host, prv = group((secret, i), h, fams, F[h], T, what, new)
            three = [*(F[h][str(o)] for o in prv["ops"]), new[1] if new else F[h][str(prv["now"])]]
            G.append((pub, host, {**prv, "like": np.stack([like(t, three) for t in T])}))    # [banks, places, (the donor's two operations, the one in force beyond the border of the swapped)]
    return tuple({q: np.stack([g[i][q] for g in G]) for q in G[0][i]} for i in range(3))


def compact(pub, seed=0):
    """Small enough for the repository: every table once, in an order that says nothing, half precision; the donor's rows in half precision after taking off zero and scale of every column (error below a thousandth of a spread)"""
    B = pub["bank"].astype(np.float16)
    _, one, at = np.unique(B.reshape(-1, B.shape[-1] ** 2), axis=0, return_index=True, return_inverse=True)
    o = np.random.default_rng(seed).permutation(len(one))
    X = pub["donor_X"]
    m, s = X.mean(1, keepdims=True), X.std(1, keepdims=True)
    s = np.where(s > 0, s, 1)
    return {**{q: v for q, v in pub.items() if q not in ("bank", "donor_X")}, "pool": B.reshape(-1, *B.shape[-2:])[one][o], "place": np.argsort(o)[at.reshape(B.shape[:3])].astype(np.int16),
            "donor_half": ((X - m) / s).astype(np.float16), "donor_zero": m, "donor_scale": s}


def opened(z):
    """-> ``bank`` [groups, banks, places, 65, 65] and ``donor_X`` as the arms read them"""
    if "pool" not in z:
        return z
    pub = {q: v for q, v in z.items() if q not in ("pool", "place", "donor_half", "donor_zero", "donor_scale")}
    return {**pub, "bank": z["pool"].astype(np.float32)[z["place"]], "donor_X": (z["donor_half"].astype(np.float32) * z["donor_scale"] + z["donor_zero"]).astype(np.float32)}


def judge(pub, prv, logp):
    """``logp`` [arms, groups, recipients, questions, 4] -> mean loss [arms, groups, kinds (stable, rebound, swapped), side (inside, beyond, all)]"""
    lp = np.asarray(logp, float)
    if lp.shape[1:] != (len(prv["kind"]), 3, 2 * HALF, 4) or np.abs(np.exp(lp).sum(-1) - 1).max() > .001:
        raise RV.Refused("shape or sum of probabilities")
    l = -np.maximum(np.take_along_axis(lp, np.broadcast_to(prv["yq"][None, ..., None].astype(int), (*lp.shape[:-1], 1)), -1)[..., 0], np.log(1e-4))
    a = pub["away"][None, :, None]
    v = np.stack([(l * ~a).sum(-1) / HALF, (l * a).sum(-1) / HALF, l.mean(-1)], -1)
    return np.take_along_axis(v, np.argsort(prv["kind"], 1)[None, ..., None], 2)
