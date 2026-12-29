"""Twins for the shared path (R000076/F124, R000078/F127, R000079/F128, R000080/F129, R000081/F130): a donor's law under shifted sensors; beyond a border one of its quantities is a new composition g(f(a, b), c). In one twin f is an
operation of the learner's own history (*shared*), in the other one it never met (*unseen*); donor, rows, prefix labels, places, outer operation, questions are the same to the last digit. Beyond the border two exchangeable blocks A and B
of 16 rows each and 32 common ones. Which twin is which, the places, the operations and the answers stay with the judge"""
import numpy as np

from ..investigation import episodes as E
from . import revise as RV
from .fork import DONOR, FIRST, HALF, _rng

BLOCK, COMMON, BANKS, WORDS, APART = 16, 32, ("after 4", "after 16", "foreign"), 4, .12


def unit(f, r, n=4096):
    """An operation in units of its own"""
    v = np.asarray(f(*r.normal(size=(2, n))), float)
    m, s = float(v.mean()), float(v.std()) + 1e-9
    return lambda a, b: np.clip((np.asarray(f(a, b), float) - m) / s, -6, 6)


def pair(key, fams, ops, inner, outer=None, apart=.2):
    """``ops``: the donor's two operations; ``inner``: (shared f, unseen f'); ``outer``: g -> open part, replies [2 twins, 64 rows], judge's part. ``inner`` may be a function of the attempt that gives (f, f', g) anew (NESTED2);
    ``apart``: the least share of rows beyond the border on which the two twins say different things"""
    again = inner if callable(inner) else None
    for t in range(4000):
        r = _rng("nested", key, t)
        if again:
            *inner, outer = again(t)
        d, k, n = int(r.integers(8, E.D + 1)), int(r.integers(2, 5)), DONOR + 2048 + RV.REF
        X = r.normal(size=(n, d))
        cols = [int(i) for i in r.permutation(d)[:8]]
        old, new, c, node, side = (tuple(cols[:2]), tuple(cols[2:4])), cols[4:7], cols[7], int(r.integers(2)), int(r.choice([-1, 1]))
        inside = side * X[:, c] < 0
        U = [unit(f, r) for f in (ops if r.integers(2) else ops[::-1])]
        Q = np.stack([u(X[:, p[0]], X[:, p[1]]) for u, p in zip(U, old)], 1)
        G, laws = unit(outer, r), [Q]
        for f in inner:
            q = Q.copy()
            q[:, node] = G(unit(f, r)(X[:, new[0]], X[:, new[1]]), X[:, new[2]])
            q[:, node] = (q[:, node] - q[-RV.REF:, node].mean()) / (q[-RV.REF:, node].std() + 1e-9)
            laws.append(q)
        s = E._score(str(r.choice(list(fams))), r, np.concatenate(laws)).reshape(3, n)
        edges = np.quantile(s[0][-RV.REF:], np.arange(1, k) / k)
        L = [np.searchsorted(edges, v) for v in s]
        pool = np.arange(DONOR, DONOR + 2048)
        ins, out = pool[inside[pool]], pool[~inside[pool]]
        first, lots = ins[:FIRST], out[:2 * BLOCK + COMMON]
        rate = [float((L[i][out] != L[j][out]).mean()) for i, j in ((0, 1), (0, 2), (1, 2))]
        if len(np.unique(L[0][first])) < 2 or np.bincount(L[0][:DONOR], minlength=k).min() < DONOR / k / 3 or not all(.2 <= v <= .8 for v in rate[:2]) or not apart <= rate[2] <= .8 or any(len(np.unique(L[i][lots[b:b + BLOCK]])) < 2 for i in (1, 2) for b in (0, BLOCK)):
            continue
        asked = np.sort(np.r_[ins[200:200 + HALF], out[200:200 + HALF]])
        q, turn = r.permutation(k), r.permutation(2)
        zero, scale = r.normal(0, 3, (2, d)), np.exp(r.normal(0, 1, (2, d)))
        see = lambda i, x: np.concatenate([(x + zero[i]) * scale[i], np.zeros((len(x), E.D - d))], 1).astype(np.float32)
        true = [np.where(inside, L[0], L[1 + i]) for i in turn]
        pub = dict(d=d, k=k, donor_X=see(0, X[:DONOR]), donor_y=q[L[0][:DONOR]].astype(np.uint8), first=see(1, X[first]), first_y=q[L[0][first]].astype(np.uint8), lots=see(1, X[lots]), asked=see(1, X[asked]),
                   binding=np.array([p[::-1] if r.integers(2) else p for p in old]))
        prv = dict(unseen=turn, node=np.array(node), place=np.array(new), column=np.array(c), side=np.array(side), away=~inside[asked], rate=np.array(rate), yq=np.stack([q[y[asked]] for y in true]).astype(np.uint8))
        return pub, np.stack([q[y[lots]] for y in true]).astype(np.uint8), prv
    raise SystemExit("no pair found")


def pack(secret, F, words, G, strangers, each, fams):
    """``F[h]``: the two operations of a history; ``words[h]``: {"after 4", "after 16"}: [(name, table)] most used first; ``G[2 h + c]``: outer operations; ``strangers[h]``: histories (whose operation is f', whose words are the foreign bank)"""
    P, R, V = [], [], []
    for h in range(len(F)):
        near, far = strangers[h]
        own = {b: [t for _, t in words[h][b]] for b in BANKS[:2]} | {"foreign": [t for _, t in words[far]["after 16"]]}
        bank = np.zeros((len(BANKS), WORDS, *own["after 16"][0].shape), np.float16)
        for i, b in enumerate(BANKS):
            for j, t in enumerate(own[b][:WORDS]):
                bank[i, j] = t
        for c in range(2):
            for s in range(each):
                r = _rng("nested pick", secret, h, c, s)
                p, y, v = pair((secret, h, c, s), fams, list(F[h]), (F[h][c], F[near][int(r.integers(2))]), G[2 * h + c])
                P.append({**p, "history": h}), R.append(y), V.append({**v, "inner": np.array(c), "history": np.array(h)})
                P[-1]["bank"] = bank
    return shuffled(secret, P, R, V, len(F))


def pack_kinds(secret, F, words, fresh, strange, strangers, each, fams):
    """The same twins when every history is about a KIND (NESTED2): ``fresh(h, *key)`` a new operation of kind h, ``strange(h, *key)`` one of a kind no history has. ``each`` pairs for each of the two lived operations: twin f lived or new,
    g new, all of the kind; and one pair a history whose two f and g are strange. ``part`` in the judge's file: 0 own kind, 1 strange"""
    P, R, V = [], [], []
    for h in range(len(F)):
        own = {b: [t for _, t in words[h][b]] for b in BANKS[:2]} | {"foreign": [t for _, t in words[strangers[h]]["after 16"]]}
        bank = np.zeros((len(BANKS), WORDS, *own["after 16"][0].shape), np.float16)
        for i, b in enumerate(BANKS):
            for j, t in enumerate(own[b][:WORDS]):
                bank[i, j] = t
        for c, s in [(c, s) for c in range(2) for s in range(each)] + [(0, "strange")]:
            draw = strange if s == "strange" else fresh

            def anew(t, h=h, c=c, s=s, draw=draw):                                           # operations of a narrow kind are often almost one: drawn again until the twins differ
                return draw(h, c, s, "f", t) if s == "strange" else F[h][c], draw(h, c, s, "other f", t), draw(h, c, s, "g", t)
            p, y, v = pair((secret, h, c, s), fams, list(F[h]), anew, apart=APART)
            P.append({**p, "history": h}), R.append(y), V.append({**v, "inner": np.array(c), "history": np.array(h), "part": np.array(int(s == "strange"))})
            P[-1]["bank"] = bank
    return shuffled(secret, P, R, V, len(F))


def shuffled(secret, P, R, V, histories):
    o = _rng("nested order", secret).permutation(len(P))
    st = lambda D: {q: np.stack([D[i][q] for i in o]) for q in D[0]}
    pub = st(P)
    B = pub.pop("bank")
    pub["banks"] = np.stack([B[np.flatnonzero(pub["history"] == h)[0]] for h in range(histories)])
    return pub, {"replies": np.stack([R[i] for i in o])}, st(V)


ROWS = {"donor_X": ("donor_X",), "here": ("first", "lots", "asked")}


def compact(pub):
    """Rows in half precision after taking off zero and scale of every column (error below a thousandth of a spread)"""
    out = {q: v for q, v in pub.items() if q not in ("donor_X", "first", "lots", "asked")}
    for name, parts in ROWS.items():
        X = np.concatenate([pub[q] for q in parts], 1)
        m, s = X.mean(1, keepdims=True), X.std(1, keepdims=True)
        s = np.where(s > 0, s, 1)
        out |= {f"{name}_half": ((X - m) / s).astype(np.float16), f"{name}_zero": m, f"{name}_scale": s}
    return out


def opened(z):
    """-> donor_X, first [8], lots [A 0 to 15, B 16 to 31, common 32 to 63], asked [256]"""
    out = {q: v for q, v in z.items() if not q.endswith(("_half", "_zero", "_scale"))}
    X = {n: (z[f"{n}_half"].astype(np.float32) * z[f"{n}_scale"] + z[f"{n}_zero"]).astype(np.float32) for n in ROWS}
    e = X["here"]
    return {**out, "donor_X": X["donor_X"], "first": e[:, :FIRST], "lots": e[:, FIRST:FIRST + 2 * BLOCK + COMMON], "asked": e[:, FIRST + 2 * BLOCK + COMMON:]}
