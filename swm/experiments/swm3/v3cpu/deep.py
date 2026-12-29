"""Words made of words (results/swm3/v3cpu/DESIGN_DEEP.md): deep.py screen|second OUT.jsonl NUMBER ...; deep.py read|reads OUT.jsonl"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import born as BO, deep as DE, pins, population as PO, recognise as RC, revise as RV, sharpen as SH   # noqa: E402

N = SH.ROWS
loss = lambda p, a: round(float(-np.log(np.maximum(p[np.arange(len(a)), a], 1e-4)).mean()), 4)


def birth(X, y, k, seed, names=(), told=None):
    """Places on the (wider) table, a word there -> word, pairs, its quantities; the word is one, used twice"""
    d = X.shape[1] - len(names)
    where = [told] if told else DE.places(X, y, k, bars=[p for _, p in names])[0][:4]
    x, t, T = torch.as_tensor(X[:N]), torch.as_tensor(y[:N]).long(), []
    for i, (p, q) in enumerate(where):
        for j, (a, b) in enumerate(((p, q), (p, q[::-1]), (p[::-1], q), (p[::-1], q[::-1]))[:2 if told is None else 1]):
            w = BO.Word(seed * 1000 + 10 * i + j)
            BO.fit([w, w], (a, b), x, t, k, 120, 5e-3, seed)
            T.append((BO.held([w, w], (a, b), x, t, k), w, (a, b)))
    T.sort(key=lambda q: q[0])
    out = []
    for _, w, p in T[:2]:
        BO.fit([w, w], p, x, t, k, 360, 5e-3, seed + 1)
        out.append((BO.held([w, w], p, x, t, k), w, p))
    e, w, p = min(out + T[2:], key=lambda q: q[0])
    show = lambda i: i if i < d else names[i - d][1]
    return w, [tuple(show(i) for i in q) for q in p], np.stack([w(X[:, a], X[:, b]) for a, b in p], 1).astype(np.float32), round(e, 4)


def one(j):
    F, G = PO.draw("deep f", 9)[0], PO.draw("deep g", 8)[0]
    f, other, g = list(F.values())[j], list(F.values())[(j + 1) % 9], list(G.values())[j]
    out, t0 = dict(composition=j), time.time()
    X, y, k, P, Z, I = DE.problem(("screen", j), f, g, E.TRAIN_FAM)
    X2, y2, k2, P2, Z2, I2 = DE.problem(("screen", "fresh", j), f, g, E.HELD_FAM)
    a, a2 = y[N:], y2[N:]
    here = lambda V: loss(SH.readout(np.c_[V, X][:N], y[:N], k, np.c_[V, X][N:]), a)
    fresh = lambda V, m: loss(SH.readout(np.c_[V, X2][:m], y2[:m], k2, np.c_[V, X2][N:]), a2)
    none = np.zeros((len(X), 0), np.float32)
    out["raw"] = dict(here=here(none), fresh=[fresh(none, m) for m in (128, N)])
    out["true quantities"] = dict(here=here(Z), fresh=[fresh(Z2, m) for m in (128, N)])
    out["true inner ones"] = dict(here=here(I), fresh=[fresh(I2, m) for m in (128, N)])
    want = [frozenset((frozenset(p[:2]), p[2])) for p in P]

    def right(pairs):
        """How many of the two places are the true ones: an inner pair as material, and the third input"""
        return sum(frozenset(frozenset(v) if isinstance(v, tuple) else v for v in p) in want for p in pairs)

    def arm(name, known, seed=j):
        names, M = DE.material(known, X, y, k) if known else ([], none)
        w, p, V, e = birth(np.c_[X, M].astype(np.float32), y, k, seed, names)
        R = [DE.read({"new": w}, known, X2, y2, k2, m) for m in (128, N)]
        out[name] = dict(here=here(V), kept=e, right=right(p), material=sum(any(set(q) == set(t[:2]) for t in P) for _, q in names), fresh=[fresh(v, m) for (v, _), m in zip(R, (128, N))])
        return w
    flat = arm("flat birth", None)
    arm("true f known", {"f": f})
    arm("foreign f known", {"f": other})
    arm("from scratch, own word as material", {"f": flat})
    # f learned by the learner itself from one problem of depth one
    X1, y1, k1, P1, *_ = DE.problem(("screen", "one", j), f, None, E.TRAIN_FAM, depth=1)
    B, _ = BO.birth(X1, y1, k1, seed=100 + j)
    arm("own f from one earlier problem", {"f": B[0][1][0]})
    out["seconds"] = round(time.time() - t0)
    return out


def second(j):
    """After the first six: every (word, pair, third input) is tried, and the rival from scratch may bear words of three inputs"""
    F, G = PO.draw("deep f2", 9)[0], PO.draw("deep g2", 8)[0]
    f, other, g = list(F.values())[j], list(F.values())[(j + 1) % 9], list(G.values())[j]
    out, t0 = dict(composition=j), time.time()
    X, y, k, P, Z, I = DE.problem(("second", j), f, g, E.TRAIN_FAM)
    X2, y2, k2, P2, Z2, I2 = DE.problem(("second", "fresh", j), f, g, E.HELD_FAM)
    a, a2 = y[N:], y2[N:]
    here = lambda V: loss(SH.readout(np.c_[V, X][:N], y[:N], k, np.c_[V, X][N:]), a)
    fresh = lambda V, m: loss(SH.readout(np.c_[V, X2][:m], y2[:m], k2, np.c_[V, X2][N:]), a2)
    none = np.zeros((len(X), 0), np.float32)
    for q, V, V2 in (("raw", none, none), ("true quantities", Z, Z2), ("true inner ones", I, I2)):
        out[q] = dict(here=here(V), fresh=[fresh(V2, m) for m in (128, N)])

    def right(spots, places):
        s = lambda v: frozenset(frozenset(q[1:]) if isinstance(q, tuple) else q for q in v)
        deep, flat = [frozenset((frozenset(p[:2]), p[2])) for p in places], [frozenset(p) for p in places]
        return sum(s(v) in deep or s(v) in flat for v in spots)

    def arm(name, known, triples=False):
        where, _ = DE.spots(X, y, k, known, triples)
        e, w, p = DE.born(X, y, k, where[:4], known, seed=j)
        V = np.stack([w(torch.as_tensor(DE.laid(s, known, X))).numpy() for s in p], 1)
        R = [DE.used(w, known, X2, y2, k2, m, inputs=len(p[0])) for m in (128, N)]
        out[name] = dict(here=here(V), kept=round(e, 4), found=max(right(w_, P) for w_ in where[:4]), right=right(p, P), again=[right(s, P2) for _, s in R], fresh=[fresh(v, m) for (v, _), m in zip(R, (128, N))])
    arm("from scratch, pairs", None)
    arm("from scratch, triples", None, True)
    arm("true f known", {"f": f})
    arm("foreign f known", {"f": other})
    X1, y1, k1, *_ = DE.problem(("second", "one", j), f, None, E.TRAIN_FAM, depth=1)
    B, _ = BO.birth(X1, y1, k1, seed=100 + j)
    arm("own f from one earlier problem", {"f": B[0][1][0]})
    out["seconds"] = round(time.time() - t0)
    return out


def third(j, again=0):
    """The compositions of ``second`` again (opened, for development): how good must the first word be, and does moving both levels together repair it? The learner's own words after 1 and after 4 earlier problems"""
    F, G = PO.draw("deep f2", 9)[0], PO.draw("deep g2", 8)[0]
    f, g = list(F.values())[j], list(G.values())[j]
    out, t0 = dict(composition=j), time.time()
    X, y, k, P, Z, I = DE.problem(("second", j), f, g, E.TRAIN_FAM)
    X2, y2, k2, P2, Z2, I2 = DE.problem(("second", "fresh", j), f, g, E.HELD_FAM)
    a, a2 = y[N:], y2[N:]
    here = lambda V: loss(SH.readout(np.c_[V, X][:N], y[:N], k, np.c_[V, X][N:]), a)
    fresh = lambda V, m: loss(SH.readout(np.c_[V, X2][:m], y2[:m], k2, np.c_[V, X2][N:]), a2)
    L, words = BO.Founder(seed=j), {}
    for i in range(4):
        X1, y1, k1, *_ = DE.problem(("second", "one", j, i) if i else ("second", "one", j), f, None, E.TRAIN_FAM, depth=1)
        L.live(X1[:N], y1[:N], k1)
        if i in (0, 3):
            words[f"after {i + 1}"] = {m: DE.table(w) for m, w in L.words.items()}
    from swm2.v3cpu import swap
    words["true"] = {"f": DE.table(f)}
    for name, T in words.items():
        known = {m: (lambda u, v, t=t: swap.read(t, u, v)) for m, t in T.items()}
        where, _ = DE.spots(X, y, k, known)
        e, w, p = DE.born(X, y, k, where[:4], known, seed=j, again=again)
        V = np.stack([w(torch.as_tensor(DE.laid(s, known, X))).numpy() for s in p], 1)
        R = [DE.used(w, known, X2, y2, k2, m, inputs=len(p[0])) for m in (128, N)]
        out[name] = dict(here=here(V), kept=round(e, 4), words=len(T), spots=[[list(v) if isinstance(v, tuple) else v for v in s] for s in p], fresh=[fresh(v, m) for (v, _), m in zip(R, (128, N))])
        q = DE.together(w, p, known, X, y, k, seed=j)
        if q:
            e, w, p = q
            with torch.no_grad():
                V = np.stack([w(torch.as_tensor(X[:, list(s)])).numpy() for s in p], 1)
            R = [DE.used(w, None, X2, y2, k2, m, inputs=3) for m in (128, N)]
            out[f"{name}, together"] = dict(here=here(V), kept=round(e, 4), fresh=[fresh(v, m) for (v, _), m in zip(R, (128, N))])
    out["seconds"] = round(time.time() - t0)
    return out


def reads(f):
    R = [json.loads(q) for q in open(f)]
    arms = [q for q in R[0] if isinstance(R[0][q], dict)]
    v = lambda q, i: np.array([r[q]["here"] if i < 0 else r[q]["fresh"][i] for r in R])
    out = {"compositions": len(R), "loss (rest of the problem; fresh problem at 128, 1024 rows)": {q: [round(float(v(q, i).mean()), 3) for i in (-1, 0, 1)] for q in arms},
           "places of two (among the four likeliest spots; chosen; in the fresh problem at 128, 1024 rows)": {q: [round(float(np.mean([r[q][z] for r in R])), 2) for z in ("found", "right")] + [round(float(np.mean([r[q]["again"][i] for r in R])), 2) for i in (0, 1)] for q in arms if "right" in R[0][q]}}
    s = {i: np.minimum(v("from scratch, pairs", i).mean(), v("from scratch, triples", i).mean()) for i in (-1, 0, 1)}
    better = "from scratch, pairs" if s[1] == v("from scratch, pairs", 1).mean() else "from scratch, triples"
    for a, b in [("true quantities", "raw"), ("true inner ones", "raw"), ("from scratch, pairs", "raw"), ("from scratch, triples", "raw")] + [(a, b) for a in ("true f known", "own f from one earlier problem") for b in (better, "foreign f known")]:
        out[f"{a} over {b}"] = {n: RV.interval(v(b, i) - v(a, i)) for i, n in ((-1, "here"), (0, "fresh 128"), (1, "fresh 1024"))}
    out["better way from scratch"] = better
    return out


def read(f):
    R = [json.loads(q) for q in open(f)]
    arms = [q for q in R[0] if isinstance(R[0][q], dict)]
    v = lambda q, i: np.array([r[q]["here"] if i < 0 else r[q]["fresh"][i] for r in R])
    out = {"compositions": len(R), "loss (rest of the problem; fresh problem at 128, 1024 rows)": {q: [round(float(v(q, i).mean()), 3) for i in (-1, 0, 1)] for q in arms},
           "right places of two; right material of two": {q: [round(float(np.mean([r[q][z] for r in R])), 2) for z in ("right", "material")] for q in arms if "right" in R[0][q]}}
    for a, b in (("true quantities", "raw"), ("true inner ones", "raw"), ("flat birth", "raw"), ("true f known", "flat birth"), ("true f known", "foreign f known"), ("true f known", "from scratch, own word as material"), ("own f from one earlier problem", "flat birth"),
                 ("own f from one earlier problem", "from scratch, own word as material")):
        out[f"{a} over {b}"] = {n: RV.interval(v(b, i) - v(a, i)) for i, n in ((-1, "here"), (0, "fresh 128"), (1, "fresh 1024"))}
    return out


if __name__ == "__main__":
    receipt = pins.preflight()
    if sys.argv[1] in ("screen", "second", "third", "fourth"):
        for j in map(int, sys.argv[3:]):
            r = dict(screen=one, second=second, third=third, fourth=lambda j: third(j, 3))[sys.argv[1]](j)
            with open(sys.argv[2], "a") as h:
                h.write(json.dumps(r) + "\n")
    else:
        print(json.dumps({"read_with": receipt, **(read if sys.argv[1] == "read" else reads)(sys.argv[2])}, indent=1))
