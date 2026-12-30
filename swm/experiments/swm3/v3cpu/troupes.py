"""A life of full problems from several kinds that nobody marks: one maker of operations is learned while every stored problem looks for its places and its code (results/swm3/v3cpu/DESIGN_TROUPE.md)
  troupes.py live SALT LIVES OUT LIFE ...     the maker after the first quarter and after all problems, and the words it holds -> OUT/life.<life>.pt, .json
  troupes.py test SALT LIVES OUT LIFE ...     new problems of the life's kinds and of kinds it never met -> OUT/test.<life>.json (needs the next life too)
  troupes.py read OUT"""
import functools
import glob
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import kindred as KE                                                                         # noqa: E402
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import kinds as KI, kindred as KN, lives as LI, maker as MK, pins, revise as RV, sharpen as SH, troupe as TR, unitbelief as UB  # noqa: E402

KINDS, EACH, NEW, FAR, AT = 3, 16, 2, 1, (64, 256, 1024)                                     # kinds a life, problems a kind, new problems a kind, new problems of each of three absent kinds
TEACH = dict(steps=900, blur=.4, hold=1., most=.3)


@functools.lru_cache(None)
def drawn(salt, lives):
    return [KI.either(op) for op, _ in KI.draw(salt, 2 * KINDS * lives)[0]]


def of(salt, lives, s, far=False):
    """The kinds of a life, or those it never meets"""
    a = KINDS * (2 * s + int(far))
    return list(range(a, a + KINDS))


def stream(salt, lives, s):
    """The life's problems in their order -> [(kind, number)]"""
    r = LI.S.rng("v3 troupes order", salt, s)
    return [(int(k), int(j)) for k, j in r.permutation([(k, j) for k in of(salt, lives, s) for j in range(EACH)])]


def problem(salt, lives, kind, part, j, fams):
    return KE.problem(f"troupes {salt}", kind, drawn(salt, lives)[kind], part, j, fams)


def stored(salt, lives, s):
    out = []
    for kind, j in stream(salt, lives, s):
        X, y, k, f, made = problem(salt, lives, kind, "live", j, E.TRAIN_FAM)
        Z = UB.seen(X, SH.ROWS)[:SH.ROWS]
        out.append(((Z, y[:SH.ROWS], k, KN.places(Z, y[:SH.ROWS], k, most=3)), f, made))
    return out


def live(salt, lives, out, s):
    P, t, facts = stored(salt, lives, s), time.process_time(), {}
    facts["true places on the list"] = sum(frozenset(map(frozenset, m)) in [frozenset(map(frozenset, w)) for w in p[3]] for p, _, m in P)
    keep = {}
    for name, n in (("quarter", len(P) // 4), ("all", len(P))):
        T = TR.Troupe([p for p, _, _ in P[:n]], seed=s)
        run = T.learn(**TEACH)
        W = [T.best(j, codes=256) for j in range(n)]
        tables = np.stack([w(*KE.A) for _, w in W]).astype(np.float32)
        true = [f(*KE.A) for _, f, _ in P[:n]]
        facts[name] = {"seconds": round(time.process_time() - t, 1), "loss, first and last tenth": [round(-float(np.mean(run[:len(run) // 10])), 4), round(-float(np.mean(run[-len(run) // 10:])), 4)],
                       "likeness": [near(a, b) for a, b in zip(tables, true)], "places right": sum(frozenset(map(frozenset, w)) == frozenset(map(frozenset, m)) for (w, _), (_, _, m) in zip(W, P))}
        keep[name] = {"M": T.M, "words": tables}
        t = time.process_time()
    torch.save(keep, os.path.join(out, f"life.{s}.pt"))
    json.dump({"life": s, **facts}, open(os.path.join(out, f"life.{s}.json"), "w"))


def near(a, b):
    """Likeness of two tables under the normal weight of the inputs, inputs turned round if that is better"""
    w = np.exp(-(KE.A[0] ** 2 + KE.A[1] ** 2) / 2).ravel()
    w /= w.sum()

    def c(a, b):
        for _ in range(2):                                                                   # units of their own, far values cut, once more
            a, b = (v - w @ v for v in (a.ravel().astype(float), b.ravel().astype(float)))
            a, b = (np.clip(v / np.sqrt(w @ v ** 2 + 1e-12), -5, 5) for v in (a, b))
        a, b = a - w @ a, b - w @ b
        return abs(w @ (a * b)) / np.sqrt((w @ a ** 2) * (w @ b ** 2) + 1e-12)
    return round(float(max(c(a, b), c(a.T, b))), 3)


def test(salt, lives, out, s):
    L = {q: torch.load(os.path.join(out, f"life.{q}.pt"), weights_only=False) for q in (s, (s + 1) % lives)}
    read = lambda q, part: [functools.partial(KE.swap.read, t) for t in L[q][part]["words"]]
    words = {"own, all": read(s, "all"), "own, quarter": read(s, "quarter"), "foreign": read((s + 1) % lives, "all"), "untaught": []}
    M = {"own, all": L[s]["all"]["M"], "own, quarter": L[s]["quarter"]["M"], "foreign": L[(s + 1) % lives]["all"]["M"], "untaught": MK.Maker(seed=s)}
    bed, R = KN.Bed(words["own, all"]), []
    for far in (False, True):
        for kind in of(salt, lives, s, far):
            for j in range(FAR if far else NEW):
                R.append(dict(kind=kind, absent=far, **one(problem(salt, lives, kind, "test", j, E.HELD_FAM), M, words, bed, 1000 * kind + j)))
    json.dump(dict(life=s, tests=R), open(os.path.join(out, f"test.{s}.json"), "w"))


def one(p, M, words, bed, seed):
    """All arms on one new problem"""
    (X, y, k, f, made), loss, right, sec = p, {}, {}, {}
    ask, true = np.arange(SH.ROWS, len(y)), frozenset(map(frozenset, made))
    a = y[ask]
    for m in AT:
        Z = UB.seen(X, m)
        t = time.process_time()

        def put(name, p, r=None):
            nonlocal t
            loss.setdefault(name, {})[str(m)] = round(float(-np.log(np.maximum(p[np.arange(len(a)), a], 1e-4)).mean()), 4)
            sec.setdefault(name, {})[str(m)] = round(time.process_time() - t, 1)
            if r is not None:
                right.setdefault(name, {})[str(m)] = round(float(r), 3)
            t = time.process_time()
        read = lambda U: SH.readout(np.c_[U, Z][:m].astype(np.float32), y[:m], k, np.c_[U, Z][ask].astype(np.float32))      # quantities and all inputs for every arm: words fitted to these labels must not judge themselves (V99)
        put("true", read(np.stack([f(Z[:, q], Z[:, r]) for q, r in made], 1)))
        put("raw, strong", KE.FO.strong(Z[:m], y[:m], k, Z[ask]))
        free = KN.places(Z[:m], y[:m], k, most=3)
        for n, q in M.items():
            where = free + [p for p in KN.places(Z[:m], y[:m], k, words[n], most=3)[3:] if p not in free] if len(words[n]) else free        # and where its own words fit
            P, say, _, _ = TR.birth(q, Z, y[:m], k, where, ask, seed=seed)
            put(n, P, say.get(true, 0))
        where = free + [p for p in KN.places(Z[:m], y[:m], k, words["own, all"], most=3)[3:] if p not in free]
        P, say, _, _ = TR.birth(M["own, all"], Z, y[:m], k, where, ask, seed=seed, codes=8, moves=0, olds=words["own, all"])
        put("recall", P, say.get(true, 0))
        w, q, _, _ = KN.birth(Z[:m], y[:m], k, bed, words["own, all"], seed=seed)
        put("bed of the same words", read(np.stack([w(Z[:, u], Z[:, v]) for u, v in q], 1)), frozenset(map(frozenset, q)) == true)
    return dict(d=int(X.shape[1]), k=k, loss=loss, right=right, seconds=sec)


def read(out):
    T = sorted((json.load(open(f)) for f in glob.glob(os.path.join(out, "test.*.json"))), key=lambda r: r["life"])
    H = sorted((json.load(open(f)) for f in glob.glob(os.path.join(out, "life.*.json"))), key=lambda r: r["life"])
    names, ends = list(T[0]["tests"][0]["loss"]), list(map(str, AT))
    say = lambda d: [round(float(x), 4) for x in RV.interval(d)] + [int((d > 0).sum())]
    R, top = {"lives": len(T)}, "own, all"
    for part, far in (("kinds of the life", False), ("absent kinds", True)):
        V = {q: np.array([[np.mean([t["loss"][q][m] for t in r["tests"] if t["absent"] == far]) for m in ends] for r in T]) for q in names}
        C = {f"{a} over {b}": {m: say(V[b][:, j] - V[a][:, j]) for j, m in enumerate(ends)} for a, b in [(top, q) for q in names if q != top] + [("untaught", "raw, strong"), ("own, quarter", "untaught"), ("foreign", "untaught")]}
        lead = V["raw, strong"] - V[top]
        R[part] = {"loss": {q: dict(zip(ends, np.round(v.mean(0), 4).tolist())) for q, v in V.items()}, "contrasts": C, "lead over the strongest conventional learner, change": {f"{ends[j]} to {ends[j + 1]}": say(lead[:, j + 1] - lead[:, j]) for j in range(len(ends) - 1)},
                   "weight on the true places": {q: {m: round(float(np.mean([t["right"][q][m] for r in T for t in r["tests"] if t["absent"] == far])), 2) for m in ends} for q in T[0]["tests"][0]["right"]}}
    R["seconds a birth"] = {q: {m: round(float(np.mean([t["seconds"][q][m] for r in T for t in r["tests"]])), 1) for m in ends} for q in names}
    R["lives"] = {"number": len(T), "seconds of learning": round(float(np.mean([r["all"]["seconds"] for r in H]))), "likeness of the words": {q: round(float(np.mean([np.mean(r[q]["likeness"]) for r in H])), 3) for q in ("quarter", "all")},
                  "places right, share": round(float(np.mean([r["all"]["places right"] / len(r["all"]["likeness"]) for r in H])), 2), "true places on the list, share": round(float(np.mean([r["true places on the list"] / len(r["all"]["likeness"]) for r in H])), 2)}
    return R


if __name__ == "__main__":
    receipt, a = pins.preflight(), sys.argv[1:]
    torch.set_num_threads(1)
    if a[0] == "read":
        print(json.dumps({"read_with": receipt, **read(a[1])}, indent=1).replace("\n    ", " "))
    else:
        os.makedirs(a[3], exist_ok=True)
        for s in map(int, a[4:]):
            f = os.path.join(a[3], f"{a[0] if a[0] == 'test' else 'life'}.{s}.json")
            if not os.path.exists(f):
                (live if a[0] == "live" else test)(a[1], int(a[2]), a[3], s)
                print("finished", a[0], s, flush=True)
