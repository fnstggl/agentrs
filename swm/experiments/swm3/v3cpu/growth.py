"""Do earlier discoveries make later ones cheaper, and is it the discoveries? (AR31-02 at small scale, results/swm3/v3cpu/DESIGN_GROWTH.md)
A language (chains.py) is learned from the first t finds of a life; formulas of families the life never met are then asked with 16, 32 and 64 labels, all with the same search.
  growth.py finds SALT DIR PART PARTS     computations found by the learner: own (one of every formula of volume I), again (the first four of the life in seven further draws each), alien
  growth.py language SALT DIR             languages, one after another, skipped when there or held by another process
  growth.py ask SALT DIR PART PARTS       the asked formulas
  growth.py read DIR
Arms at t finds: own (t different laws); alien (t computations no book holds, as many inputs); again (t finds as well, but of the first four laws only: equal practice, equal labels, equal work); at t = 0 the untaught curves all start from; counted (a person's curves, only how usual every choice is comes from the first t own finds: the person's language on equal terms); flat (the curves of own at 28,
every choice equally usual); line (one straight scale, no bend, the same search and reader: weighted sums of columns, nothing learned)"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
from swm2.investigation import sources as S                                                  # noqa: E402
from swm2.v3cpu import book as BK, chains as CH, formulas as FM, pins, revise as RV          # noqa: E402

FOLDS, SIZES, AT, FEW = 4, (4, 8, 16, 28), (16, 32, 64), 4
ONE = [n for n in FM.F if n.startswith("I.")]
file = lambda d, *a: os.path.join(d, "-".join(str(q).replace(" ", "_") for q in a) + ".pt")


def lives(salt):
    """Four lives: which formulas are asked (whole families), in which order the others are met"""
    fam, r = FM.families(), S.rng("v3 growth", salt)
    F = r.permutation(sorted({fam[n] for n in ONE})).tolist()
    ask = [[n for n in ONE if F.index(fam[n]) % FOLDS == j] for j in range(FOLDS)]
    return [(a, r.permutation([n for n in ONE if n not in a]).tolist()[:max(SIZES)]) for a in ask]


def kept(f, make):
    if not os.path.exists(f):
        v = make()
        torch.save(v, f + ".part")
        os.replace(f + ".part", f)
    return torch.load(f, weights_only=False)


def find(name, key, law=None):
    X, y, k, _, _ = FM.problem(name, key, law=law, cuts="varied")
    items = {}
    BK.store(items, "f", X, y, k)
    return items["f"]


def wanted(salt):
    """All finds the lives need: (kind, name, draw)"""
    L = lives(salt)
    return [("own", n, 0) for n in ONE] + [("again", n, j) for n in sorted({n for _, met in L for n in met[:FEW]}, key=ONE.index) for j in range(1, max(SIZES) // FEW)] + [("alien", n, 0) for n in ONE]


def finds(salt, d, part, parts):
    for q in wanted(salt)[int(part)::int(parts)]:
        kind, n, j = q

        def make():
            if kind != "alien":
                return find(n, (salt, "met", j))
            m = kept(file(d, "find", "own", n, 0), lambda: find(n, (salt, "met", 0)))[1]     # as many inputs as the own find has
            return find(f"alien {n}", (salt, "met"), law=(m, FM.alien(m, (salt, n))))
        print(*q, kept(file(d, "find", *q), make)[1], flush=True)


def memory(d, met, kind, t):
    """The first t finds of a life"""
    if kind == "again":
        q = [("again" if j else "own", n, j) for j in range(max(SIZES) // FEW) for n in met[:FEW]][:t]
    else:
        q = [("own" if kind == "counted" else kind, n, 0) for n in met[:t]]
    return {"/".join(map(str, a)): torch.load(file(d, "find", *a), weights_only=False) for a in q}


ARMS = [("own", t) for t in SIZES] + [("alien", t) for t in SIZES] + [("again", t) for t in SIZES if t > FEW] + [("counted", t) for t in SIZES]
ALL = [("line", 0), ("untaught", 0), ("person", 0), *ARMS, ("flat", max(SIZES))]


def language(salt, d):
    L = lives(salt)
    for kind, t in sorted(ARMS, key=lambda a: (-a[1], ARMS.index(a))):
        for i, (_, met) in enumerate(L):
            f, lock = file(d, "language", kind, t, i), os.path.join(d, f"lock-{kind}-{t}-{i}")
            if os.path.exists(f):
                continue
            try:
                os.mkdir(lock)
            except FileExistsError:
                continue
            how = dict(rounds=0, begin=(CH.person().scales, CH.person().bends)) if kind == "counted" else dict(rounds=3)      # every other arm of a life starts from the same random curves
            kept(f, lambda: CH.learned(memory(d, met, kind, t), seed=i, **how))
            print(kind, t, i, flush=True)


def ask(salt, d, part, parts):
    L = lives(salt)
    for i, n in [(i, n) for i, (a, _) in enumerate(L) for n in a][int(part)::int(parts)]:
        def make():
            X, y, k, _, _ = FM.problem(n, (salt, "asked"), cuts="varied")
            U, out = BK.unit(X), {}
            A, yq = U[512:1536], y[512:1536]
            lo = lambda p: float(-np.log(np.maximum(p[np.arange(1024), yq], 1e-4)).mean())
            for kind, t in ALL:
                G = CH.person() if kind == "person" else CH.line() if kind == "line" else CH.Grammar(*CH.start(seed=i)) if t == 0 else torch.load(file(d, "language", "own" if kind == "flat" else kind, t, i), weights_only=False)[0]
                G = CH.Grammar(G.scales, G.bends) if kind == "flat" else G
                for m in AT:
                    M = CH.Speaker([G], U[:m], y[:m], k, seed=ONE.index(n))
                    H = M.search()
                    w, P = M.forecasts(H, A)
                    out[f"{kind} {t}|{m}"], out[f"work {kind} {t}|{m}"] = lo(np.einsum("h,hrk->rk", w, P)), M.by[0].tried
                    if m == 16:
                        for a, p in zip(AT, M.reading(M.lock(H, U[256:512]), U[:64], y, A, AT)):
                            out[f"one {kind} {t}|{a}"] = lo(p)
                    out[f"locked {kind} {t}|{m}"] = lo(M.reading(M.lock(H, U[256:512]), U[:m], y, A, (m,))[0])      # one graph locked at m and read with the same m
            return out
        kept(file(d, "ask", n), make)
        print(i, n, flush=True)


def read(d):
    fam, have = FM.families(), [n for n in ONE if os.path.exists(file(d, "ask", n))]
    R = {n: torch.load(file(d, "ask", n), weights_only=False) for n in have}
    U = list(dict.fromkeys(fam[n] for n in have))
    get = lambda q: np.array([np.mean([[R[n][f"{q}|{m}"] for m in AT] for n in have if fam[n] == f], 0) for f in U])
    say = lambda v: {str(m): [round(float(x), 4) for x in RV.interval(v[:, j])] for j, m in enumerate(AT)}
    out = {"formulas": len(have), "families": len(U), "loss": {}, "one graph locked at 16": {}, "one graph locked at 16, 32, 64, read with as many": {}, "over": {}}
    for kind, t in ALL:
        out["loss"][f"{kind} {t}"], out["one graph locked at 16"][f"{kind} {t}"] = np.round(get(f"{kind} {t}").mean(0), 4).tolist(), np.round(get(f"one {kind} {t}").mean(0), 4).tolist()
        out["one graph locked at 16, 32, 64, read with as many"][f"{kind} {t}"] = np.round(get(f"locked {kind} {t}").mean(0), 4).tolist()
    for w in ("", "one ", "locked "):
        g = lambda q: get(w + q)
        top = max(SIZES)
        out["over"] |= {f"{w}own {top} over own {t}": say(g(f"own {t}") - g(f"own {top}")) for t in SIZES[:-1]} | {f"{w}own {top} over untaught": say(g("untaught 0") - g(f"own {top}")), f"{w}own {top} over line": say(g("line 0") - g(f"own {top}")), f"{w}own {top} over person": say(g("person 0") - g(f"own {top}")), f"{w}own {top} over flat": say(g(f"flat {top}") - g(f"own {top}")), f"{w}counted {top} over person": say(g("person 0") - g(f"counted {top}"))}
        out["over"] |= {f"{w}own {t} over {k} {t}": say(g(f"{k} {t}") - g(f"own {t}")) for k, t in ARMS if k != "own"}
        out["over"] |= {f"{w}growth {FEW} to {top}, own over {k}": say((g(f"own {FEW}") - g(f"own {top}")) - (g(f"{k} {FEW}" if k != "again" else f"own {FEW}") - g(f"{k} {top}"))) for k in ("alien", "again", "counted")}
    return out


if __name__ == "__main__":
    receipt = pins.preflight()
    torch.set_num_threads(1)
    a = sys.argv[1:]
    if a[0] == "read":
        print(json.dumps({"read_with": receipt, **read(a[1])}, indent=1))
    else:
        os.makedirs(a[2], exist_ok=True)
        {"finds": finds, "language": language, "ask": ask}[a[0]](*a[1:])
