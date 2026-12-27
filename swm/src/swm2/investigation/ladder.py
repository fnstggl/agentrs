"""Does a learner that searches with its own discoveries discover what its ancestor cannot? (EXECUTION_PRIORITIES 3: improvers I0 to I3 against a frozen ancestor)

A ladder world has levels of mechanisms. Level 1: two operations on two arguments. A mechanism of level g + 1 applies one mechanism of level g to the output of another one of
level g, so its size doubles: 2, 4, 8, 16 operations. Stage g of the experience holds tasks with ONE mechanism of level g each. An improver is the search procedure together with the
memory it searches with. It gets the tasks of a stage and returns a new memory; that memory is judged by a learner that solves fresh tasks from few rows with it.

  recursive    stage g is searched with the memory made in stages 1 to g - 1
  ancestor     the same procedure and the same tasks; what it finds is stored as well, but it never searches with it (self-improvement switched off). Same number of candidates:
               instead of its memory it combines equally many computations drawn at random from all with two operations
  first        searches with the memory of stage 1 at all later stages (improvement stopped after one generation)
  unrelated    searches with the memory another ladder has produced at the same stage
In a ``flat`` world the parts of every new level were never met before: then there must be nothing to gain.

The procedure itself (search, criterion, storing) is written by Claude and does not change; what changes from generation to generation is what it searches with."""
from __future__ import annotations

import functools

import numpy as np

from . import builder as U
from . import memory as Y
from . import sources as S

D, OPS, UNARY, COMM = U.D, U.OPS, U.UNARY, U.COMM
BIN, ONE = [o for o in OPS if o not in UNARY], [o for o in OPS if o in UNARY]             # UNARY also names operations on sequences, which do not exist here


@functools.lru_cache(None)
def short():
    """All computations of two operations on exactly two arguments."""
    out = []
    for i in BIN:
        a = (i, 0, 1)
        out += [(u, a, a) for u in ONE]
        for o in BIN:
            for k in (0, 1):
                out += [(o, a, k)] if o in COMM else [(o, a, k), (o, k, a)]
    for i in ONE:
        a = (i, 0, 0)
        for o in BIN:
            out += [(o, a, 1)] if o in COMM else [(o, a, 1), (o, 1, a)]
    return tuple(out)


def explained(v, parts):
    """Share of the variance of ``v`` (probe rows) that the best single computation among ``parts`` explains, in any order of arguments, on top of the plain inputs."""
    X = np.stack([U.std(p, len(p)) for p in Y.PROBE[:2]])
    base = np.linalg.lstsq(X.T, v, rcond=None)[0] @ X
    e, best = v - base, 1 - ((v - base) ** 2).mean() / v.var()
    for t in parts:
        for b in Y.behaviour(t):
            c = b - np.linalg.lstsq(X.T, b, rcond=None)[0] @ X
            r = (c @ e) / (c @ c + 1e-9)
            best = max(best, 1 - ((e - r * c) ** 2).mean() / v.var())
    return best


def ladder(seed, levels=4, k=4, flat=False):
    """-> list of levels, each a list of ``k`` trees with two arguments. In a flat world the parts of a new level are drawn fresh and appear nowhere else."""
    r, out = S.rng("ladder", seed, flat), []

    def first(avoid):
        while True:
            t = short()[int(r.integers(len(short())))]
            v = Y.behaviour(t)[0]
            if v.std() > 0.5 and np.abs(v - v.mean()).max() < 6 * v.std() and explained(v, [(o, 0, 1) if o in BIN else (o, 0, 0) for o in OPS if o in BIN]) < 0.6 and not any(Y.alike(t, q, 0.8) for q in avoid):
                return t

    def level(parts, avoid, g):
        got = []
        for _ in range(4000):
            i, j = r.permutation(len(parts))[:2] if len(parts) > 1 else (0, 0)
            outer, inner = parts[i], parts[j]
            t = U.put(outer, [inner, 1] if r.random() < 0.5 else [1, inner])
            v = Y.behaviour(t)[0]
            if not np.isfinite(v).all() or v.std() < 0.5 or np.abs(v - v.mean()).max() > 6 * v.std():
                continue
            if explained(v, [*parts, *got]) < 0.6 and not any(Y.alike(t, q, 0.8) for q in [*avoid, *got]):
                got.append(t)
                if len(got) == k:
                    return got
        return got
    for g in range(levels):
        if g == 0:
            L = []
            while len(L) < k:
                L.append(first(L))
        else:
            parts = out[-1]
            if flat:                                                                         # a whole ladder of its own below every level
                parts = []
                while len(parts) < k:
                    parts.append(first([q for l in out for q in l] + parts))
                for h in range(1, g):
                    parts = level(parts, [], h)
            L = level(parts, [q for l in out for q in l], g)
        out.append(L)
        if len(L) < k:
            return None
    return out


def world(key, B, n, mechs, noise=0.2, share=1.0, slots=8):
    def f(r, X, sp):
        if r.random() >= share:
            return U.V.hidden(r, X, int(r.integers(1, 3)), int(r.integers(1, 3)), "any", sp)[0], []
        i = int(r.integers(len(mechs)))
        return U.apply(mechs[i], [X[j] for j in r.permutation(D)[:2]], sp.ntr) * r.choice([-1, 1]) * r.uniform(0.8, 1.2), [i]
    return U.World(("ladder", *key), B, n, slots=slots, noise=noise, funcs=f)


def search(w, tools, turns=3, least=0.1, base=True):
    """The one procedure of all improvers and learners. Every turn: the best single step (single operations, all computations of two operations, ``tools``) against the best pair of
    tools, one inside the other; a pair is taken when it promises more than ``least`` above the single step (taking the first small gain is a trap: it blocks the pair)."""
    tools, full, start = list(tools), list(tools) + (list(short()) if base else []), w.loss()
    for _ in range(turns):
        w.library, w.reach = full, False
        P, C = w.candidates()
        s = w.promise(P, C)
        c, two = U.best(P, s, w.B, least), np.zeros(w.B, bool)
        for i in np.flatnonzero(~w.stopped) if tools else ():
            w.library = tools
            two[i] = w.ahead(i, least + (max(0.0, s[c[i]]) if c[i] >= 0 else 0.0))
            w.library = full
        was = w.stopped.copy()
        w.stopped |= two
        w.add(P, C, np.where(two, -2, c))
        w.stopped = np.where(two, was, w.stopped)
    return np.log(w.loss() / start)


def chance(seed, size):
    r = S.rng("ladder chance", *seed)
    return [short()[i] for i in r.permutation(len(short()))[:size]]


def improve(tools, store, key, mechs, count=32, n=128, group=8, noise=0.2, share=0.75):
    """One stage of experience: the improver searches ``count`` tasks with ``tools``; what holds up is put into ``store`` (Y.Memory). Returns candidates looked at."""
    cost = 0
    for g in range(0, count, group):
        w = world(("experience", *key, g), group, n, mechs, noise, share)
        search(w, tools)
        for i in range(w.B):
            for j in range(D, w.m[i]):
                t = Y.strip(w.trees[i][j])[0]
                if U.size(t)[1] >= 2 and U.size(t)[0] <= 2:
                    v = Y.worth(w, i, j)
                    if v > 0.1:
                        store.add(t, v, store.log["tasks"] + i)
        store.log["tasks"] += w.B
        cost += w.cost["candidates"]
    return cost


def found(store, mechs, k=16):
    return sum(any(Y.alike(m, t, 0.95) for t in store.library(k)) for m in mechs)


def examine(tools, key, mechs, count=24, n=48, group=8, least=0.2):
    G, cost = [], 0
    for g in range(0, count, group):
        w = world(("exam", *key, g), group, n, mechs)
        G += search(w, tools, least=least).tolist()
        cost += w.cost["candidates"]
    return {"gain": np.round(G, 4).tolist(), "candidates": cost}


def examine_exhaustive(key, mechs, count=24, n=48, least=0.2):
    """The strongest search without memory that a CPU can run: every pair of the 106 computations of two operations, one inside the other, competes with every single step on each of
    two turns. Same problems as ``examine``."""
    G, cost, tools = [], 0, list(short())
    for g in range(0, count, 8):
        w = world(("exam", *key, g), 8, n, mechs)
        for i in range(w.B):                                                                 # one at a time: a pair search looks at some three million candidates
            q = w.clone([i])
            G += search(q, tools, turns=2, least=least, base=False).tolist()
            cost += q.cost["candidates"]
    return {"gain": np.round(G[:count], 4).tolist(), "candidates": cost}


def conventional(w):
    """Ordinary regression on the rows of World ``w``: the method and its strength chosen by 5-fold error for every problem (ridge, kernel ridge, Gaussian process, nearest neighbours,
    forest, boosting). -> (log loss relative to the start, names)"""
    from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold, cross_val_score
    from sklearn.neighbors import KNeighborsRegressor
    import warnings
    G, names, n = [], [], w.n
    for i in range(w.B):
        X, y, start = w.Z[i, :D].T, w.y[i], w.loss()[i]
        M = {**{f"ridge {a}": Ridge(a) for a in (0.3, 3, 30)}, **{f"kernel {g_} {a}": KernelRidge(kernel="rbf", gamma=g_, alpha=a) for g_ in (0.03, 0.1, 0.3, 1.0) for a in (0.03, 0.3)},
             "process": GaussianProcessRegressor(ConstantKernel(1.0) * RBF([1.0] * D) + WhiteKernel(0.1), normalize_y=True, random_state=0), "near 5": KNeighborsRegressor(5),
             "forest": ExtraTreesRegressor(200, min_samples_leaf=2, random_state=0), "boosting": GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=0)}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = {k: cross_val_score(m, X[:n], y[:n], cv=KFold(5, shuffle=True, random_state=0), scoring="neg_mean_squared_error").mean() for k, m in M.items()}
            b = max(s, key=s.get)
            e = ((M[b].fit(X[:n], y[:n]).predict(X[n:]) - y[n:]) ** 2).mean()
        G.append(float(np.log(e / start)))
        names.append(b)
    return G, names


def examine_conventional(key, mechs, count=24, n=48):
    G, names = [], []
    for g in range(0, count, 8):
        a, b = conventional(world(("exam", *key, g), 8, n, mechs))
        G, names = G + a, names + b
    return {"gain": np.round(G[:count], 4).tolist(), "chosen": names[:count]}
