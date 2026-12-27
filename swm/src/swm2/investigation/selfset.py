"""Tasks the learner sets itself when labels are few and rows are many.

On real tables good computations exist, but 32 to 128 labelled rows do not tell which (FAILURE_LEDGER V21). Rows without labels say nothing about the target, yet they show how the
inputs hang together: the learner predicts each of its own inputs from the others and notes which computations help there (``evidence``). A computation with such evidence needs less
support from the few labels. No label, no other table and no person is asked; which tasks are set follows from the inputs at hand."""
from __future__ import annotations

import numpy as np

from . import builder as U
from . import sources as S

D, NU = U.D, 512


def soft(v, own):
    a = v[own][np.isfinite(v[own])]
    c, q = np.median(a), np.subtract(*np.percentile(a, [75, 25]))
    q = q if q > 1e-9 else a.std() + 1e-9
    return np.clip(np.arcsinh((np.where(np.isfinite(v), v, c) - c) / q), -4, 4)


def tables(bank, key, B, n, table=None):
    """B regression problems from real tables with rows without labels. Half of the blocks of a table are for learning (n labelled rows, up to NU others whose target stays hidden), the
    other half judges. -> (World, [inputs of the unlabelled rows], [number of real inputs]). Inputs are scaled with all learning rows, the target with labelled ones."""
    q, X, Y, tags, free, real = U.NQ, np.zeros((B, D, n + U.NQ)), np.zeros((B, n + U.NQ)), [], [], []
    for i in range(B):
        r = S.rng("selfset", *key, i)
        while True:
            t = bank.tabs[int(r.integers(len(bank.tabs))) if table is None else table(i)]
            b = r.permutation(int(t["block"].max()) + 1)
            num = [j for j, (k, v) in enumerate(t["cols"]) if k == "num"]
            j = num[int(r.integers(len(num)))]
            v = t["cols"][j][1]
            ia, ib = [r.permutation(np.flatnonzero(np.isin(t["block"], x) & np.isfinite(v))) for x in (b[:len(b) // 2], b[len(b) // 2:])]
            if len(ia) < n + 128 or len(ib) < 128 or len(np.unique(v[ia[:n]])) < 8:
                continue
            ia, make = ia[:n + NU], []
            for c in r.permutation(len(t["cols"])):
                kind, u = t["cols"][c]
                if c == j or len(make) == D:
                    continue
                if kind == "num":
                    g = u[ia[:n]]
                    if np.isfinite(g).sum() > n // 2 and np.nanstd(g) > 1e-9:
                        make.append((c, None))
                else:
                    top, m = np.unique(u[ia[:n]][u[ia[:n]] >= 0], return_counts=True)
                    if len(top) > 1:
                        make += [(c, x) for x in top[np.argsort(-m, kind="stable")][:2 if len(top) != 2 else 1]]
            make = make[:D]
            if len(make) < 3:
                continue
            take = lambda ix: np.stack([t["cols"][c][1][ix] if x is None else (t["cols"][c][1][ix] == x).astype(float) for c, x in make])
            row = lambda ix: [a.tobytes() for a in np.nan_to_num(np.vstack([take(ix), v[ix]]).T, nan=-9.9e30)]
            seen = set(row(ia))                                                              # judging rows equal to ANY learning row are left out
            ib = ib[np.array([a not in seen for a in row(ib)], bool)]
            if len(ib) < 128:
                continue
            ib = ib[:q] if len(ib) >= q else np.concatenate([ib, r.choice(ib, q - len(ib))])
            ix, k = np.concatenate([ia[:n], ib, ia[n:]]), len(ia)
            own = np.r_[np.arange(n), np.arange(n + q, k + q)]
            x = np.stack([soft(a, own) for a in take(ix)])
            y = soft(v[ix], np.arange(n))
            if y[:n].std() < 1e-3:
                continue
            real.append(len(x))
            x = np.vstack([x, r.normal(0, 1, (D - len(x), len(ix)))]) if len(x) < D else x
            X[i], Y[i] = x[:, :n + q], y[:n + q]
            free.append(x[:, own]), tags.append(t["name"])                                   # labelled rows are rows as well
            break
    w = U.World(("selfset", *key), B, n, data=(X, Y))
    w.truth = tags
    return w, free, real


def evidence(x, real, seed=0, goals=None):
    """What helps in the tasks the learner sets itself: every input is predicted from the others; the gain of each possible first computation is measured on the rows themselves by
    exact leave-one-out error. -> {(operation, i, j): [gain in every task that does not contain i or j]}"""
    r, m = S.rng("evidence", seed, x.shape[1]), x.shape[1]
    goals = list(range(real)) if goals is None else goals
    X = np.repeat(np.concatenate([x, np.zeros((D, U.NQ))], 1)[None], len(goals), 0)
    Y = np.concatenate([x[goals], np.zeros((len(goals), U.NQ))], 1)
    for a, j in enumerate(goals):
        X[a, j] = r.normal(0, 1, m + U.NQ)
    w, out = U.World(("own goals", seed), len(goals), m, data=(X, Y)), {}
    P, C = w.candidates()
    s = w.promise(P, C)
    for (a, k, i, j), v in zip(P.tolist(), s.tolist()):
        if goals[a] not in (i, j) and i < real and j < real:
            out.setdefault((k, i, j), []).append(v)
    return out
