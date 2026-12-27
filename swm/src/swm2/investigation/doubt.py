"""When does what I know not apply here? (master directive: competing hypotheses, prior rejection)

A search over many hypotheses always finds something. With a memory that belongs to another world, the best of 150 thousand combinations of stored computations looks good on 48 rows
and is worse than nothing on new ones. Three ways to decide whether the best hypothesis of a class is accepted. Classes: one more step ("single") and two stored computations, one
inside the other ("pair").

  fixed    one threshold on the leave-one-out gain (what every search here did until now), or one threshold per class tuned on rehearsals
  null     the same search is made on residuals whose rows were exchanged, where nothing can be found; a class is believed only as far as it does better than that. No experience needed.
           (The maximum-statistic permutation test; known statistics, not a discovery of the learner.)
  trust    from rehearsals (tasks of its own past with rows it kept back) the learner estimates how much of a promised gain comes true, per class: a small regression on the promised
           gain and what the scrambled search promises. A learned update of belief in a class of hypotheses; no true mechanism and no examination row is used.
"""
from __future__ import annotations

import numpy as np

from . import builder as U
from . import ladder as L
from . import sources as S

CLASSES = ("single", "pair")


def residuals(w, i, K, r):
    """The present residual of problem i on the learning rows, and ``K`` versions with exchanged rows. [K + 1, n]"""
    e = (w.y - w.p)[i, :w.n]
    return np.stack([e, *[e[r.permutation(w.n)] for _ in range(K)]]).astype(np.float32)


class Gains:
    """Leave-one-out gain of candidates for problem i, for many residuals at once: the scrambled searches cost a few more columns in products that are needed anyway."""

    def __init__(self, w, i, E):
        f, m, n = np.float32, w.m[i], w.n
        self.n, self.E, self.E2 = n, E, E ** 2
        self.Z, self.G, self.lam, self.h = w.Z[i, :m, :n].astype(f), w.Gi[i][:m, :m].astype(f), f(w.lam[i]), w.h[i].astype(f)
        self.base = np.log((self.E2 / np.maximum(1 - self.h, 0.02) ** 2).mean(1))
        self.best, self.what = np.full(len(E), -np.inf), None

    def __call__(self, C):
        """[N, n] -> [N, K + 1]"""
        qz = C @ self.Z.T
        w = qz @ self.G
        r1 = C - w @ self.Z
        den = np.maximum((C ** 2).sum(1) + self.lam - (qz * w).sum(1), 1e-6)
        d2 = 1 / np.maximum(1 - self.h - r1 ** 2 / den[:, None], 0.02) ** 2
        r = (C @ self.E.T) / den[:, None]
        q = (d2 @ self.E2.T - 2 * r * ((r1 * d2) @ self.E.T) + r ** 2 * (r1 ** 2 * d2).sum(1)[:, None]) / self.n
        g = self.base - np.log(np.maximum(q, 1e-6))
        g[np.abs(C).max(1) < 1e-6] = -np.inf
        return g

    def look(self, C, tag):
        g = self(C.astype(np.float32))
        c = int(g[:, 0].argmax())
        if g[c, 0] > self.best[0]:
            self.what = tag(c)
        self.best = np.maximum(self.best, g.max(0))


def single(w, i, P, C, E, chunk=20000):
    """Best next step of problem i: (gains [K + 1], index in P)"""
    g, own = Gains(w, i, E), np.flatnonzero(P[:, 0] == i)
    for s in range(0, len(own), chunk):
        g.look(C[own[s:s + chunk], :w.n], lambda c, s=s: int(own[s + c]))
    return g.best, g.what


def pair(w, i, tools, E, chunk=20000):
    """Best pair of tools, one inside the other: (gains [K + 1], (value, tag, k, slot, inputs))"""
    was, w.library = w.library, list(tools)
    I, tag = w.inner(i)
    g, n, X, J_ = Gains(w, i, E), w.n, w.Z[i, :U.D, :w.n].astype(np.float32), I[:, :w.n].astype(np.float32)
    for k, t in enumerate(tools):
        a = U.size(t)[0]
        rest = U.places(a - 1, U.D) if a > 1 else np.zeros((1, 0), int)
        for slot in range(a):
            per = max(1, chunk // len(rest))
            for s0 in range(0, len(I), per):
                J, args, q = J_[s0:s0 + per, None], [], 0
                for v in range(a):
                    args.append(np.broadcast_to(J if v == slot else X[rest[:, q]][None], (len(J), len(rest), n)))
                    q += v != slot
                c = U.swift(t, args, n).reshape(-1, n)
                w.cost["candidates"] += len(c)
                g.look(c, lambda c, s0=s0, k=k, slot=slot, rest=rest: (I[s0 + c // len(rest)], tag[s0 + c // len(rest)], k, slot, rest[c % len(rest)]))
    w.library = was
    return g.best, g.what


def features(g):
    """What the learner knows about the best hypothesis of a class: promised gain, what the same search promises where nothing can be found (mean, spread), and the excess."""
    z = g[1:]
    return np.array([1.0, g[0], z.mean(), z.std(), max(0.0, g[0] - z.max())])


def fixed(single=0.2, pair=0.2):
    """The usual rule. A pair must promise more than the single step by its threshold as well."""
    return lambda F, n: np.array([F[0][1] - single, F[1][1] - pair - max(0.0, F[0][1] if F[0][1] > single else 0.0)])


def null(least=0.05):
    """Excess over the best of the scrambled searches; the class with the larger excess goes first."""
    return lambda F, n: np.array([f[4] - least for f in F])


def trust(W):
    """``W`` {class: weights}: predicted gain that comes true, minus a small price of one more node."""
    return lambda F, n: np.array([float(W[c] @ f) for c, f in zip(CLASSES, F)]) - 0.03


def grow(w, tools, rule, turns=3, K=19, key=("doubt",), full=None, record=None):
    """Grow programs; ``rule(features of both classes, rows)`` -> worth of each class, the larger one is taken when above 0. ``record``: list that receives (features, gain that came
    true, for both classes) of every turn; the independent rows are read for that only."""
    tools, full, start, r = list(tools), list(tools) + (list(L.short()) if full is None else list(full)), w.loss(), S.rng("scramble", *key)
    for _ in range(turns):
        w.library, w.reach = full, False
        P, C = w.candidates()
        choice, two = np.full(w.B, -1), np.zeros(w.B, bool)
        for i in np.flatnonzero(~w.stopped):
            E = residuals(w, i, K, r)
            a, ia = single(w, i, P, C, E)
            b, ib = pair(w, i, tools, E) if tools and w.m[i] + 2 <= w.M else (np.full(K + 1, -9.0), None)
            F = [features(a), features(b)]
            v = rule(F, w.n)
            if ib is None:
                v[1] = -9
            if record is not None:
                record.append((F, came_true(w, i, P, C, ia, ib)))
            if v.max() <= 0:
                continue
            if v[1] > v[0]:
                put(w, i, ib)
                two[i] = True
            else:
                choice[i] = ia
        was = w.stopped.copy()
        w.stopped |= two
        w.add(P, C, np.where(two, -2, choice))
        w.stopped = np.where(two, was, w.stopped)
    return np.log(w.loss() / start)


def put(w, i, found):
    v, tag, k, slot, rest = found
    m = w.m[i]
    w.Z[i, m] = v
    w.note(i, *tag)
    a = [int(q) for q in rest]
    a.insert(slot, int(m))
    w.Z[i, m + 1] = U.apply(w.library[k], [w.Z[i, q] for q in a], w.n)
    w.note(i, k, a)
    w.m[i] += 2


def came_true(w, i, P, C, ia, ib):
    """Gain on rows that were not used, for the best hypothesis of both classes (only for rehearsals and measurement)."""
    now, out = w.loss()[i], []
    for c, f in enumerate((ia, ib)):
        if f is None:
            out.append(np.nan)
            continue
        q = w.clone([i])
        if c == 0:
            q.add(P[f:f + 1] * [0, 1, 1, 1], C[f:f + 1], [0])
        else:
            put(q, 0, f)
            q.fit()
        out.append(float(np.log(now / q.loss()[0])))
    return out


def rehearse(tools, W, turns=3, rule=None, key=("r",), K=19):
    """Practice on own past tasks: worlds whose "independent" rows are rows the learner kept back. -> records of every turn"""
    rec = []
    for g, w in enumerate(W):
        grow(w, tools, rule or fixed(0.0, 0.0), turns, K, (*key, g), record=rec)
    return rec


def learn(rec, prior=None, strength=4.0):
    """Ridge regression of the gain that came true on the features, per class, towards ``prior`` (default: believe the excess over the scrambled search). Few rehearsals change little."""
    W = {}
    for c, name in enumerate(CLASSES):
        w0 = np.array([0, 0, 0, 0, 1.0]) if prior is None else prior[name]
        X = np.array([F[c] for F, t in rec if np.isfinite(t[c])])
        y = np.array([np.clip(t[c], -1.5, 3) for F, t in rec if np.isfinite(t[c])])
        if not len(y):
            W[name] = w0
            continue
        W[name] = w0 + np.linalg.solve(X.T @ X + strength * np.eye(5) * [0.2, 1, 1, 1, 1], X.T @ (y - X @ w0))
    return W


def tune(rec):
    """The fixed rule with the best thresholds for the same rehearsals: every recorded turn counts as one decision. The strong conventional opponent of ``trust``."""
    grid, best = (0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.9, 1.3, 9.0), None
    for a in grid:
        for b in grid:
            f, v = fixed(a, b), 0.0
            for F, t in rec:
                u = f(F, 0)
                u = np.where(np.isfinite(t), u, -9)
                v += np.clip(t[int(u.argmax())], -1.5, 3) if u.max() > 0 else 0.0
            if best is None or v > best[0] + 1e-9:
                best = (v, a, b)
    return best[1:]
