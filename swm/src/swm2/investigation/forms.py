"""Operations the learner makes itself.

Everywhere else on this track a program is built from eight operations written by Claude; a mechanism outside their closure cannot be found, and the worlds shared 14 mechanisms
(FAILURE_LEDGER V19). Here the hidden mechanisms are arbitrary smooth functions of two quantities that no short formula describes. The learner

  1. fits a free surface over every pair of quantities when nothing it knows explains a task (``Forms.meet``),
  2. recognises the same surface in other tasks, whatever inputs, sign and size it comes with there,
  3. sharpens it with the rows of all these tasks together (``Forms.sleep``: which function and where, then what the functions look like, in turns),
  4. stores it as a new operation, usable like the eight others, also inside later surfaces: a function of a stored computation and one more input.

Written by Claude: that an unknown mechanism is a smooth function of two quantities next to a linear part, the basis, the way of pooling. Learned: the operations themselves, which tasks
share them, what is built on them. No true function, task label or number of functions is given."""
from __future__ import annotations

import functools

import numpy as np

from . import builder as U
from . import invent as V
from . import ladder as L
from . import memory as Y
from . import sources as S

D = U.D
CEN = np.linspace(-3.5, 3.5, 11)                                                             # centres of the basis; its functions are 0.7 wide
FINE = np.linspace(-4, 4, 81)
TAU = (0.3, 3.0, 30.0)                                                                       # size of a free surface in units of the noise, by leave-one-out error
RHO = 30.0                                                                                   # the same for the weight of a known function


def phi(u):
    return np.exp(-0.5 * ((np.clip(u, -4, 4)[..., None] - CEN) / 0.7) ** 2)


# ---------------------------------------------------------------- hidden functions of the worlds
class Net:
    """A random smooth function of two standardised quantities."""

    def __init__(self, r, width=6):
        self.a, self.w, self.b, self.k = r.normal(0, 1, width), r.normal(0, 1.3, (width, 2)), r.uniform(-2, 2, width), r.integers(0, 2, width)

    def __call__(self, u, v):
        h = np.asarray(u)[..., None] * self.w[:, 0] + np.asarray(v)[..., None] * self.w[:, 1] + self.b
        return (np.where(self.k == 1, np.sin(h), np.tanh(h)) @ self.a).astype(np.asarray(u).dtype)


@functools.lru_cache(None)
def _probe():
    r = S.rng("forms", "probe")
    return r.normal(0, 1, (2, 1500))


def additive(v, u):
    """Share of the variance that functions of the single quantities explain."""
    F = np.concatenate([phi(u[0]), phi(u[1]), np.ones((len(v), 1))], 1)
    e = v - F @ np.linalg.solve(F.T @ F + 0.1 * np.eye(F.shape[1]), F.T @ v)
    return 1 - e.var() / v.var()


def unknown(name, seed, count=4, avoid=()):
    """``count`` operations named name0, name1 .. outside the language: single quantities explain less than half of them, no computation of two operations more than 60%, and no two are
    alike. -> trees with two arguments; the functions are entered in the table of operations under these names."""
    r, u, out = S.rng("forms", "unknown", name, seed), _probe(), []
    while len(out) < count:
        f = Net(r)
        v = f(u[0], u[1])
        v = (v - v.mean()) / (v.std() + 1e-9)
        t = (f"{name}{len(out)}", 0, 1)
        if np.abs(v).max() > 5 or additive(v, u) > 0.5:
            continue
        V.LEARNED[t[0]] = f
        if L.explained(U.apply(t, [Y.PROBE[0], Y.PROBE[1]], Y.PROBE.shape[1]), L.short()) > 0.6 or any(Y.alike(t, q, 0.7) for q in [*out, *avoid]):
            continue
        out.append(t)
    return out


def ladder(seed, levels=3, k=4):
    """Level 1: k unknown functions of two inputs. Level g: k NEW unknown functions, each of a computation of level g - 1 and one more input. -> [[trees]] with 2, 3, .. arguments"""
    out = [unknown(f"u{seed}_1_", seed, k)]
    for g in range(2, levels + 1):
        r, new = S.rng("forms", "ladder", seed, g), unknown(f"u{seed}_{g}_", (seed, g), k)
        inner = r.permutation(k)
        out.append([(t[0], out[-1][inner[i]], g) for i, t in enumerate(new)])
    return out


def world(key, B, n, mechs, noise=0.2, share=1.0):
    def f(r, X, sp):
        if r.random() >= share:
            return 0 * X[0], []
        i = int(r.integers(len(mechs)))
        a = U.size(mechs[i])[0]
        return U.apply(mechs[i], [X[j] for j in r.permutation(D)[:a]], sp.ntr) * r.choice([-1, 1]) * r.uniform(0.8, 1.2), [i]
    return U.World(("forms", *key), B, n, noise=noise, funcs=f)


# ---------------------------------------------------------------- the learner
def ground(X, y):
    """Linear part and noise. -> inverse kernel, weights"""
    n = len(y)
    G = np.linalg.inv(np.eye(n) + 100.0 + 3.0 * X.T @ X)
    return G, G @ y


def ones(G, a, C, y):
    """Leave-one-out error with ONE more quantity, for every row of C [m, n]. -> [m]"""
    u = C @ G
    den = 1 / RHO + (u * C).sum(1)
    w = a[None] - u * ((C @ a) / den)[:, None]
    d = np.diag(G)[None] - u ** 2 / den[:, None]
    return ((w / np.maximum(d, 1e-3)) ** 2).mean(1)


def surfaces(X, y, A, B, chunk=48):
    """Leave-one-out error with a free surface over the quantities A[k], B[k]. -> [m, len(TAU)]"""
    n, out = len(y), np.zeros((len(A), len(TAU)))
    K0 = np.eye(n) + 100.0 + 3.0 * X.T @ X
    for s in range(0, len(A), chunk):
        a, b = phi(A[s:s + chunk]), phi(B[s:s + chunk])
        Q = (a @ a.swapaxes(1, 2)) * (b @ b.swapaxes(1, 2))                                  # a surface over two quantities: product of the two kernels
        for k, tau in enumerate(TAU):
            G = np.linalg.inv(K0 + tau * Q)
            out[s:s + chunk, k] = (((G @ y) / np.maximum(np.diagonal(G, axis1=1, axis2=2), 1e-3)) ** 2).mean(1)
    return out


@functools.lru_cache(64)
def pairs(tags, both):
    """Pairs of quantities; at most one is a stored computation, and it does not contain the other quantity. ``both`` orders, or each pair once."""
    has = lambda t: {t} if isinstance(t, int) else set().union(*[has(q) for q in t[1:]])
    H = [has(t) for t in tags]
    P = [(a, b) for a in range(len(tags)) for b in range(D) if a != b and not H[a] & H[b] and (a >= D or both or a < b)]
    return np.array(P + [(b, a) for a, b in P if both and a >= D])


class Grid:
    """A learned operation: coefficients of the basis, looked up on a fine grid."""

    def __init__(self, W):
        self.W = np.asarray(W, float)
        f = phi(FINE)
        self.T = (f @ self.W @ f.T).astype(np.float32)

    def __call__(self, u, v):
        x, y = [np.clip((np.clip(np.asarray(q), -4, 4) + 4) * 10, 0, 79.999) for q in (u, v)]
        i, j = x.astype(np.int32), y.astype(np.int32)
        x, y = (x - i).astype(np.float32), (y - j).astype(np.float32)
        T = self.T
        return ((T[i, j] * (1 - x) + T[i + 1, j] * x) * (1 - y) + (T[i, j + 1] * (1 - x) + T[i + 1, j + 1] * x) * y).astype(np.asarray(u).dtype)


class Forms:
    """Memory of own operations. ``rows``: the learner's experience (inputs and answers of tasks it met). ``fits[t]``: (operation, first quantity, second quantity) or None."""

    def __init__(self, name="f", least=0.2, better=0.1, pool=True):
        self.name, self.least, self.better, self.pool = name, least, better, pool
        self.ops, self.made, self.rows, self.fits, self.cost, self.old = {}, 0, [], [], {"known": 0, "surfaces": 0}, []
        self.support, self.fixed, self.log = {}, {}, []

    def values(self, X):
        """Quantities: the inputs, and the stored computations of earlier levels at all places. -> (values, trees)"""
        Q, tag = [x for x in X], list(range(D))
        for t in self.old:
            for g in U.places(U.size(t)[0], D):
                Q.append(U.apply(t, [X[v] for v in g], X.shape[1])), tag.append(U.put(t, [int(v) for v in g]))
        return np.array(Q), tuple(tag)

    def known(self, X, y, Q, tags, G=None):
        """Best stored operation on any two quantities. -> (leave-one-out error, operation, a, b)"""
        G, a = ground(X, y) if G is None else G
        best, P = (np.inf, None, 0, 0), pairs(tags, True)
        for k, f in {**self.fixed, **self.ops}.items():
            C = U.std(f(Q[P[:, 0]], Q[P[:, 1]]), len(y))
            e = ones(G, a, C, y)
            self.cost["known"] += len(P)
            j = int(e.argmin())
            if e[j] < best[0]:
                best = (float(e[j]), k, int(P[j, 0]), int(P[j, 1]))
        return best

    def free(self, X, y, Q, tags):
        P = pairs(tags, False)
        e = surfaces(X, y, Q[P[:, 0]], Q[P[:, 1]])
        self.cost["surfaces"] += e.size
        j, k = np.unravel_index(int(e.argmin()), e.shape)
        return float(e[j, k]), TAU[k], int(P[j, 0]), int(P[j, 1])

    def meet(self, X, y):
        """One task: explained by what is known, by a new surface, or by nothing."""
        Q, tags = self.values(X)
        base = ground(X, y)
        zero = float(((base[1] / np.diag(base[0])) ** 2).mean())
        e, k, a, b = self.known(X, y, Q, tags, base)
        fit = (k, a, b) if k and np.log(zero / e) > self.least else None
        s, tau, c, d = self.free(X, y, Q, tags)
        if np.log(zero / s) > self.least and np.log(min(e, zero) / s) > self.better:         # nothing known does it: a new operation, for now from this task alone
            k = f"{self.name}{self.made}"
            self.made, fit = self.made + 1, (k, c, d)
            self.ops[k] = self.shape([(X, y, Q[c], Q[d], 1.0)], tau)
        self.rows.append((X, y, Q, tags)), self.fits.append(fit)
        return fit

    def shape(self, data, tau=3.0, rounds=3):
        """The operation from the rows of all tasks that use it. The linear part of every task is unknown and integrated out exactly (otherwise its accidents end up in the operation);
        weights and the common surface in turns."""
        n0, one = len(CEN), len(data) == 1
        F = [np.einsum("na,nb->nab", phi(a), phi(b)).reshape(len(y), -1) for _, y, a, b, _ in data]
        N, w = [np.linalg.inv(np.eye(len(y)) + 100.0 + 3.0 * X.T @ X) for X, y, *_ in data], [s for *_, s in data]
        Q, q = [f.T @ g @ f for f, g in zip(F, N)], [f.T @ (g @ y) for f, g, (_, y, *_) in zip(F, N, data)]
        for _ in range(1 if one else rounds):
            W = np.linalg.solve(np.eye(n0 * n0) / tau + sum(v * v * a for v, a in zip(w, Q)), sum(v * b for v, b in zip(w, q)))
            w = [float((W @ b) / (W @ a @ W + 1e-3 * np.abs(W @ b) + 1e-9)) for a, b in zip(Q, q)]
        u, W = _probe(), W.reshape(n0, n0)
        return Grid(W / (np.einsum("na,ab,nb->n", phi(u[0]), W, phi(u[1])).std() + 1e-9))

    def doubles(self, level=0.9):
        """Two operations that differ only by what a linear part can absorb are one; the one with less support goes."""
        u, K, out = _probe(), sorted(self.ops, key=lambda k: -self.support.get(k, 0)), []
        Z = np.vstack([u, np.ones(u.shape[1])]).T
        P = np.eye(u.shape[1]) - Z @ np.linalg.pinv(Z)
        v = {k: [q / np.linalg.norm(q) for q in (P @ self.ops[k](u[0], u[1]), P @ self.ops[k](u[1], u[0]))] for k in K}
        for i, k in enumerate(K):
            if any(abs(v[k][o] @ v[q][0]) > level for q in K[:i] if q not in out for o in (0, 1)):
                out.append(k)
        for k in out:
            del self.ops[k]
        return len(out)

    def sleep(self, rounds=4):
        """Consolidation. Every remembered task: which operation, where? Then every operation from all of its tasks. Operations nobody uses any more are forgotten."""
        for _ in range(rounds if self.pool else 0):
            use = {}
            for t, (X, y, Q, tags) in enumerate(self.rows):
                if not (self.ops or self.fixed):
                    break
                G = ground(X, y)
                zero = float(((G[1] / np.diag(G[0])) ** 2).mean())
                e, k, a, b = self.known(X, y, Q, tags, G)
                self.fits[t] = (k, a, b) if np.log(zero / e) > self.least else None
                if self.fits[t] and k in self.ops:
                    s = float(np.sign(U.std(self.ops[k](Q[a], Q[b]), len(y)) @ G[1]))
                    use.setdefault(k, []).append((X, y, Q[a], Q[b], s))
            self.ops, self.support = {k: self.shape(v) for k, v in use.items()}, {k: len(v) for k, v in use.items()}
            self.doubles()
        self.support = {}
        for f in self.fits:
            if f:
                self.support[f[0]] = self.support.get(f[0], 0) + 1

    def library(self, support=2):
        """Own operations, most used first, as computations with two arguments that every search of this track can use."""
        K = sorted((k for k in self.ops if self.support.get(k, 0) >= support), key=lambda k: -self.support[k])
        V.LEARNED.update(self.ops)
        return [(k, 0, 1) for k in K]

    def programs(self, support=2):
        """Whole computations found in at least ``support`` tasks, without the names of the inputs."""
        self.library(1)
        out = {}
        for f, (*_, tags) in zip(self.fits, self.rows):
            if f:
                t = Y.strip((f[0], tags[f[1]], tags[f[2]]))[0]
                out[t] = out.get(t, 0) + 1
        return [t for t, c in sorted(out.items(), key=lambda q: -q[1]) if c >= support]

    def advance(self, support=2):
        """End of a stage. What was found at least ``support`` times becomes building material of the next one and is no longer changed."""
        new = self.programs(support)
        self.log.append({"tasks": len(self.rows), "explained": sum(f is not None for f in self.fits), "programs": [str(t) for t in new], "cost": dict(self.cost)})
        self.fixed.update({k: f for k, f in self.ops.items() if self.support.get(k, 0) >= support})
        self.old += [t for t in new if t not in self.old]
        self.ops, self.rows, self.fits = {}, [], []
        return new


def learn(m, w, every=16, rounds=3):
    """One stage of experience: the tasks of World ``w`` one after the other, consolidation after every ``every`` of them."""
    for i in range(w.B):
        m.meet(w.Z[i, :D, :w.n].copy(), w.y[i, :w.n].copy())
        if (i + 1) % every == 0 and i + 1 < w.B:
            m.sleep(2)
    m.sleep(rounds)
    return m


def same(s, t, level=0.9):
    """Are two computations the same up to order of arguments, sign, size and what a linear part absorbs? On fresh random inputs; -> correlation"""
    a = U.size(s)[0]
    if a != U.size(t)[0]:
        return 0.0
    u = S.rng("forms", "same", a).normal(0, 1, (a, 1500))
    Z = np.vstack([u, np.ones(1500)]).T
    P = np.eye(1500) - Z @ np.linalg.pinv(Z)
    f = lambda t, o: (lambda q: q / (np.linalg.norm(q) + 1e-12))(P @ U.apply(t, [u[j] for j in o], 1500))
    x = f(s, range(a))
    return max(abs(float(x @ f(t, o))) for o in np.array([p for p in np.ndindex(*[a] * a) if len(set(p)) == a]))


def found(programs, mechs, level=0.9):
    return [round(max([same(t, m) for t in programs] or [0.0]), 3) for m in mechs]


def answer(w, tools, turns=2, least=0.1):
    """The learner of a new task: greedy search by exact leave-one-out error over the eight operations and ``tools`` at all places. -> log loss relative to the start"""
    w.library, w.reach = list(tools), False
    start = w.loss()
    U.grow(w, U.loo(least), turns)
    return np.log(w.loss() / start)


def without_memory(w):
    """The same idea without any memory: linear part plus the best free surface over two inputs."""
    P, out, n = pairs(tuple(range(D)), False), [], w.n
    for i in range(w.B):
        X, y = w.Z[i, :D], w.y[i]
        e = surfaces(X[:, :n], y[:n], X[P[:, 0], :n], X[P[:, 1], :n])
        j, k = np.unravel_index(int(e.argmin()), e.shape)
        a, b = phi(X[P[j, 0]]), phi(X[P[j, 1]])
        K = 100.0 + 3.0 * X[:, :n].T @ X + TAU[k] * (a[:n] @ a.T) * (b[:n] @ b.T)
        p = np.linalg.solve(K[:, :n] + np.eye(n), y[:n]) @ K
        out.append(((p - y)[n:] ** 2).mean() / w.loss()[i])
    return np.log(out)
