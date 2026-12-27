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
    """A random smooth function of two quantities, with a shift and a scale of its own (mean 0 and variance 1 on normal quantities): the same function in every task."""
    whole = True

    def __init__(self, r, width=6):
        self.a, self.w, self.b, self.k = r.normal(0, 1, width), r.normal(0, 1.3, (width, 2)), r.uniform(-2, 2, width), r.integers(0, 2, width)
        self.m, self.s = 0.0, 1.0
        v = self(*_probe())
        self.m, self.s = float(v.mean()), float(v.std() + 1e-9)

    def __call__(self, u, v):
        h = np.asarray(u)[..., None] * self.w[:, 0] + np.asarray(v)[..., None] * self.w[:, 1] + self.b
        return ((np.where(self.k == 1, np.sin(h), np.tanh(h)) @ self.a - self.m) / self.s).astype(np.asarray(u).dtype)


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


def ladder(seed, levels=3, k=4, flat=False):
    """Level 1: k unknown functions of two inputs. Level g: k NEW unknown functions, each of a computation of level g - 1 and one more input. -> [[trees]] with 2, 3, .. arguments
    ``flat``: the functions inside a level occur nowhere else, so nothing found earlier can help."""
    if flat:
        return [ladder(seed, 1, k)[0]] + [ladder((seed, "flat", g), g, k)[-1] for g in range(2, levels + 1)]
    out = [unknown(f"u{seed}_1_", seed, k)]
    for g in range(2, levels + 1):
        r, new = S.rng("forms", "ladder", seed, g), unknown(f"u{seed}_{g}_", (seed, g), k, avoid=[(t[0], 0, 1) for l in out for t in l])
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


def scrambled(y, a, r, K=19):
    """The answers, and ``K`` versions in which the rest that the linear part leaves is dealt out to other rows: whatever is found there is chance. ``a`` = inverse kernel times y, which is
    exactly that rest. -> [K + 1, n]"""
    return np.stack([y, *[y - a + a[r.permutation(len(y))] for _ in range(K)]])


def chance(e, zero, least=0.05):
    """Is a search believed? ``e`` [K + 1] smallest error in the true and the scrambled answers, ``zero`` errors without anything. The gain must beat the best scrambled gain by ``least``
    (the rule of doubt.py; a fixed threshold accepts chance hits when many candidates are tried on few rows, V16)."""
    g = np.log(zero / e)
    return g[0] - g[1:].max() > least


def many(G, A, C):
    """``ones`` for several answers at once. A [q, n] = answers times G. -> [m, q]"""
    u = C @ G
    den = 1 / RHO + (u * C).sum(1)
    s, i2 = (C @ A.T) / den[:, None], 1 / np.maximum(np.diag(G)[None] - u ** 2 / den[:, None], 1e-3) ** 2
    return (i2 @ (A ** 2).T - 2 * s * ((u * i2) @ A.T) + s ** 2 * (u ** 2 * i2).sum(1)[:, None]) / C.shape[1]


def surfaces(X, y, A, B, chunk=48, taus=TAU, R=None):
    """Leave-one-out error with a free surface over the quantities A[k], B[k]. y [n] or several answers [q, n]. -> [m, len(TAU)] or [m, len(TAU), q]
    ``R`` [121, r]: what the learner expects of an unknown function (prior.py); None: the given guess, all coefficients alike and independent."""
    def product(a, b):                                                                       # a surface over two quantities: product of the two kernels
        if R is None:
            return (a @ a.swapaxes(1, 2)) * (b @ b.swapaxes(1, 2))
        f = np.einsum("mna,mnb->mnab", a, b).reshape(*a.shape[:2], -1) @ R
        return f @ f.swapaxes(1, 2)
    if np.ndim(y) == 2:
        n, out = y.shape[1], np.zeros((len(A), len(TAU), len(y)))
        K0 = np.eye(n) + 100.0 + 3.0 * X.T @ X
        for s in range(0, len(A), chunk):
            a, b = phi(A[s:s + chunk]), phi(B[s:s + chunk])
            Q = product(a, b)
            for k, tau in enumerate(TAU):
                G = np.linalg.inv(K0 + tau * Q)
                out[s:s + chunk, k] = (((G @ y.T) / np.maximum(np.diagonal(G, axis1=1, axis2=2), 1e-3)[..., None]) ** 2).mean(1)
        return out
    n, out = len(y), np.zeros((len(A), len(taus)))
    K0 = np.eye(n) + 100.0 + 3.0 * X.T @ X
    for s in range(0, len(A), chunk):
        a, b = phi(A[s:s + chunk]), phi(B[s:s + chunk])
        Q = product(a, b)
        for k, tau in enumerate(taus):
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


@functools.lru_cache(None)
def _basis():
    """Products of the basis at the probe quantities [1500, 121]: they fix shift and scale of an operation."""
    u = _probe()
    return np.einsum("na,nb->nab", phi(u[0]), phi(u[1])).reshape(u.shape[1], -1)


class Grid:
    """A learned operation: coefficients of the basis, looked up on a fine grid. Shift and scale belong to it: mean 0, variance 1 on normal quantities."""
    whole = True

    def __init__(self, W):
        v = _basis() @ np.asarray(W, float).ravel()
        self.W = np.asarray(W, float) / (v.std() + 1e-9)
        f, self.m = phi(FINE), float(v.mean() / (v.std() + 1e-9))
        self.T = (f @ self.W @ f.T - self.m).astype(np.float32)

    def __call__(self, u, v):
        x, y = [np.clip((np.clip(np.asarray(q), -4, 4) + 4) * 10, 0, 79.999) for q in (u, v)]
        i, j = x.astype(np.int32), y.astype(np.int32)
        x, y = (x - i).astype(np.float32), (y - j).astype(np.float32)
        T = self.T
        return ((T[i, j] * (1 - x) + T[i + 1, j] * x) * (1 - y) + (T[i, j + 1] * (1 - x) + T[i + 1, j + 1] * x) * y).astype(np.asarray(u).dtype)


class Forms:
    """Memory of own operations. ``rows``: the learner's experience (inputs and answers of tasks it met). ``fits[t]``: (operation, first quantity, second quantity) or None."""

    def __init__(self, name="f", least=0.2, better=0.1, pool=True, guess=None):
        self.name, self.least, self.better, self.pool = name, least, better, pool
        self.expects(guess)
        self.ops, self.made, self.rows, self.fits, self.cost, self.old = {}, 0, [], [], {"known": 0, "surfaces": 0}, []
        self.support, self.fixed, self.log, self.past = {}, {}, [], []
        if name != "f" and any(k.startswith(name) and k[len(name):].isdigit() for k in V.LEARNED):
            raise ValueError(f"operations named {name}.. exist already: a second learner would overwrite them")

    def expects(self, cov):
        """``cov`` [121, 121]: covariance of the coefficients of an unknown function in units of the noise (prior.py), None: the given guess"""
        self.guess, self.R, self.P = cov, None, np.eye(len(CEN) ** 2)
        if cov is not None:                                                                  # / 3: the middle strength of TAU then is the guess as it was learned
            self.R, self.P = np.linalg.cholesky(cov / 3 + 1e-9 * np.eye(len(cov))), np.linalg.inv(cov / 3 + 1e-9 * np.eye(len(cov)))

    def values(self, X):
        """Quantities: the inputs, and the stored computations of earlier levels at all places. -> (values, trees)"""
        Q, tag = [x for x in X], list(range(D))
        for t in self.old:
            for g in U.places(U.size(t)[0], D):
                Q.append(np.clip(U.value(t, [X[v] for v in g], X.shape[1]), -6, 6)), tag.append(U.put(t, [int(v) for v in g]))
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
        if len(P) > 64:                                                                      # all pairs with the middle size, then all sizes for the best 32
            e = surfaces(X, y, Q[P[:, 0]], Q[P[:, 1]], taus=TAU[1:2], R=self.R)
            self.cost["surfaces"] += e.size
            P = P[np.argsort(e[:, 0], kind="stable")[:32]]
        e = surfaces(X, y, Q[P[:, 0]], Q[P[:, 1]], R=self.R)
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
        s, tau, c, d = self.free(X, y, Q, tags) if not fit or np.log(zero / e) < 1.5 else (np.inf, 1, 0, 0)      # well explained already: no search for a new operation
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
            W = np.linalg.solve(self.P / tau + sum(v * v * a for v, a in zip(w, Q)), sum(v * b for v, b in zip(w, q)))
            w = [float((W @ b) / (W @ a @ W + 1e-3 * np.abs(W @ b) + 1e-9)) for a, b in zip(Q, q)]
        return Grid(W.reshape(n0, n0))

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

    def tested(self, folds=5):
        """What is an operation worth for a task it was NOT shaped from? Its tasks are dealt into parts; for every part it is shaped from the others. With 121 free coefficients two tasks that
        have nothing in common can be "explained" together by an operation shaped from both. -> {operation: [(index of the task, drop of the error there)]}"""
        out = {}
        for k in self.ops:
            own = [(i, X, y, Q[f[1]], Q[f[2]]) for i, (f, (X, y, Q, _)) in enumerate(zip(self.fits, self.rows)) if f and f[0] == k]
            data = [(X, y, a, b, float(np.sign(U.std(self.ops[k](a, b), len(y)) @ ground(X, y)[1]))) for _, X, y, a, b in own]
            n, out[k] = min(folds, len(own)), []
            for h in range(n if len(own) > 1 else 0):
                f = self.shape([d for j, d in enumerate(data) if j % n != h])
                for (i, X, y, a, b) in own[h::n]:
                    g = ground(X, y)
                    out[k].append((i, float(np.log(((g[1] / np.diag(g[0])) ** 2).mean() / ones(*g, U.std(f(a, b), len(y))[None], y)[0]))))
        return out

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

    def advance(self, support=2, clear=1.0):
        """End of a stage. An operation that explains at least ``support`` tasks it was not shaped from, and most of those that use it, becomes building material and is no longer changed."""
        worth = {k: [g for _, g in v] for k, v in self.tested().items()}
        bad = {k for k, v in worth.items() if sum(g >= clear for g in v) < support or np.median(v) < clear}
        self.ops, self.fits = {k: f for k, f in self.ops.items() if k not in bad}, [None if f and f[0] in bad else f for f in self.fits]
        self.support = {k: c for k, c in self.support.items() if k not in bad}
        new = self.programs(support)
        self.log.append({"tasks": len(self.rows), "explained": sum(f is not None for f in self.fits), "programs": [str(t) for t in new], "cost": dict(self.cost)})
        self.fixed.update({k: f for k, f in self.ops.items() if self.support.get(k, 0) >= support})
        self.old += [t for t in new if t not in self.old]
        self.past += [(X, y, (f[0], tags[f[1]], tags[f[2]])) for f, (X, y, _, tags) in zip(self.fits, self.rows) if f and f[0] in self.fixed]
        self.ops, self.rows, self.fits = {}, [], []
        return new


def revise(m, steps=300, lr=0.01, tasks=None, only=None):
    """Old operations in the light of later evidence: all of them together, from all explained tasks of all stages, by gradient through the whole computation of every task (linear part,
    weight and noise of a task integrated or maximised in closed form). ``only``: these operations, from the tasks they explain themselves. -> objective before and after"""
    import torch
    past = m.past if tasks is None else tasks
    names = sorted(k for k, f in m.fixed.items() if isinstance(f, Grid) and (only is None or k in only))      # somebody else's operations stay as they are
    past = past if only is None else [q for q in past if q[2][0] in names]
    if not names or not past:
        return 0.0, 0.0
    W = {k: torch.tensor(m.fixed[k].W, dtype=torch.float32, requires_grad=True) for k in names}
    cen, X, y = torch.tensor(CEN, dtype=torch.float32), [torch.tensor(x, dtype=torch.float32) for x, _, _ in past], torch.tensor(np.stack([y for _, y, _ in past]), dtype=torch.float32)
    G, prec = torch.tensor(np.stack([ground(x, z)[0] for x, z, _ in past]), dtype=torch.float32), torch.tensor(m.P, dtype=torch.float32)
    a0, n = (G @ y[..., None])[..., 0], y.shape[1]
    yy = (a0 * y).sum(1)
    f = lambda u: torch.exp(-0.5 * ((u.clamp(-4, 4)[..., None] - cen) / 0.7) ** 2)
    probe, own = torch.tensor(_basis(), dtype=torch.float32), lambda t: isinstance(t, int) or (t[0] in W and own(t[1]) and own(t[2]))

    def value(t, x, i, top=False):
        if isinstance(t, int):
            return x[t]
        if not own(t) and t[0] not in W:
            return given[i, t]
        c = ((f(value(t[1], x, i)) @ W[t[0]]) * f(value(t[2], x, i))).sum(-1)
        if top:
            return ((c - c.mean()) / (c.std() + 1e-6)).clamp(-6, 6)
        return ((c - now[t[0]][0]) / now[t[0]][1]).clamp(-6, 6)                              # inside a computation: shift and scale of the operation itself

    given, now = {}, {}
    for i, (x, _, t) in enumerate(past):                                                     # parts made of somebody else's operations are plain numbers here
        todo = [t]
        while todo:
            q = todo.pop()
            if not isinstance(q, int):
                if q[0] in W:
                    todo += q[1:]
                else:
                    given[i, q] = torch.tensor(np.clip(U.value(q, [v for v in x], n), -6, 6), dtype=torch.float32)

    def objective():
        for k in names:
            v = probe @ W[k].reshape(-1)
            now[k] = v.mean(), v.std() + 1e-6
        c = torch.stack([value(t, x, i, True) for i, ((_, _, t), x) in enumerate(zip(past, X))])
        q = (torch.bmm(G, c[..., None])[..., 0] * c).sum(1)
        e = yy - (c * a0).sum(1) ** 2 / (1 / RHO + q)
        return (n / 2 * torch.log(e.clamp(min=1e-3)) + 0.5 * torch.log(1 + RHO * q)).sum() + 0.5 * sum((w ** 2).sum() if m.guess is None else w.reshape(-1) @ prec @ w.reshape(-1) for w in W.values())
    o, out = torch.optim.Adam(W.values(), lr=lr), []
    for s in range(steps):
        for g in o.param_groups:
            g["lr"] = lr * min(1, (steps - s) / (0.5 * steps))
        l = objective()
        out.append(float(l))
        o.zero_grad(), l.backward(), o.step()
    for k in names:
        m.fixed[k] = Grid(W[k].detach().double().numpy())
    V.LEARNED.update(m.fixed)
    return out[0], out[-1]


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
    return by_surface(w, lambda X, n: (X, tuple(range(D))))


def by_surface(w, quantities):
    """Linear part plus the best free surface over two of the ``quantities``, if it is better than chance."""
    out, n, r = [], w.n, S.rng("forms", "surface", "scramble", w.B, w.n)
    for i in range(w.B):
        X, y = w.Z[i, :D], w.y[i]
        Q, tags = quantities(X, n)
        P, (G, z) = pairs(tags, False), ground(X[:, :n], y[:n])
        Y_ = scrambled(y[:n], z, r)
        e = surfaces(X[:, :n], Y_, Q[P[:, 0], :n], Q[P[:, 1], :n])
        if not chance(e.min((0, 1)), ((Y_ @ G / np.diag(G)) ** 2).mean(1)):
            out.append(1.0)
            continue
        j, k = np.unravel_index(int(e[..., 0].argmin()), e.shape[:2])
        a, b = phi(Q[P[j, 0]]), phi(Q[P[j, 1]])
        K = 100.0 + 3.0 * X[:, :n].T @ X + TAU[k] * (a[:n] @ a.T) * (b[:n] @ b.T)
        p = np.linalg.solve(K[:, :n] + np.eye(n), y[:n]) @ K
        out.append(((p - y)[n:] ** 2).mean() / w.loss()[i])
    return np.log(out)


def live(tasks, name, days=6, clear=1.0, done=1.5, support=2, build=True, retune=True, watch=None, material=(), guess=None):
    """One pool of tasks [(X, y)], nobody sorts them and nobody says which can be solved now. Every day the learner goes through all tasks it cannot explain well yet, with everything it has;
    operations that explain at least ``support`` tasks clearly (drop of the leave-one-out error, log units) when shaped without them become building material; then old operations are revised
    (``retune`` = "fresh": only those of this day, never again later). It stops when a day brings nothing new. ``build`` = False: found operations are kept, but nothing is built on them. ``material``: computations of somebody else, there from the start.
    -> Forms; m.gain = how well every task is explained"""
    m = Forms(name=name, guess=guess)
    m.old = list(material)
    m.gain, m.trees = np.zeros(len(tasks)), [None] * len(tasks)
    for day in range(days):
        m.rows, m.fits, m.ops = [], [], {}
        todo = [t for t in range(len(tasks)) if m.gain[t] < done]
        for c, t in enumerate(todo):
            m.meet(*tasks[t])
            if c % 32 == 31:
                m.sleep(1)
        m.sleep(3)
        drop, apart = {}, {(k, i): g for k, v in m.tested().items() for i, g in v}
        for i, (t, f, (X, y, Q, tags)) in enumerate(zip(todo, m.fits, m.rows)):
            if f and f[0] in m.ops:                                                          # a new operation: judged by tasks it was not shaped from
                drop.setdefault(f[0], []).append((apart.get((f[0], i), -np.inf), t, (f[0], tags[f[1]], tags[f[2]])))
            elif f:
                g = ground(X, y)
                e = ones(*g, U.std({**m.fixed, **m.ops}[f[0]](Q[f[1]], Q[f[2]]), len(y))[None], y)[0]
                drop.setdefault(f[0], []).append((float(np.log(((g[1] / np.diag(g[0])) ** 2).mean() / e)), t, (f[0], tags[f[1]], tags[f[2]])))
        V.LEARNED.update(m.ops)
        new = []
        for k, L_ in drop.items():
            if k in m.fixed or (sum(g >= clear for g, *_ in L_) >= support and np.median([g for g, *_ in L_]) >= clear):
                if k not in m.fixed:
                    m.fixed[k] = m.ops[k]
                    new.append(k)
                for g, t, tree in L_:
                    if g > max(m.gain[t], clear):
                        m.gain[t], m.trees[t] = g, tree
        m.past = [(*tasks[t], q) for t, q in enumerate(m.trees) if q is not None]
        used = set().union(set(), *[_ops(q) for *_, q in m.past])
        m.fixed = {k: V.LEARNED[k] for k in used}                             # what no explanation needs any more is forgotten
        count = {}
        for *_, q in m.past:
            q = Y.strip(q)[0]
            count[q] = count.get(q, 0) + 1
        m.known_programs = [q for q, c in sorted(count.items(), key=lambda z: -z[1]) if c >= support]
        if build:
            m.old = [*material, *[q for q in m.known_programs if U.size(q)[0] < 4]]                         # a computation of four inputs is not used as a part: too many places
        if retune and m.past:
            revise(m, only=[k for k in new if k in m.fixed] if retune == "fresh" else None)
            for t, q in enumerate(m.trees):
                if q is not None:
                    X, y = tasks[t]
                    g = ground(X, y)
                    m.gain[t] = float(np.log(((g[1] / np.diag(g[0])) ** 2).mean() / ones(*g, U.apply(q, [x for x in X], len(y))[None], y)[0]))
        m.log.append({"day": day, "open": len(todo), "new": len(new), "programs": [str(q) for q in m.known_programs], "explained": int((m.gain > clear).sum()), "cost": dict(m.cost)})
        if watch:
            watch(m)
        if not new:
            break
    return m


def _ops(t):
    return set() if isinstance(t, int) else {t[0]}.union(*[_ops(q) for q in t[1:]])


# ---------------------------------------------------------------- rivals
class Flat:
    """The same way of learning WITHOUT composition: operations of two, three or four inputs, learned whole. Surfaces are smooth functions of any two to four inputs; tasks with the same one
    pool their rows. What level 2 and 3 hide are functions of three and four inputs, so nothing keeps this learner from finding them except the number of rows it takes."""

    WIDTHS = (0.35, 0.5, 0.7, 1.0, 1.4, 2.0)

    def __init__(self, least=0.2, better=0.1, width=800):
        self.least, self.better, self.ops, self.rows, self.support = least, better, [], [], []
        r = S.rng("forms", "flat")
        self.F = {a: (r.normal(0, 1, (a, width)).astype(np.float32), r.uniform(0, 2 * np.pi, width).astype(np.float32)) for a in (2, 3, 4)}
        self.sub = {a: np.array([p for p in np.ndindex(*[D] * a) if list(p) == sorted(set(p))]) for a in (2, 3, 4)}

    def feature(self, x, a, l):
        """x [a, ..., rows] -> random features of a smooth kernel of width l"""
        w, b = self.F[a]
        return np.cos(np.moveaxis(x, 0, -1).astype(np.float32) @ (w / np.float32(l)) + b) * np.float32(np.sqrt(2 / len(b)))

    def free(self, X, y):
        best, K0, n = (np.inf,), np.eye(X.shape[1]) + 100.0 + 3.0 * X.T @ X, X.shape[1]
        for a, P in self.sub.items():
            d = ((X[P][:, :, :, None] - X[P][:, :, None, :]) ** 2).sum(1).astype(np.float32)
            K0 = K0.astype(np.float32)
            for l in self.WIDTHS:
                for tau in (1.0, 10.0, 100.0):
                    G = np.linalg.inv(K0 + tau * np.exp(-d / (2 * l * l)))
                    e = (((G @ y) / np.maximum(np.diagonal(G, axis1=1, axis2=2), 1e-3)) ** 2).mean(1)
                    j = int(e.argmin())
                    if e[j] < best[0]:
                        best = (float(e[j]), a, l, tau, tuple(int(v) for v in P[j]))
        return best

    def at(self, op, X, n):
        """Values of an operation at all places. -> [places, rows]"""
        a, l, w = op
        P = U.places(a, D)
        w = w.astype(np.float32)
        return U.std(np.concatenate([self.feature(X[P[s:s + 30]].swapaxes(0, 1), a, l) @ w for s in range(0, len(P), 30)]).astype(float), n), P

    def known(self, X, y, G):
        best, alike = (np.inf, None, None), {}
        for k, (a, l, _) in enumerate(self.ops):                                             # operations of one arity and width share the costly part
            alike.setdefault((a, l), []).append(k)
        for (a, l), K in alike.items():
            P, W = U.places(a, D), np.stack([self.ops[k][2] for k in K], 1).astype(np.float32)
            V_ = np.concatenate([self.feature(X[P[s:s + 30]].swapaxes(0, 1), a, l) @ W for s in range(0, len(P), 30)]).astype(float)
            for i, k in enumerate(K):
                e = ones(*G, U.std(V_[..., i], len(y)), y)
                j = int(e.argmin())
                if e[j] < best[0]:
                    best = (float(e[j]), k, tuple(int(v) for v in P[j]))
        return best

    def width(self, a, l, data):
        """The width again, now from all tasks of the operation: learned from every second task, judged by the leave-one-out error in the others."""
        if len(data) < 4:
            return l
        best = (np.inf, l)
        for w in self.WIDTHS:
            e = []
            for h in (0, 1):
                _, _, W = self.shape(a, w, data[h::2])
                for X, y, p, _ in data[1 - h::2]:
                    e.append(np.log(ones(*ground(X, y), U.std(self.feature(X[list(p)], a, w) @ W, len(y))[None], y)[0]))
            best = min(best, (float(np.mean(e)), w))
        return best[1]

    def shape(self, a, l, data, tau=30.0, rounds=3):
        N = [np.linalg.inv(np.eye(len(y)) + 100.0 + 3.0 * X.T @ X) for X, y, _, _ in data]
        F, w = [self.feature(X[list(p)], a, l).astype(float) for X, _, p, _ in data], [s for *_, s in data]
        Q, q = [f.T @ g @ f for f, g in zip(F, N)], [f.T @ (g @ y) for f, g, (_, y, *_) in zip(F, N, data)]
        for _ in range(1 if len(data) == 1 else rounds):
            W = np.linalg.solve(np.eye(len(q[0])) / tau + sum(v * v * b for v, b in zip(w, Q)), sum(v * b for v, b in zip(w, q)))
            w = [float((W @ b) / (W @ c @ W + 1e-3 * abs(W @ b) + 1e-9)) for c, b in zip(Q, q)]
        return a, l, W

    def meet(self, X, y, remember=True):
        G = ground(X, y)
        zero = float(((G[1] / np.diag(G[0])) ** 2).mean())
        e, _, _ = self.known(X, y, G)
        if np.log(zero / e) < 1.5:
            s, a, l, tau, p = self.free(X, y)
            if np.log(zero / s) > self.least and np.log(min(e, zero) / s) > self.better:
                self.ops.append(self.shape(a, l, [(X, y, p, 1.0)], tau))
        if remember:
            self.rows.append((X, y))

    def doubles(self, level=0.9):
        """Two operations of as many inputs that differ only by order of the inputs, sign, size and a linear part are one; the one with less support goes."""
        r, seen, keep = S.rng("forms", "flat probe"), {2: [], 3: [], 4: []}, []
        u = {a: r.normal(0, 1, (a, 500)) for a in (2, 3, 4)}
        P = {a: (lambda Z: np.eye(500) - Z @ np.linalg.pinv(Z))(np.vstack([x, np.ones(500)]).T) for a, x in u.items()}
        for i in sorted(range(len(self.ops)), key=lambda i: -self.support[i]):
            a, l, W = self.ops[i]
            v = np.stack([P[a] @ (self.feature(u[a][list(p)], a, l) @ W) for p in np.ndindex(*[a] * a) if len(set(p)) == a])
            v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
            if not any(np.abs(v @ q).max() > level for q in seen[a]):
                seen[a].append(v[0]), keep.append(i)
        self.ops, self.support = [self.ops[i] for i in keep], [self.support[i] for i in keep]

    def tested(self, folds=5):
        """As ``Forms.tested``. -> [[(index of the task, drop)]] per operation"""
        own, out = [[] for _ in self.ops], []
        for i, (X, y) in enumerate(self.rows):
            G = ground(X, y)
            e, k, p = self.known(X, y, G)
            if k is not None and np.log(float(((G[1] / np.diag(G[0])) ** 2).mean()) / e) > self.least:
                a, l, W = self.ops[k]
                own[k].append((i, X, y, p, float(np.sign(U.std(self.feature(X[list(p)], a, l) @ W, len(y)) @ G[1]))))
        for (a, l, _), T in zip(self.ops, own):
            n, v = min(folds, len(T)), []
            for h in range(n if len(T) > 1 else 0):
                W = self.shape(a, l, [d[1:] for j, d in enumerate(T) if j % n != h])[2]
                for i, X, y, p, _ in T[h::n]:
                    g = ground(X, y)
                    v.append((i, float(np.log(((g[1] / np.diag(g[0])) ** 2).mean() / ones(*g, U.std(self.feature(X[list(p)], a, l) @ W, len(y))[None], y)[0]))))
            out.append(v)
        return out

    def live(self, tasks, days=3, clear=1.0, done=1.5, support=2, watch=None):
        """The pool as ``live`` sees it: several days over the tasks that are not explained well, all remembered tasks pooled, the same proof for a new operation."""
        gain, had = np.zeros(len(tasks)), 0
        for day in range(days):
            todo = [t for t in range(len(tasks)) if gain[t] < done]
            for c, t in enumerate(todo):
                self.meet(*tasks[t], remember=not day)
                if c % 32 == 31:
                    self.sleep(1)
            self.sleep(3, widths=True)
            v = self.tested()
            good = [sum(g >= clear for _, g in q) >= support and np.median([g for _, g in q]) >= clear for q in v]
            self.ops, self.support = [o for o, g in zip(self.ops, good) if g], [len(q) for q, g in zip(v, good) if g]
            gain[:] = 0
            for q, g in zip(v, good):
                for i, x in q if g else ():
                    gain[i] = x                                                              # the tasks were remembered in their order
            if watch:
                watch(self, day, len(todo), gain)
            if len(self.ops) <= had:
                break
            had = len(self.ops)
        return gain

    def sleep(self, rounds=3, widths=False):
        """``widths``: in the first round every operation chooses its width again from all of its tasks."""
        for t in range(rounds):
            use = {}
            for X, y in self.rows:
                if not self.ops:
                    return
                G = ground(X, y)
                e, k, p = self.known(X, y, G)
                if np.log(float(((G[1] / np.diag(G[0])) ** 2).mean()) / e) > self.least:
                    a, l, W = self.ops[k]
                    use.setdefault(k, []).append((X, y, p, float(np.sign(U.std(self.feature(X[list(p)], a, l) @ W, len(y)) @ G[1]))))
            self.ops, self.support = [self.shape(self.ops[k][0], self.width(*self.ops[k][:2], v) if widths and not t else self.ops[k][1], v) for k, v in use.items()], [len(v) for v in use.values()]
        self.doubles()

    def answer(self, w, turns=2):
        out, ops, r = [], [o for o, s in zip(self.ops, self.support) if s >= 2], S.rng("forms", "flat", "scramble", w.B, w.n)
        for i in range(w.B):
            n, X, y = w.n, w.Z[i, :D], w.y[i]
            Z, C = X, [self.at(o, X, n)[0] for o in ops]
            C = np.concatenate(C) if C else np.zeros((0, X.shape[1]))
            for _ in range(turns if len(C) else 0):
                K = np.eye(n) + 100.0 + 3.0 * Z[:, :n].T @ Z[:, :n]
                G = np.linalg.inv(K)
                A = scrambled(y[:n], G @ y[:n], r) @ G
                e = many(G, A, C[:, :n])
                j = int(e[:, 0].argmin())
                if not chance(e.min(0), ((A / np.diag(G)) ** 2).mean(1)):
                    break
                Z = np.vstack([Z, C[j] * np.sqrt(RHO / 3.0)])
            K = 100.0 + 3.0 * Z[:, :n].T @ Z
            p = np.linalg.solve(K[:, :n] + np.eye(n), y[:n]) @ K
            out.append(((p - y)[n:] ** 2).mean() / w.loss()[i])
        return np.log(out)


def network(worlds, steps=1500, d=96, layers=3, seed=0, batch=32, lr=1e-3, rows=(16, 24, 48), log=0):
    """The conventional way to learn from many tasks: a network that reads the labelled rows of a task and answers for new ones, trained on the same tasks. Inputs are dealt out anew and signs
    changed at every step, so it can use every task in all arrangements. It improves on the ridge reader. One eighth of the tasks chooses the moment to stop. -> function(World) -> log loss ratio"""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    X, y = [torch.tensor(np.concatenate([a for a in z]), dtype=torch.float32) for z in ([w.Z[:, :D, :w.n] for w in worlds], [w.y[:, :w.n] for w in worlds])]
    r, T = torch.Generator().manual_seed(seed), len(X)
    o = torch.randperm(T, generator=r)
    keep, own = o[:T // 8], o[T // 8:]

    class Reader(nn.Module):
        def __init__(self):
            super().__init__()
            self.i, self.a = nn.Linear(D + 3, d), nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.0, "gelu", batch_first=True, norm_first=True), layers, enable_nested_tensor=False)
            self.o = nn.Linear(d, 1)
            nn.init.zeros_(self.o.weight), nn.init.zeros_(self.o.bias)

        def forward(self, x, y, n):
            """x [B, D, rows], y [B, rows]: the first n rows are read -> prediction for all rows"""
            K = 100.0 + 3.0 * x.mT @ x
            p = (K[:, :, :n] @ torch.linalg.solve(K[:, :n, :n] + torch.eye(n), y[:, :n, None]))[..., 0]
            s = torch.arange(x.shape[2]) < n
            z = torch.cat([x.mT, torch.stack([torch.where(s, y, 0 * y), torch.where(s, y - p, 0 * y), s.float().expand(len(x), -1)], -1)], -1)
            m = torch.zeros(len(s), len(s), dtype=torch.bool)
            m[:, n:] = True                                                                  # nobody looks at rows without an answer, except such a row at itself
            m.fill_diagonal_(False)
            return p + self.o(self.a(self.i(z), mask=m))[..., 0]
    net = Reader()
    opt, best = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2), (np.inf, None, 0)

    def deal(ix, g):
        q = torch.stack([torch.randperm(D, generator=g) for _ in ix])
        x = torch.gather(X[ix], 1, q[:, :, None].expand(-1, -1, X.shape[2]))
        k = torch.randperm(X.shape[2], generator=g)
        return x[:, :, k], (y[ix] * (2 * torch.randint(0, 2, (len(ix), 1), generator=g) - 1))[:, k]
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (s + 1) / 100, 2 * (steps - s) / steps)
        n = rows[int(torch.randint(len(rows), (1,), generator=r))]
        a, b = deal(own[torch.randint(len(own), (batch,), generator=r)], r)
        l = ((net(a, b, n) - b)[:, n:] ** 2).mean()
        opt.zero_grad(), l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if s % 100 == 99 or s == steps - 1:
            with torch.no_grad():
                g = torch.Generator().manual_seed(1)
                v = float(np.mean([float(torch.log(((net(a, b, n) - b)[:, n:] ** 2).mean(1)).mean()) for n in rows for a, b in [deal(keep.repeat(3), g)]]))
            if log and s % log == log - 1:
                print("network", s + 1, round(float(l), 3), "kept out", round(v, 3), flush=True)
            if v < best[0]:
                best = (v, {k: q.clone() for k, q in net.state_dict().items()}, s + 1)
    net.load_state_dict(best[1])
    net.taken = best[2]

    def f(w):
        with torch.no_grad():
            p = net(torch.tensor(w.Z[:, :D], dtype=torch.float32), torch.tensor(np.where(np.arange(w.y.shape[1]) < w.n, w.y, 0), dtype=torch.float32), w.n).numpy()
        return np.log(((p - w.y)[:, w.n:] ** 2).mean(1) / w.loss())
    f.taken = best[2]
    return f
