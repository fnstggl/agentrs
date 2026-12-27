"""Learning how to learn an unknown function.

Everywhere else on this track experience adds stored PARTS. Where a new task shares no part with the old ones, a learner with much experience is exactly as good as one with none (V29): its
guess about functions it does not know is written by Claude (``forms.phi``: bumps of one width, all coefficients alike and independent) and never changes.

Here that guess itself is learned. Every unknown function is 121 coefficients of the same basis; the learner estimates from its own earlier tasks which coefficients go together and how large
they are (their covariance), although no function ever comes back. A new task is then learned with this covariance instead of the given one. Nothing else differs: same search over pairs of
inputs, same leave-one-out choice of the strength.

Written by Claude: the model (unknown function = Gaussian coefficients next to a linear part), the estimation (expectation-maximisation with a pull towards the given guess). Learned: the
covariance, 7381 numbers, and the noise."""
from __future__ import annotations

import numpy as np

from . import forms as F

D, M = F.D, len(F.CEN) ** 2
STRENGTH = (0.1, 0.3, 1.0, 3.0, 10.0)


def ordered():
    return np.array([(a, b) for a in range(D) for b in range(D) if a != b])


def features(a, b, centres=F.CEN, width=0.7):
    """[..., n] quantities -> [..., n, 121]"""
    p = lambda u: np.exp(-0.5 * ((np.clip(u, -4, 4)[..., None] - centres) / width) ** 2)
    x = np.einsum("...na,...nb->...nab", p(a), p(b))
    return x.reshape(*x.shape[:-2], -1)


class Guess:
    """What the learner expects of a function it does not know. ``R`` [121, r]: coefficients are R times independent numbers."""

    def __init__(self, cov=None, width=0.7, strengths=STRENGTH):
        self.cov, self.width, self.strengths = np.eye(M) * 3.0 if cov is None else cov, width, strengths
        v, U = np.linalg.eigh(self.cov)
        keep = v > v[-1] * 1e-6
        self.R = U[:, keep] * np.sqrt(v[keep])

    def digest(self):
        import hashlib
        return hashlib.sha256(np.round(self.cov, 6).tobytes()).hexdigest()[:16]

    def kernel(self, a, b, n):
        """Covariance of the first n rows with all rows [..., n, rows]"""
        Z = features(a, b, width=self.width) @ self.R
        return Z[..., :n, :] @ Z.swapaxes(-1, -2)

    def look(self, X, y, n):
        """Which two inputs, how strong? By leave-one-out error on the n labelled rows. -> (error, pair, strength)"""
        P, best, K0 = ordered(), (np.inf, None, None), np.eye(n) + 100.0 + 3.0 * X[:, :n].T @ X[:, :n]
        Q = self.kernel(X[P[:, 0], :n], X[P[:, 1], :n], n)
        for s in self.strengths:
            G = np.linalg.inv(K0 + s * Q)
            e = (((G @ y[:n]) / np.maximum(np.diagonal(G, axis1=1, axis2=2), 1e-3)) ** 2).mean(1)
            j = int(e.argmin())
            if e[j] < best[0]:
                best = (float(e[j]), tuple(int(v) for v in P[j]), s)
        return best

    def answer(self, w):
        """Log loss on the independent rows of every task, relative to the linear part alone"""
        out, start, n = [], w.loss(), w.n
        for i in range(w.B):
            X, y = w.Z[i, :D], w.y[i]
            _, (a, b), s = self.look(X, y, n)
            K = 100.0 + 3.0 * X[:, :n].T @ X + s * self.kernel(X[a], X[b], n)
            p = np.linalg.solve(K[:, :n] + np.eye(n), y[:n]) @ K
            out.append(((p - y)[n:] ** 2).mean() / start[i])
        return np.log(out)


class Kernel(Guess):
    """A guess written by a person: covariance as a function of the difference of two points"""

    def __init__(self, name, f, strengths=(3.0, 10.0, 30.0, 100.0)):
        self.name, self.f, self.strengths = name, f, strengths

    def digest(self):
        return self.name

    def kernel(self, a, b, n):
        d = lambda q: q[..., :n, None] - q[..., None, :]
        return self.f(d(a), d(b))


def kernels():
    """31 usual guesses: smooth, rough, and wavy ones of many sizes. The wavy ones are exactly right for the domain "waves"."""
    from scipy.special import j0
    out = [Kernel(f"smooth {l}", lambda x, y, l=l: np.exp(-(x * x + y * y) / (2 * l * l))) for l in (0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0)]
    out += [Kernel(f"rough {l}", lambda x, y, l=l: np.exp(-np.hypot(x, y) / l)) for l in (0.5, 1.0, 2.0, 4.0)]
    out += [Kernel(f"less rough {l}", lambda x, y, l=l: (1 + 1.732 * np.hypot(x, y) / l) * np.exp(-1.732 * np.hypot(x, y) / l)) for l in (0.5, 1.0, 2.0, 4.0)]
    out += [Kernel(f"waves {o}", lambda x, y, o=o: j0(o * np.hypot(x, y))) for o in np.arange(1.5, 4.6, 0.25).round(2)]
    out += [Kernel(f"rational {l}", lambda x, y, l=l: 1 / (1 + (x * x + y * y) / (2 * l * l))) for l in (0.35, 0.7, 1.4)]
    return out


def choose(T):
    """The best of the usual guesses on the same experience, by leave-one-out error; read with half of the rows of every task, since new tasks may have fewer. -> guess, table"""
    table, K = {}, kernels()
    for g in K:
        table[g.name] = float(np.mean([np.log(g.look(X, y, n)[0]) for X, y in T for n in (len(y) // 2, len(y))]))
    best = min(table, key=table.get)
    return next(g for g in K if g.name == best), {"best": best, "table": {k: round(v, 4) for k, v in table.items()}}


def experience(tasks, guess=None, seen=None):
    """The learner's own tasks: which two inputs matter it decides itself, with the guess it has. -> [(features, inverse kernel of the linear part, y)]"""
    guess, out = guess or Guess(), []
    for X, y in tasks:
        _, (a, b), _ = guess.look(X, y, len(y))
        if seen is not None:
            seen.append([a, b])
        out.append((features(X[a], X[b]), np.linalg.inv(np.eye(len(y)) + 100.0 + 3.0 * X.T @ X), y))
    return out


def as_coefficients(g):
    """A person's kernel in the coefficients of the basis, so that learning can start from it"""
    u = F._probe()
    Z = features(u[0], u[1])
    H = np.linalg.solve(Z.T @ Z + 0.03 * np.eye(M), Z.T)
    return H @ g.kernel(u[0], u[1], u.shape[1]) @ H.T


def learn(E, pull=16.0, rounds=30, start=3.0, swap=True, guess=None):
    """Covariance of the coefficients and noise that make the experience most likely (expectation-maximisation); ``pull``: how many functions the given guess is worth. ``swap``: the names of
    the two inputs mean nothing, so every function counts in both orders. ``guess``: another covariance to start from and to be pulled to. -> Guess (in units of the noise), noise"""
    k = len(F.CEN)
    A = [(f.T @ N @ f, f.T @ (N @ y), float(y @ N @ y), len(y)) for f, N, y in E]            # everything the coefficients need to know of a task
    s2 = float(np.mean([c / n for *_, c, n in A])) / 2
    C0 = C = (np.eye(M) if guess is None else guess + 0.01 * np.eye(M)) * start * s2
    ix = np.arange(M).reshape(k, k).T.ravel()
    for _ in range(rounds):
        I, T, r = np.linalg.inv(C + 1e-8 * np.trace(C) / M * np.eye(M)), np.zeros((M, M)), []
        for a, b, c, n in A:
            V = np.linalg.inv(I + a / s2)                                                    # what remains unknown of this function
            m = V @ b / s2
            T += np.outer(m, m) + V
            r.append((c - 2 * m @ b + m @ a @ m + np.trace(a @ V)) / n)
        C = (pull * C0 * (np.mean(r) / s2) + T) / (pull + len(A))
        C0 = C0 * (np.mean(r) / s2)
        s2 = float(np.mean(r))
        if swap:
            C = (C + C[np.ix_(ix, ix)]) / 2
    return Guess(C / s2), s2


def true_covariance(functions):
    """Positive control: the same model with the covariance of many true functions."""
    u = F._probe()
    Z = np.concatenate([features(u[0], u[1]), np.ones((u.shape[1], 1))], 1)
    H = np.linalg.solve(Z.T @ Z + 0.03 * np.eye(M + 1), Z.T)[:M]
    W = np.stack([H @ f(u[0], u[1]) for f in functions])
    return Guess((W.T @ W / len(W)) / 0.04)
