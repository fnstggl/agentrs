"""Learning how to learn an unknown function.

Everywhere else on this track experience adds stored PARTS. Where a new task shares no part with the old ones, a learner with much experience is exactly as good as one with none (V29): its
guess about functions it does not know is written by Claude (``forms.phi``: bumps of one width, all coefficients alike and independent) and never changes.

Here that guess itself is learned. Every unknown function is 121 coefficients of the same basis; the learner estimates from its own earlier tasks which coefficients go together and how large
they are (their covariance), although no function ever comes back. A new task is then learned with this covariance instead of the given one. Nothing else differs: same search over pairs of
inputs, same choice of the strength by the likelihood of the labelled rows.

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


def unlikely(K, y):
    """-2 log likelihood of y under covariances K [.., n, n] times a noise variance that fits best"""
    L = np.linalg.cholesky(K)
    u = np.linalg.solve(L, np.broadcast_to(y, K.shape[:-1])[..., None])[..., 0]
    return len(y) * np.log((u ** 2).sum(-1) / len(y)) + 2 * np.log(np.diagonal(L, axis1=-2, axis2=-1)).sum(-1)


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
        """Which two inputs, how strong? By the likelihood of the n labelled rows, the size of the noise fitted. (By the error of every row predicted from the others, as in the first version,
        24 rows are read worse by every guess, V29.) -> (-2 log likelihood, pair, strength)"""
        P, best, K0 = ordered(), (np.inf, None, None), np.eye(n) + 100.0 + 3.0 * X[:, :n].T @ X[:, :n]
        Q = self.kernel(X[P[:, 0], :n], X[P[:, 1], :n], n)
        for s in self.strengths:
            e = unlikely(K0 + s * Q, y[:n])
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
    """The best of the usual guesses on the same experience, by likelihood; read with half of the rows of every task and with all, since new tasks may have fewer. -> guess, table"""
    table, K = {}, kernels()
    for g in K:
        table[g.name] = float(np.mean([g.look(X, y, n)[0] / n for X, y in T for n in (len(y) // 2, len(y))]))
    best = min(table, key=table.get)
    return next(g for g in K if g.name == best), {"best": best, "table": {k: round(v, 4) for k, v in table.items()}}


class Alone:
    """The strong rival without any experience: for every new task the kernel, the two inputs and the strength under which its own labelled rows are most likely, among all 31 usual kernels"""

    def __init__(self, strengths=(3.0, 10.0, 30.0, 100.0)):
        self.strengths, self.kernels, self.picks = strengths, kernels(), []

    def digest(self):
        return "alone"

    def answer(self, w):
        P, out, start, n = np.array([(a, b) for a in range(D) for b in range(a + 1, D)]), [], w.loss(), w.n
        for i in range(w.B):
            X, y, best = w.Z[i, :D], w.y[i], (np.inf,)
            L = 100.0 + 3.0 * X[:, :n].T @ X
            for g in self.kernels:
                Q = g.kernel(X[P[:, 0], :n], X[P[:, 1], :n], n)
                for s in self.strengths:
                    e = unlikely(L[:, :n] + np.eye(n) + s * Q, y[:n])
                    j = int(e.argmin())
                    if e[j] < best[0]:
                        best = (float(e[j]), g, P[j], s)
            _, g, (a, b), s = best
            self.picks.append(g.name)
            K = L + s * g.kernel(X[a], X[b], n)
            p = np.linalg.solve(K[:, :n] + np.eye(n), y[:n]) @ K
            out.append(((p - y)[n:] ** 2).mean() / start[i])
        return np.log(out)


def experience(tasks, guess=None, seen=None, told=None):
    """The learner's own tasks: which two inputs matter it decides itself, with the guess it has. -> [(features, covariance of linear part and noise, y)]"""
    guess, out = guess or Guess(), []
    for i, (X, y) in enumerate(tasks):
        a, b = told[i] if told else guess.look(X, y, len(y))[1]
        if seen is not None:
            seen.append([a, b])
        out.append((features(X[a], X[b]), np.eye(len(y)) + 100.0 + 3.0 * X.T @ X, y))
    return out


def as_coefficients(g):
    """A person's kernel in the coefficients of the basis, so that learning can start from it"""
    u = F._probe()
    Z = features(u[0], u[1])
    H = np.linalg.solve(Z.T @ Z + 0.03 * np.eye(M), Z.T)
    return H @ g.kernel(u[0], u[1], u.shape[1]) @ H.T


def learn(E, pull=16.0, cycles=400, start=3.0, guess=None, tolerance=1e-3, record=None):
    """Covariance of the coefficients and noise that make the experience most likely (expectation-maximisation); ``pull``: how many functions the given guess is worth. The names of the two
    inputs mean nothing, so every function counts in both orders. ``guess``: another covariance to start from and to be pulled to.

    Plain rounds creep (after 30 of them the first version had half of the gain, V29), so after every two rounds the step is prolonged as far as their directions agree (SQUAREM) and taken back if the
    experience becomes less likely. It ends when five cycles add less than five times ``tolerance`` per task to the log likelihood. ``record``: list that receives the likelihood of every cycle.
    -> Guess (in units of the noise), noise"""
    k = len(F.CEN)
    f, y = np.stack([a for a, _, _ in E]), np.stack([c for *_, c in E])
    B, ix, (T, n) = np.stack([b for _, b, _ in E]), np.arange(M).reshape(k, k).T.ravel(), y.shape
    first = (np.eye(M) if guess is None else guess + 0.01 * np.eye(M)) * start
    flat = f.reshape(T * n, M)

    def once(C):
        """One round, everything in units of the noise. -> new covariance, noise that fits the old one best (exactly), what the old one was worth (log likelihood and pull)"""
        fC = (flat @ C).reshape(T, n, M)
        K = fC @ f.swapaxes(1, 2) + B
        sign, det = np.linalg.slogdet(K)
        if (sign <= 0).any():
            return C, 1.0, -np.inf
        I = np.linalg.inv(K)
        a = (I @ y[..., None])[..., 0]
        s2 = float(np.einsum("tn,tn->", y, a)) / (T * n)
        m = np.einsum("tnm,tn->tm", fC, a)
        S = m.T @ m / s2 + T * C - (I @ fC).reshape(T * n, M).T @ fC.reshape(T * n, M)       # sum over functions: estimate squared + what remains unknown
        like = -0.5 * (T * n * np.log(s2) + det.sum() + pull * (np.linalg.slogdet(C)[1] + np.trace(np.linalg.solve(C, first))))
        D_ = (pull * first + S) / (pull + T)
        D_ = (D_ + D_[np.ix_(ix, ix)]) / 2
        return (D_ + D_.T) / 2, s2, float(like) / T
    C, past = first, []
    for c in range(cycles):
        C1, _, like = once(C)
        C2, _, mid = once(C1)
        r, v = C1 - C, C2 - 2 * C1 + C
        far = max(1.0, float(np.sqrt((r ** 2).sum() / ((v ** 2).sum() + 1e-300))))
        while True:                                                                          # as far as it stays a covariance and does not make the experience less likely
            if far <= 1.0 + 1e-6:
                C = C2
                break
            X = C + 2 * far * r + far ** 2 * v
            if np.linalg.eigvalsh(X)[0] > 0:
                X1, _, now = once(X)
                if now >= mid:
                    C = X1
                    break
            far = 1.0 if far < 1.5 else 1 + (far - 1) / 4
        past.append(like)
        if c > 9 and like - past[-6] < 5 * tolerance:
            break
    if record is not None:
        record += past
    return Guess(C), once(C)[1]


def true_covariance(functions):
    """Positive control: the same model with the covariance of many true functions."""
    u = F._probe()
    Z = np.concatenate([features(u[0], u[1]), np.ones((u.shape[1], 1))], 1)
    H = np.linalg.solve(Z.T @ Z + 0.03 * np.eye(M + 1), Z.T)[:M]
    W = np.stack([H @ f(u[0], u[1]) for f in functions])
    return Guess((W.T @ W / len(W)) / 0.04)
