"""Which changes of the inputs change nothing? The learner looks for the moves of the plane under which everything it has learned to expect stays as it is, and makes its own parts from them.

``prior.py`` learns in every domain a covariance of 121 coefficients (7381 numbers), ``families.py`` mixes the covariances of old domains in a new one. A mixture cannot expect what no old domain had;
that is why a person's list of kernels was ahead (V43). Here the old expectations are taken apart:

1. ``moves``: a move is a vector field v(x) = affine function of the two quantities (6 unknown numbers: shifts, turns, zooms, shears and all their sums). A covariance K does not notice it if
   (v(x).grad + v(x').grad') K(x, x') = 0. The violation, summed over all old expectations, is quadratic in the 6 numbers, so the best moves are the lowest eigenvectors of a 6 by 6 problem.
2. ``characters``: functions that such a move only turns in phase. They are the smallest things an expectation without those moves can be made of; for two shifts they come out as waves, for a turn
   and a zoom as spirals. Neither is written down anywhere.
3. ``Parts``: a new domain is a set of sizes of these parts (one number each) next to the old expectations; how likely every part is, and how hard to hold on to that, is learned from the old domains.

Written by Claude: that expectations are covariances, the search among affine moves, the estimation. Learned: which moves, therefore which parts, how plausible each is, their sizes in a new domain."""
from __future__ import annotations

import numpy as np

from . import forms as F
from . import prior as P

NAMES = ("1>a", "a>a", "b>a", "1>b", "a>b", "b>b")


def slopes(x, width=0.7):
    """The 121 basis functions at points x [2, n] and their derivatives by both quantities"""
    c = F.CEN
    g = lambda u: np.exp(-0.5 * ((np.clip(u, -4, 4)[:, None] - c) / width) ** 2)
    d = lambda u: -g(u) * (np.clip(u, -4, 4)[:, None] - c) / width ** 2
    m = lambda p, q: np.einsum("na,nb->nab", p, q).reshape(len(p), -1)
    return m(g(x[0]), g(x[1])), m(d(x[0]), g(x[1])), m(g(x[0]), d(x[1]))


def fields(x):
    """The six elementary moves at points x: [6, 2, n]"""
    one, zero = np.ones_like(x[0]), np.zeros_like(x[0])
    return np.stack([np.stack([m, zero]) for m in (one, x[0], x[1])] + [np.stack([zero, m]) for m in (one, x[0], x[1])])


def moves(Cs, points=160, seed=0):
    """-> how much each of six independent moves changes the old expectations (0: nothing, 1: as much as if the two sides had nothing to do with each other), ascending; the moves [6, 6 columns]"""
    x = np.random.default_rng(seed).normal(size=(2, points))
    f, fa, fb = slopes(x)
    L = np.stack([v[0][:, None] * fa + v[1][:, None] * fb for v in fields(x)])
    R, N = np.zeros((6, 6)), np.zeros((6, 6))
    for C in Cs:                                                                             # every domain counts the same
        A = np.einsum("mnk,kl,pl->mnp", L, C / np.trace(f @ C @ f.T), f, optimize=True)
        S = A + A.swapaxes(1, 2)
        R += np.einsum("mnp,qnp->mq", S, S)
        N += 2 * np.einsum("mnp,qnp->mq", A, A)
    l, W = np.linalg.eigh(N)
    I = (W / np.sqrt(np.maximum(l, l[-1] * 1e-9))) @ W.T
    e, U = np.linalg.eigh(I @ R @ I)
    return e, I @ U


def bracket(u, v):
    """Do two affine moves commute? Size of [u, v] relative to their sizes"""
    m = lambda w: (np.array([[w[1], w[2]], [w[4], w[5]]]), np.array([w[0], w[3]]))
    (A, a), (B, b) = m(u), m(v)
    M, t = B @ A - A @ B, B @ a - A @ b
    return float(np.sqrt((M ** 2).sum() + (t ** 2).sum()) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))


def pair(e, U, starts=8, firm=3.0):
    """The two moves that change least among those that do not disturb each other (only such a pair has common characters): the sum of what they change plus ``firm`` times the square of their bracket,
    minimised from the two lowest and from random starts. -> [6, 2]. Whether parts made from them are of any use is not decided here but by foresight (``Life``)."""
    from scipy.optimize import minimize
    r = np.random.default_rng(0)

    def cost(q):
        Q = np.linalg.qr(q.reshape(6, 2))[0]
        return float((e @ Q ** 2).sum() + firm * bracket(U @ Q[:, 0], U @ Q[:, 1]) ** 2)
    first = [np.eye(6)[:, :2] + 1e-3] + [np.diag(1 / (0.1 + e)) @ r.normal(size=(6, 2)) for _ in range(starts)]
    best = min((minimize(cost, q.ravel(), method="BFGS") for q in first), key=lambda m: m.fun)
    return U @ np.linalg.qr(best.x.reshape(6, 2))[0]


def characters(U, top=4.6, step=0.45, points=1500, size=1.3, ridge=1e-2, worst=0.1, rounds=3):
    """Functions that both moves only turn in phase: v1.grad f = i w1 f, v2.grad f = i w2 f. From a grid of (w1, w2) (each in turns per typical length of the move) every start is refined to the
    nearest pair the plane allows (a turn allows whole numbers only); equal ones are kept once, badly carried ones (relative error above ``worst``) dropped.
    -> parts [J, 121, 2] of variance 1, their frequencies [J, 2]"""
    x = np.random.default_rng(1).normal(size=(2, points)) * size
    f, fa, fb = slopes(x)
    V, L = fields(x), []
    for u in U.T:
        v = np.einsum("m,mdn->dn", u, V)
        v = v / np.sqrt((v ** 2).sum(0).mean())
        L.append(v[0][:, None] * fa + v[1][:, None] * fb)
    G0 = f.T @ f / points
    G = G0 + ridge * np.trace(G0) / P.M * np.eye(P.M)
    l, W = np.linalg.eigh(G)
    I = (W / np.sqrt(l)) @ W.T
    S = [m.T @ m / points for m in L]
    S0 = S[0] + S[1] + ridge * np.trace(S[0] + S[1]) / P.M * np.eye(P.M)
    X = [(m.T @ f - f.T @ m) / points for m in L]
    parts, at = [], []
    k = int(top / step)
    for i in range(k + 1):
        for j in range(-k, k + 1):
            w = np.array([i * step, j * step])
            if (i == 0 and j < 0) or np.hypot(*w) > top:
                continue
            for _ in range(rounds):
                e, Y = np.linalg.eigh(I @ (S0 - 1j * (w[0] * X[0] + w[1] * X[1]) + (w ** 2).sum() * G0) @ I)
                y = I @ Y[:, 0]
                g = f @ y
                new = np.array([np.imag(np.vdot(g, m @ y)) for m in L]) / (np.abs(g) ** 2).sum()
                if np.hypot(*(new - w)) < 0.02:
                    break
                w = new
            wrong = sum((np.abs(m @ y - 1j * q * g) ** 2).sum() for m, q in zip(L, w)) / ((np.abs(g) ** 2).sum() * (0.3 + (w ** 2).sum()))
            if wrong > worst or any(min(np.hypot(*(w - q)), np.hypot(*(w + q))) < step / 2 for q in at):
                continue
            z = np.stack([y.real, y.imag], 1)
            parts.append(z / np.sqrt((np.abs(g) ** 2).mean()))
            at.append(w)
    return (np.stack(parts), np.stack(at)) if parts else (np.zeros((0, P.M, 2)), np.zeros((0, 2)))


class List:
    """Things a new domain can be made of: parts Z [J, 121, 2] (C = Z Z') and whole expectations [H, 121, 121]. ``p``: how large each is expected to be, parts first."""

    def __init__(self, Z, whole, p):
        self.J, self.Z, self.whole, self.p = len(Z), np.asarray(Z).transpose(1, 0, 2).reshape(P.M, -1), whole, np.asarray(p, float)

    def cov(self, w=None):
        q = self.p if w is None else self.p * w
        C = (self.Z * np.repeat(q[:self.J], 2)) @ self.Z.T
        return C + np.tensordot(q[self.J:], self.whole, 1) + 1e-6 * np.eye(P.M) if len(self.whole) else C + 1e-6 * np.eye(P.M)

    def rows(self, E):
        """What parts and whole expectations say about the rows of these tasks"""
        f = np.stack([a for a, _, _ in E])
        K = [np.einsum("tnk,kl,tpl->tnp", f, C * q, f, optimize=True) for C, q in zip(self.whole, self.p[self.J:])]
        return f @ (self.Z * np.sqrt(np.repeat(self.p[:self.J], 2))), np.stack(K, 1) if K else None, np.stack([b for _, b, _ in E]), np.stack([c for *_, c in E])

    def sizes(self, R, pull, rounds=100):
        """The sizes under which these tasks are most likely, every one pulled to its expected size (``pull`` each). Majorised rounds: the tasks with the pull never become less likely. (A price for
        every part that is present at all did not help: development, V44.)"""
        (G, K, B, y), J = R, self.J
        w = np.ones(len(self.p))
        for _ in range(rounds):
            V = B + (G * np.repeat(w[:J], 2)) @ G.swapaxes(1, 2)
            I = np.linalg.inv(V if K is None else V + np.tensordot(K, w[J:], ((1,), (0,))))
            a = (I @ y[..., None])[..., 0]
            s2 = float((y * a).sum()) / y.size
            up, down = ((a[:, None] @ G) ** 2).sum((0, 1)).reshape(J, 2).sum(1), ((I @ G) * G).sum((0, 1)).reshape(J, 2).sum(1)
            if K is not None:
                H = K.reshape(*K.shape[:2], -1)
                up = np.concatenate([up, (H @ (a[:, :, None] * a[:, None]).reshape(len(a), -1, 1)).sum((0, 2))])
                down = np.concatenate([down, (H @ I.reshape(len(I), -1, 1)).sum((0, 2))])
            down = down + pull
            new = (pull + np.sqrt(pull ** 2 + 4 * down * up / s2 * w ** 2)) / (2 * np.maximum(down, 1e-12))
            if np.abs(new - w).max() < 1e-3:
                return new
            w = new
        return w

    def meet(self, T, pull, readings=2):
        """A new domain: its tasks are read with what is expected so far, the sizes found, and read again. No tasks: what is expected. -> covariance"""
        C = self.cov()
        for _ in range(readings if len(T) else 0):
            C = self.cov(self.sizes(self.rows(P.experience(T, P.Guess(C))), pull))
        return C


def foreseen(C, E, n=24):
    """How well do tasks turn out as this expectation says? The examination of ``prior.Guess.answer`` on the learner's own tasks: n rows known, the others predicted, log of the error relative to the
    linear part alone. The two inputs are taken as they were read."""
    f, B, y = np.stack([a for a, _, _ in E]), np.stack([b for _, b, _ in E]), np.stack([c for *_, c in E])
    K, one = f @ C @ f.swapaxes(1, 2), np.eye(y.shape[1])
    guess = lambda V: ((V - one)[:, n:, :n] @ np.linalg.solve(V[:, :n, :n], y[:, :n, None]))[..., 0]
    V = [B + s * K for s in P.STRENGTH]
    like = np.array([[P.unlikely(v[None, :n, :n], q[:n])[0] for v, q in zip(W, y)] for W in V])
    best = np.stack([guess(W) for W in V])[like.argmin(0), np.arange(len(y))]
    return np.log(((best - y[:, n:]) ** 2).mean(1) / ((guess(B) - y[:, n:]) ** 2).mean(1))


PULLS, SHARES, COUNTS = (0.01, 0.03, 0.1, 0.3, 1.0), (0.0, 0.3, 0.7, 1.0), (1, 4, 12)


class Life:
    """What a learner takes along from its old domains: their expectations, the moves that change none of them, the parts these imply, how plausible each part is, and how to use all that.
    ``tasks``: {name: its old tasks}. ``share``: how much of what is expected of a new domain comes from whole old expectations, the rest from parts; it and the pull are learned by meeting old domains
    as if they were new, without the others of their kind. ``U``: moves given from outside (a control)."""

    def __init__(self, Cs, names, tasks, U=None, each=4, most=8, shares=SHARES):
        self.Cs, self.kind = np.asarray(Cs), np.array([n.split()[0] for n in names])
        self.change, W = moves(self.Cs)
        self.moves = pair(self.change, W) if U is None else U
        self.Z, self.at = characters(self.moves) if self.moves is not None else (np.zeros((0, P.M, 2)), None)
        if len(self.Z):
            E = P.experience([t for n in names for t in tasks[n][:each]], P.Guess(self.Cs.mean(0)))
            L = List(self.Z, np.zeros((0, P.M, P.M)), np.full(len(self.Z), 3.0 / len(self.Z)))
            p = L.p * L.sizes(L.rows(E), 0.0)
            self.p = np.maximum(p, 3e-3 * p.max())
        self.table = {}
        for d in np.unique(np.linspace(0, len(names) - 1, most).astype(int)):
            T = tasks[names[d]][:max(COUNTS) + 16]
            for s in shares if len(self.Z) else (1.0,):
                L = self.list(s, self.kind != self.kind[d])
                E = P.experience(T, P.Guess(L.cov()))
                for r in PULLS:
                    for c in COUNTS:
                        C = L.cov(L.sizes(L.rows(E[:c]), r))
                        self.table.setdefault(s, {}).setdefault(c, {}).setdefault(r, []).append(float(foreseen(C, E[-16:]).mean()))
        best = {s: {c: min(PULLS, key=lambda r: np.mean(v[c][r])) for c in COUNTS} for s, v in self.table.items()}
        self.share = min(self.table, key=lambda s: np.mean([np.mean(self.table[s][c][best[s][c]]) for c in COUNTS]))
        self.pulls = best[self.share]
        self.known = self.list(self.share)

    def list(self, share, keep=None):
        whole = self.Cs if keep is None else self.Cs[keep]
        whole, Z = whole if share > 0 else whole[:0], self.Z if share < 1 else self.Z[:0]
        p = ([(1 - share) * self.p] if share < 1 else []) + ([np.full(len(whole), share / len(whole))] if share > 0 else [])
        return List(Z, whole, np.concatenate(p))

    def pull(self, n):
        """How hard to hold on after n tasks: as learned after few and after more of them, between these in proportion (on logarithmic scales), beyond the last as after the last"""
        return float(np.exp(np.interp(np.log(max(n, 1)), np.log(COUNTS), np.log([self.pulls[c] for c in COUNTS]))))

    def meet(self, T, on=16.0):
        """Expectation for a new domain after the tasks T: the list first, then learning on without it (``on``: how many functions the list is worth)"""
        C = self.known.meet(T, self.pull(len(T)))
        return P.learn(P.experience(T, P.Guess(C)), guess=C, start=1.0, pull=on)[0].cov if on and len(T) else C
