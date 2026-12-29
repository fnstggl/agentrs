"""Words born from a kind. A life in which no operation ever comes back: every problem has a new one, at new places, behind a new readout. What the words found so far have in common (their mean square in a space of smooth functions)
is the bed in which the next word is born (results/swm3/v3cpu/DESIGN_KINDRED.md).
A word is only known up to sign, scale and the order of its two inputs, so a kind is learned from words turned to fit each other, with either sign"""
import itertools

import numpy as np
import torch

from . import fast as FA
from . import manner as MA
from . import sharpen as SH

GRID = np.random.default_rng(9).normal(size=(600, 2)).astype(np.float32) * 1.2


class Bed:
    """Where words are born: u = features . L z. ``words``: functions of two numbers found before; without any a smooth random field"""

    def __init__(self, words=(), weight=4., rounds=6, D=192, orders=True):
        self.G = MA.Manner(D)
        self.L, self.n, self.swapped = torch.eye(D), len(words), []
        if not words:
            return
        F = self.G.see(GRID)
        H = torch.linalg.solve(F.T @ F + .02 * torch.eye(D), F.T)
        U = np.array([[f(GRID[:, 0], GRID[:, 1]), f(GRID[:, 1], GRID[:, 0])] for f in words])                    # [words, order, points]
        U = (U - U.mean(-1, keepdims=True)) / (U.std(-1, keepdims=True) + 1e-6)
        W = torch.tensor(np.clip(U, -4, 4), dtype=torch.float32) @ H.T                       # [words, order, D]
        if orders:                                                                           # which order of inputs makes the words most alike: every word in turn under the covariance of the others
            now = np.zeros(len(W), int)
            for _ in range(rounds):
                old = now.copy()
                for i in range(len(W)):
                    j = [m for m in range(len(W)) if m != i]
                    A = W[j, now[j]]
                    V = (weight * torch.eye(D) + A.T @ A) / (weight + len(j))
                    e = [float(w @ torch.linalg.solve(V, w)) for w in W[i]]
                    now[i] = int(e[1] < e[0] - 1e-6)
                if (now == old).all():
                    break
            A, self.swapped = W[range(len(W)), now], now.tolist()
        else:
            A = W.reshape(-1, D)
        self.L = torch.linalg.cholesky((weight * torch.eye(D) + A.T @ A) / (weight + len(A)) + 1e-5 * torch.eye(D))

    def born(self, z):
        """A word as a function of two arrays"""
        w = self.L @ z

        def f(a, b):
            a, b = np.broadcast_arrays(np.asarray(a, np.float32), np.asarray(b, np.float32))
            return (self.G.see(np.stack([a.ravel(), b.ravel()], -1)) @ w).double().numpy().reshape(a.shape)
        return f


def _cost(A, B, z, y, k, pull):
    """Left-out loss of the rows with quantities A z and B z, and what the word costs in its bed: its square length at spread one, shared out over the rows"""
    Z = torch.stack([A @ z, B @ z], -1)
    return SH.left_out(Z, y, k), pull * (z @ z) / Z.var(0).mean().clamp(min=1e-6) / 2


@torch.enable_grad()
def grown(A, B, y, k, z, steps, lr=.05, rows=192, pull=1., seed=0):
    g, n, z = torch.Generator().manual_seed(seed), len(y), z.clone().requires_grad_(True)
    o = torch.optim.Adam([z], lr=lr)
    for i in range(steps):
        for p in o.param_groups:
            p["lr"] = lr * min(1, (i + 1) / 10) * (.52 + .48 * np.cos(np.pi * i / steps))
        at = torch.randperm(n, generator=g)[:rows]
        l, c = _cost(A[at], B[at], z, y[at], k, pull)
        o.zero_grad()
        (l + c / n).backward()
        o.step()
    return z.detach()


def places(X, y, k, old=(), most=4):
    """Likely places: by free surfaces, and where words known before fit best -> [(pair, pair)]"""
    out = [tuple(map(tuple, w)) for w in FA.free(X, y, k, 512)[0][:most]]
    if old:
        for q in FA.candidates(dict(enumerate(old)), X, y, k, 256)[0][:most]:
            p = tuple(tuple(sorted(p)) for _, p in q)
            if {frozenset(p[0]), frozenset(p[1])} not in [{frozenset(a), frozenset(b)} for a, b in out]:
                out.append(p)
    return out


def birth(X, y, k, bed, old=(), told=None, draws=12, first=60, then=200, go=3, pull=1., seed=0, judge=384):
    """One word used at two places, born in ``bed`` from the labels of these rows -> (word, places), score, places tried. Every place in all orders of the inputs, ``draws`` seeds of the bed each; the best seeds grow, the best of them
    grow on. The score is the left-out loss of all rows (up to ``judge``) plus the word's cost"""
    x, t = torch.as_tensor(np.asarray(X), dtype=torch.float32), torch.as_tensor(np.asarray(y)).long()
    n, g = len(t), torch.Generator().manual_seed(seed)
    where = [tuple(map(tuple, told))] if told else places(X, y, k, old)
    S = torch.randn(draws, len(bed.L), generator=g)
    see = {}

    def at(p):
        if p not in see:
            see[p] = bed.G.see(x[:, list(p)]) @ bed.L
        return see[p]

    def score(p, q, z, rows):
        with torch.no_grad():
            l, c = _cost(at(p)[:rows], at(q)[:rows], z, t[:rows], k, pull)
        return float(l + c / n)
    T = []
    for p, q in where:
        for a, b in itertools.product((p, p[::-1]), (q, q[::-1])):
            s = [score(a, b, z, min(n, 160)) for z in S]
            i = int(np.argmin(s))
            z = grown(at(a), at(b), t, k, S[i], first, pull=pull, seed=seed)
            T.append((score(a, b, z, judge), z, (a, b)))
    T.sort(key=lambda q: q[0])
    T = [(score(a, b, z, judge), z, (a, b)) for _, z, (a, b) in T[:go] for z in (grown(at(a), at(b), t, k, z, then, pull=pull, seed=seed + 1),)] + T[:go]
    s, z, p = min(T, key=lambda q: q[0])
    return bed.born(z), p, s, where
