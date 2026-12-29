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
        self.L, self.n, self.swapped, self.old = torch.eye(D), len(words), [], torch.zeros(0, D)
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
        self.old = torch.linalg.solve_triangular(self.L, A.T, upper=False).T                 # the words themselves as places in the bed

    def lay(self, f):
        """A word as a place in this bed"""
        F = self.G.see(GRID)
        v = np.asarray(f(GRID[:, 0], GRID[:, 1]))
        w = torch.linalg.solve(F.T @ F + .02 * torch.eye(F.shape[1]), F.T @ torch.tensor(np.clip((v - v.mean()) / (v.std() + 1e-6), -4, 4), dtype=torch.float32))
        return torch.linalg.solve_triangular(self.L, w[:, None], upper=False)[:, 0]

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


def looked(A, B, S, y, k, pull):
    """The same for many seeds at once, S [seeds, D] -> [seeds]"""
    Z = torch.stack([S @ A.T, S @ B.T], -1)                                                  # [seeds, rows, 2]
    c = pull * (S ** 2).sum(1) / Z.var(1).mean(1).clamp(min=1e-6) / 2
    Z, n = (Z - Z.mean(1, keepdim=True)) / (Z.std(1, keepdim=True) + 1e-4), len(y)
    d, Y, L = torch.cdist(Z, Z) ** 2, torch.nn.functional.one_hot(y, k).float() - 1 / k, []
    for w in SH.WIDTHS:
        V = torch.linalg.inv(torch.exp(-d / (2 * w * w)) + SH.NOISE * torch.eye(n))
        f = Y - (V @ Y) / torch.diagonal(V, dim1=1, dim2=2)[..., None]
        L += [torch.log_softmax(f * t, -1)[:, torch.arange(n), y].sum(1) for t in SH.SHARP]
    return (np.log(len(L)) - torch.logsumexp(torch.stack(L), 0)) / n + c / n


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


def birth(X, y, k, bed, old=(), told=None, starts=(), draws=48, first=40, then=160, wide=10, go=3, pull=1., seed=0, judge=384, pool=False):
    """One word used at two places, born in ``bed`` from the labels of these rows -> (word, places), score, places tried. Every place in all orders of the inputs is looked at with ``draws`` seeds of the bed and the words of the bed
    themselves; the best ``wide`` (at most four of one place and order) grow, the best ``go`` of them grow on. The score is the left-out loss of all rows (up to ``judge``) plus the word's cost"""
    x, t = torch.as_tensor(np.asarray(X), dtype=torch.float32), torch.as_tensor(np.asarray(y)).long()
    n, g = len(t), torch.Generator().manual_seed(seed)
    where = [tuple(map(tuple, told))] if told else places(X, y, k, old)
    S = torch.cat([bed.old, torch.randn(draws, len(bed.L), generator=g), *(bed.lay(f)[None] for f in starts)])
    see = {}

    def at(p):
        if p not in see:
            see[p] = bed.G.see(x[:, list(p)]) @ bed.L
        return see[p]

    def score(p, q, z, rows=judge):
        with torch.no_grad():
            l, c = _cost(at(p)[:rows], at(q)[:rows], z, t[:rows], k, pull)
        return float(l + c / n)
    m, C = min(n, 160), []
    for p, q in where:
        for a, b in itertools.product((p, p[::-1]), (q, q[::-1])):
            s = looked(at(a)[:m], at(b)[:m], S, t[:m], k, pull)
            C += [(float(s[i]), int(i), (a, b)) for i in s.argsort()[:4]]
    C.sort(key=lambda q: q[0])
    T = []
    for _, i, (a, b) in C[:wide]:
        z = grown(at(a), at(b), t, k, S[i], first, pull=pull, seed=seed, rows=128)
        T.append((score(a, b, z), z, (a, b)))
    T.sort(key=lambda q: q[0])
    T += [(score(a, b, z), z, (a, b)) for _, z, (a, b) in T[:go] for z in (grown(at(a), at(b), t, k, z, then, pull=pull, seed=seed + 1),)]
    s, z, p = min(T, key=lambda q: q[0])
    return (bed.born(z), p, s, where) + ((T,) if pool else ())


class Kin:
    """A learner in a world where no operation returns. For every problem a word is born, from the third one on in the bed of the words found so far. After 4, 8, 16, ... problems every stored problem grows its word again at the place found,
    in the bed of all the others, twice: better words make a better bed and the other way round. Raw problems are kept for that; the seconds are counted by the host"""

    def __init__(self, seed=0, again=True):
        self.kept, self.words, self.where, self.seed, self.again, self.log = [], [], [], seed, again, []

    def bed(self, leave=None):
        w = [f for i, f in enumerate(self.words) if i != leave]
        return Bed(w if len(w) >= 2 else ())

    def live(self, X, y, k):
        f, p, s, _ = birth(X, y, k, self.bed(), self.words, seed=self.seed * 100 + len(self.kept))
        self.kept.append((X, y, k)), self.words.append(f), self.where.append(p)
        self.log.append(dict(score=round(s, 4), places=[list(map(int, q)) for q in p]))
        n = len(self.kept)
        if self.again and n >= 4 and n & (n - 1) == 0:
            for r in range(2):
                for i, (X, y, k) in enumerate(self.kept):
                    f, p, s, _ = birth(X, y, k, self.bed(i), told=self.where[i], starts=[self.words[i]], draws=8, wide=4, go=2, first=20, then=100, seed=self.seed * 100 + n + r)
                    self.words[i], self.where[i], self.log[i]["again"] = f, p, self.log[i].get("again", []) + [round(s, 4)]
