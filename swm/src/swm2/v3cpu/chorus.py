"""Words that no problem shows alone, found together. Every stored problem has an operation of its own (never met again) at places not surely known. All of them learn one shared space of few directions, u_j = features . L z_j: L [192, r] is
common to all, the short code z_j is a problem's own. While the shared space takes shape every problem looks through it again for its code, its places and the order of its inputs (*voices*), so what a few problems have understood helps the others.
A new problem then has a handful of numbers to find instead of 192 (results/swm3/v3cpu/DESIGN_KINDRED.md)"""
import itertools

import numpy as np
import torch

from . import manner as MA
from . import sharpen as SH
from .kindred import GRID


def left(Z, y, k):
    """Left-out loss of many problems at once: Z [b, n, 2], y [b, n], classes k [b] -> [b] (as ``sharpen.left_out``)"""
    b, n = y.shape
    K = int(k.max())
    dead = torch.arange(K)[None] >= k[:, None]
    O = torch.nn.functional.one_hot(y, K).float() - (~dead / k[:, None])[:, None]
    Z = (Z - Z.mean(1, keepdim=True)) / (Z.std(1, keepdim=True) + 1e-4)
    d, L = ((Z[:, :, None] - Z[:, None]) ** 2).sum(-1), []
    for w in SH.WIDTHS:
        V = torch.linalg.inv(torch.exp(-d / (2 * w * w)) + SH.NOISE * torch.eye(n))
        f = O - (V @ O) / torch.diagonal(V, dim1=1, dim2=2)[..., None]
        L += [torch.log_softmax((f * t).masked_fill(dead[:, None], -1e4), -1).gather(2, y[..., None])[..., 0].sum(1) for t in SH.SHARP]
    return (np.log(len(L)) - torch.logsumexp(torch.stack(L), 0)) / n


class Chorus:
    """``P``: [(inputs, labels, classes, [(pair, pair), ...] likely places)]. ``L``: a shared space to go on from"""

    def __init__(self, P, r=8, seed=0, pull=1., rows=128, voices=3, L=None):
        self.G, self.g, self.pull, self.rows, self.r = MA.Manner(), torch.Generator().manual_seed(seed), pull, rows, r
        self.N = min(len(y) for _, y, _, _ in P)
        self.X = [torch.as_tensor(np.asarray(x[:self.N]), dtype=torch.float32) for x, _, _, _ in P]
        self.y = torch.stack([torch.as_tensor(np.asarray(y[:self.N])).long() for _, y, _, _ in P])
        self.k = torch.tensor([k for _, _, k, _ in P])
        self.where = [[(a, b) for p, q in w for a, b in itertools.product((tuple(p), tuple(p)[::-1]), (tuple(q), tuple(q)[::-1]))] for *_, w in P]
        self.seen, self.voices = {}, voices
        self.L = torch.randn(self.G.D, r, generator=self.g) / r ** .5 if L is None else L.clone()
        self.at, self.z = None, None

    def see(self, j, p):
        if (j, p) not in self.seen:
            self.seen[j, p] = self.G.see(self.X[j][:, list(p)])
        return self.seen[j, p]

    @torch.no_grad()
    def look(self, seeds=48, rows=None):
        """Every problem searches the shared space as it is now: random codes and the codes it had, at all likely places in all orders -> its best ``voices``, no more than two of one place and order"""
        g, at, z = self.g, [], []
        ix = torch.randperm(self.N, generator=g)[:rows or self.rows]
        for j, W in enumerate(self.where):
            old = [] if self.z is None else [self.z[j]]
            S, C = torch.cat([torch.randn(seeds, self.r, generator=g), *old]), []
            for a, (p, q) in enumerate(W):
                Z = torch.stack([S @ (self.see(j, v)[ix] @ self.L).T for v in (p, q)], -1)
                n = len(S)
                s = left(Z, self.y[j, ix].expand(n, -1), self.k[j].expand(n)) + self.pull * (S ** 2).sum(1) / Z.var(1).mean(1).clamp(min=1e-6) / 2 / self.N
                C += [(float(s[i]), a, S[i]) for i in s.argsort()[:2]]
            C.sort(key=lambda c: c[0])
            at.append([c[1] for c in C[:self.voices]]), z.append(torch.stack([c[2] for c in C[:self.voices]]))
        self.at, self.z = at, torch.stack(z)

    def total(self, L, z, ix):
        J, V = z.shape[:2]
        A, B = (torch.stack([torch.stack([self.see(j, self.where[j][a][s])[ix] for a in self.at[j]]) for j in range(J)]) for s in (0, 1))
        W = z @ L.T                                                                          # [problems, voices, D]
        Z = torch.stack([torch.einsum("jvnd,jvd->jvn", A, W), torch.einsum("jvnd,jvd->jvn", B, W)], -1)
        c = self.pull * (z ** 2).sum(-1) / Z.var(2).mean(-1).clamp(min=1e-6) / 2 / self.N
        each = lambda t: t.repeat_interleave(V, 0)
        return left(Z.reshape(J * V, len(ix), 2), each(self.y[:, ix]), each(self.k)).reshape(J, V) + c

    @torch.enable_grad()
    def sing(self, steps=100, lr=.03, first=10., last=128.):
        """Joint steps of the shared space and all codes. The voices of a problem share its weight, more and more by how well they do"""
        L, z = self.L.clone().requires_grad_(True), self.z.clone().requires_grad_(True)
        o = torch.optim.Adam([L, z], lr=lr)
        for i in range(steps):
            for p in o.param_groups:
                p["lr"] = lr * min(1, (i + 1) / 10) * (.52 + .48 * np.cos(np.pi * i / steps))
            s, t = self.total(L, z, torch.randperm(self.N, generator=self.g)[:self.rows]), first * (last / first) ** (i / steps)
            m = -(torch.logsumexp(-t * s, 1) - np.log(s.shape[1])) / t
            o.zero_grad()
            (m.sum() + (L ** 2).sum() / 2 / self.N).backward()
            o.step()
        self.L, self.z = L.detach(), z.detach()

    @torch.no_grad()
    def best(self):
        """-> score of every problem on all its rows, places, word"""
        s = sum(self.total(self.L, self.z, torch.arange(self.N)[i::4]) for i in range(4)) / 4
        i = s.argmin(1)
        return s.min(1).values, [self.where[j][self.at[j][i[j]]] for j in range(len(i))], [self.word(self.z[j, i[j]]) for j in range(len(i))]

    def word(self, z):
        w = self.L @ z
        v = self.G.see(GRID) @ w
        m, s = v.mean(), v.std() + 1e-6

        def f(a, b):
            a, b = np.broadcast_arrays(np.asarray(a, np.float32), np.asarray(b, np.float32))
            return ((self.G.see(np.stack([a.ravel(), b.ravel()], -1)) @ w - m) / s).double().numpy().reshape(a.shape)
        return f


def together(P, r=8, turns=4, steps=100, seed=0, **kw):
    C = Chorus(P, r, seed, **kw)
    for i in range(turns):
        C.look()
        C.sing(steps, first=10. * 3 ** min(i, 2))
    return C
