"""The ordinary rival for learning a KIND of operation from past paid labels (R000080, CPU worker's manner.py; written anew for the card): an operation is features(x) . w, w = m + L z, z normal.
Without experience a smooth random field; with experience mean and full covariance of w are those that make past problems' labels likely (Monte Carlo EM). Textbook empirical Bayes; no network."""
from __future__ import annotations

import copy
import math
import time

import torch

from . import inventor as I

BINS = I.BINS


class Span:
    def __init__(self, D=192, seed=0, lengths=(.5, 1., 2.)):
        g = torch.Generator("cuda").manual_seed(seed)
        size = torch.tensor(lengths, device="cuda")[torch.randint(len(lengths), (D,), device="cuda", generator=g)]
        self.W, self.b = torch.randn(2, D, device="cuda", generator=g) / size, torch.rand(D, device="cuda", generator=g) * 2 * math.pi
        self.m, self.L, self.D = torch.zeros(D, device="cuda"), torch.eye(D, device="cuda"), D

    def see(self, x):
        return torch.cos(x @ self.W + self.b) * math.sqrt(2 / self.D)

    def values(self, z, x):
        """z [B, K, D], x [B, n, 2] -> [B, K, n]"""
        F = self.see(x)
        return ((z @ (F @ self.L).transpose(1, 2)) + (F @ self.m)[:, None]).clamp(-4, 4)


def heard(curves, k, y):
    """[B, n, BINS]: probability of the label that came at every value of u, the decoder everybody uses"""
    ok = (torch.arange(I.C, device=y.device)[None] < k[:, None])[:, None, :, None]
    p = (1 - I.DOUBT) * torch.softmax(curves.float().masked_fill(~ok, -torch.inf), 2) + I.DOUBT * ok / k[:, None, None, None]
    return p.gather(2, y[:, :, None, None].expand(-1, -1, 1, BINS))[:, :, 0]


def fits(u, cu):
    z = (u.clamp(-4, 4) + 4) * (BINS - 1) / 8
    i = z.long().clamp(max=BINS - 2)
    c = cu[:, None].expand(-1, u.shape[1], -1, -1)
    a, b = c.gather(3, i[..., None])[..., 0], c.gather(3, i[..., None] + 1)[..., 0]
    return a + (z - i) * (b - a)


def slices(z, A, off, cu, steps, g, trust=1.):
    say = lambda u: trust * fits(u + off[:, None], cu).clamp(min=1e-9).log().sum(2)
    u = z @ A.transpose(1, 2)
    now, rand = say(u), lambda: torch.rand(z.shape[:2], device=z.device, generator=g)
    for _ in range(steps):
        e = torch.randn(z.shape, device=z.device, generator=g)
        ue, level, t = e @ A.transpose(1, 2), now + rand().log(), rand() * 2 * math.pi
        lo, hi, best, bu, bl, todo = t - 2 * math.pi, t, torch.zeros_like(now), u, now, torch.ones_like(now, dtype=torch.bool)
        for _ in range(10):
            v = u * torch.cos(t)[..., None] + ue * torch.sin(t)[..., None]
            l = say(v)
            ok = todo & (l > level)
            best, bl, bu, todo = torch.where(ok, t, best), torch.where(ok, l, bl), torch.where(ok[..., None], v, bu), todo & ~ok
            lo, hi = torch.where(t < 0, t, lo), torch.where(t < 0, hi, t)
            t = torch.where(todo, lo + rand() * (hi - lo), t)
        z, u, now = z * torch.cos(best)[..., None] + e * torch.sin(best)[..., None], bu, bl
    return z, now


@torch.no_grad()
def read(M, D, n, K=64, steps=200, keep=4, seed=0, trust=1., part=128):
    """After the first n labels of every problem -> log probability of the labels of the questions [B, Q]"""
    out = []
    for i in torch.arange(len(D.k), device="cuda").split(part):
        g = torch.Generator("cuda").manual_seed(seed + int(i[0]))
        z, p = torch.randn(len(i), K, M.D, device="cuda", generator=g), 0.
        cq = heard(D.asked[i], D.k[i], D.asked_y[i])
        if n:
            F, cu = M.see(D.x[i, :n]), heard(D.curves[i, :n], D.k[i], D.y[i, :n])
            A, off = F @ M.L, F @ M.m
            z, _ = slices(z, A, off, cu, steps // 2, g, trust)
        for _ in range(keep):
            z = slices(z, A, off, cu, steps // (2 * keep), g, trust)[0] if n else torch.randn(z.shape, device="cuda", generator=g)
            p = p + fits(M.values(z, D.z[i]), cq).mean(1) / keep
        out.append(p.clamp(min=1e-6).log())
    return torch.cat(out)


@torch.no_grad()
def practise(M, past, cut, rounds=200, K=6, steps=8, weight=4., seed=0, check=10, over=1.8):
    """EM over past problems [cut(past, rows)]; a tenth of them, only forecast (second half of their labels from the first), says when to stop"""
    from types import SimpleNamespace
    g, H, t0, M = torch.Generator("cuda").manual_seed(seed), len(past.k), time.time(), copy.copy(M)
    held = torch.arange(H, device="cuda") % 10 == 0
    P, O, n = cut(past, (~held).nonzero()[:, 0]), cut(past, held.nonzero()[:, 0]), past.y.shape[1]
    half = SimpleNamespace(x=O.x[:, :n // 2], curves=O.curves[:, :n // 2], y=O.y[:, :n // 2], z=O.x[:, n // 2:], asked=O.curves[:, n // 2:], asked_y=O.y[:, n // 2:], k=O.k)
    look = lambda: -float(read(M, half, n // 2, K=32, steps=100, seed=1).mean())
    F, cu, N = M.see(P.x), heard(P.curves, P.k, P.y), len(P.k)
    z, book = torch.randn(N, K, M.D, device="cuda", generator=g), [(0, look())]
    best = (book[0][1], 0, copy.copy(M))
    for t in range(1, rounds + 1):
        z, _ = slices(z, F @ M.L, F @ M.m, cu, steps, g)
        w = (M.m + z @ M.L.T).reshape(-1, M.D)
        m = w.sum(0) / (len(w) + K * weight / 4)
        s = w - m
        V = (weight * torch.eye(M.D, device="cuda") + s.T @ s / K) / (weight + N)
        if over > 1 and t <= .7 * rounds:                                                    # a step beyond the EM step, along the line of covariances (the CPU worker's setting)
            Li = torch.linalg.solve_triangular(M.L, torch.eye(M.D, device="cuda"), upper=False)
            e, Q = torch.linalg.eigh(Li @ V @ Li.T)
            J = M.L @ (Q * e.clamp(.1, 10.) ** (over / 2))
            V, m = J @ J.T, M.m + over * (m - M.m)
            s = w - m
        M.m, M.L = m, torch.linalg.cholesky(V + 1e-5 * torch.eye(M.D, device="cuda"))
        z = torch.linalg.solve_triangular(M.L, s.T, upper=False).T.reshape(z.shape)
        if t % check == 0:
            book.append((t, look()))
            if book[-1][1] < best[0]:
                best = (book[-1][1], t, copy.copy(M))
    return best[2], dict(kept=best[1], held_out=round(best[0], 4), book=[(t, round(l, 4)) for t, l in book], seconds=round(time.time() - t0))
