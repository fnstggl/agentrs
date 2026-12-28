"""Weights that many problems of one origin share. The third learning procedure of a child: a graph with E sets of weights is a set of features; the weights are learned on past problems so that solving a problem on
these features (solve.py) forecasts each of its rows from its others; a new problem is then only solved. Architecture (graph), start (weights) and learning procedure stay three separate things."""
from __future__ import annotations

from types import SimpleNamespace

import torch

from . import graph as G
from . import keyed as KE
from . import solve as SO


class Shared:
    """``g`` [M] graphs, ``W`` {kind: [M * E, slots, ..]} their weights. ``at``: how many problems are computed together."""

    def __init__(self, g, key, E=4, at=16, W=None, name="shared"):
        self.g, self.M, self.E, self.at, dev = g, len(g), E, at, g.op.device
        self.W = {k: v for k, v in G.fresh(KE.sub(key, E), SO.C, name).items() if k not in ("O", "Ob")} if W is None else W
        m = torch.arange(self.M, device=dev).repeat_interleave(at).repeat_interleave(E)
        self.i = m * E + torch.arange(E, device=dev).repeat(self.M * at)
        self.plan = G.Plan(g.pick(m), torch.arange(at, device=dev).repeat(self.M).repeat_interleave(E), at, check=False)
        N = len(m)
        self.O = dict(O=torch.eye(G.H, device=dev).expand(N, 1, G.H, G.H), Ob=torch.zeros(N, 1, G.H, device=dev))
        self.prob = torch.arange(at, device=dev).repeat(self.M)
        self.flops = self.plan.flops[::E].view(self.M, at)[:, 0]

    def _features(self, X, keep):
        P = G.Params({k: self.O[k] if k in self.O else self.W[k][self.i] for k in G.shapes(SO.C)})
        z, heap, h = self.plan.forward(P, X, keep=True)
        bad = ~torch.isfinite(z) | (z.abs() > 1e3)
        H = torch.nan_to_num(z, 0, 0, 0).clamp(-1e3, 1e3).view(self.M * self.at, self.E, -1, G.H).transpose(1, 2).flatten(2)
        return P, H, bad, (heap, h) if keep else None

    @torch.no_grad()
    def answer(self, X, y, on, classes, Q, chunk=512):
        """Problems [at, ..] -> own [M, at, n, C], said [M, at, q, C]: log probabilities of the forecasts of the rows by the others and of the answers"""
        n = X.shape[1]
        _, H, _, _ = self._features(torch.cat([X, Q], 1), False)
        r = [SO.solve(H[a:a + chunk, :n], H[a:a + chunk, n:], y[p], on[p], classes[p]) for a in range(0, len(H), chunk) for p in (self.prob[a:a + chunk],)]
        return tuple(torch.cat([x[j] for x in r]).view(self.M, self.at, -1, SO.C) for j in (0, 1))

    def gradient(self, X, y, on, classes, chunk=512):
        """-> mean loss [M] of forecasting every row by the others, its derivative by the shared weights"""
        n = X.shape[1]
        with torch.no_grad():
            P, H, bad, kept = self._features(X, True)
        loss, gz = [], []
        for a in range(0, len(H), chunk):
            p, x = self.prob[a:a + chunk], H[a:a + chunk].detach().requires_grad_()
            with torch.enable_grad():
                s = SO.solve(x, x[:, :0], y[p], on[p], classes[p])[2]
                gz.append(torch.autograd.grad(-s.sum() / self.at, x)[0])
            loss.append(-s.detach())
        with torch.no_grad():
            z = torch.nan_to_num(torch.cat(gz), 0, 0, 0).view(self.M * self.at, n, self.E, G.H).transpose(1, 2).flatten(0, 1).masked_fill(bad, 0)
            D = self.plan.backward(P, *kept, z)
            D = {k: torch.zeros_like(v).index_add_(0, self.i, torch.nan_to_num(D[k], 0, 0, 0)) for k, v in self.W.items()}
        return torch.cat(loss).view(self.M, self.at).mean(1), D

    def learn(self, dom, train, held, key, steps=300, lr=0.005, clip=1.0, look=25):
        """Adam on the problems ``train`` of ``dom`` (X, y, on, classes); every graph keeps the weights that were best on the problems ``held``. -> curves [looks, M] of the held problems. ``work`` counts operations."""
        m, v = ({k: torch.zeros_like(x) for k, x in self.W.items()} for _ in range(2))
        best, keep, curve = self.judge(dom, held), {k: x.clone() for k, x in self.W.items()}, []
        curve.append(best.clone())
        own = lambda x: x.view(self.M, -1)
        for s in range(steps):
            i = train[KE.uniform(key, ("batch", s), len(train))[0].argsort()[:self.at]]
            _, D = self.gradient(dom.X[i], dom.y[i], dom.on[i], dom.classes[i])
            norm = sum(own(x).square().sum(1) for x in D.values()).sqrt()
            c = (clip / norm.clamp(min=1e-9)).clamp(max=1).repeat_interleave(self.E)
            r = lr * min(1, (s + 1) / 20) * (1 - s / steps) ** 0.5
            for k, x in D.items():
                x = x * c.view(-1, *(1,) * (x.dim() - 1))
                m[k] = 0.9 * m[k] + 0.1 * x
                v[k] = 0.99 * v[k] + 0.01 * x * x
                self.W[k] = self.W[k] - r * (m[k] / (1 - 0.9 ** (s + 1))) / ((v[k] / (1 - 0.99 ** (s + 1))).sqrt() + 1e-8)
            if s % look == look - 1:
                now = self.judge(dom, held)
                curve.append(now)
                b = now < best
                best = torch.where(b, now, best)
                bb = b.repeat_interleave(self.E)
                keep = {k: torch.where(bb.view(-1, *(1,) * (x.dim() - 1)), x, keep[k]) for k, x in self.W.items()}
        self.W = keep
        return torch.stack(curve)

    def judge(self, dom, which):
        """Mean loss [M] of forecasting every row by the others on the problems ``which`` (public rows only)"""
        return -self.rows(dom, which)[0].mean((1, 2))

    @torch.no_grad()
    def rows(self, dom, which, Q=None, t=None):
        """-> log probability of the truth: own [M, problems, n]; and with questions Q [problems of dom, q] and their truths t also said [M, problems, q]"""
        own, said = [], []
        for i in which.split(self.at):
            j = torch.cat([i, i[:1].expand(self.at - len(i))])
            o, a = self.answer(dom.X[j], dom.y[j], dom.on[j], dom.classes[j], dom.X[j][:, :0] if Q is None else Q[j])
            own.append(o.gather(3, dom.y[j][None, ..., None].expand(self.M, -1, -1, 1))[..., 0][:, :len(i)])
            if Q is not None:
                said.append(a.gather(3, t[j][None, ..., None].expand(self.M, -1, -1, 1))[..., 0][:, :len(i)])
        return torch.cat(own, 1), torch.cat(said, 1) if Q is not None else None

    def cost(self, n, problems, steps):
        """Operations of learning [M]: forward and twice as much backward of every row, and three solves for one"""
        f = self.E * self.flops * n
        return steps * self.at * (3 * f + 3 * (SO.cost(self.flops, n, self.E) - f)) + problems * SO.cost(self.flops, n, self.E)
