"""Exact replay of choosing what to train next from a fixed set of graphs (experiments/swm3/v3/atlas.py). A strategy sees only outcomes it has paid for.

    Table       outcomes of all graphs on all problems: gain over even odds on held rows [P, G], private loss [P, G], operations [P, G]
    order       fixed order: greedy on practice, the graph that raises the best score of the set most (per operation, if ``cheap``)
    Gauss       scores of the graphs of one problem as a draw from a Gaussian, mean and covariance from practice (shrunk); conditioned on what was paid; next: greatest expected improvement (per operation, if ``cheap``)
    play        runs a strategy on all problems side by side until ``steps`` graphs are trained -> which, one after the other
    worth       private loss of the graph with the best held score among those that a purse could pay"""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch


def table(held, loss, work, k):
    """``held`` in nats a row -> gain over even odds, bounded below: how bad a failed training is says nothing"""
    return SimpleNamespace(s=(held + torch.log(k.float())[:, None]).clamp(min=-0.3), held=held, loss=loss, work=work, P=len(held), G=held.shape[1])


def pick(t, i):
    return SimpleNamespace(s=t.s[i], held=t.held[i], loss=t.loss[i], work=t.work[i], P=len(i), G=t.G)


def order(t, steps, cheap=False):
    best, out, left = torch.zeros(t.P, device=t.s.device), [], torch.ones(t.G, dtype=torch.bool, device=t.s.device)
    cost = t.work.mean(0)
    for _ in range(steps):
        gain = (torch.maximum(t.s, best[:, None]) - best[:, None]).mean(0)
        v = (gain / cost if cheap else gain).masked_fill(~left, -1.0)
        j = int(v.argmax())
        out.append(j)
        left[j] = False
        best = torch.maximum(best, t.s[:, j])
    return torch.tensor(out, device=t.s.device)


class Gauss:
    def __init__(self, t, shrink=0.3, noise=0.02, cheap=False):
        c = t.s - t.s.mean(0)
        S = c.T @ c / (t.P - 1)
        self.mean, self.cov, self.noise, self.cheap, self.cost = t.s.mean(0), (1 - shrink) * S + shrink * torch.diag(S.diag()) + 1e-6 * torch.eye(t.G, device=S.device), noise, cheap, t.work.mean(0)

    def posterior(self, took, seen):
        """took [B, n], seen [B, n] their scores -> mean [B, G], spread [B, G]"""
        B, n = took.shape
        if n == 0:
            return self.mean.expand(B, -1), self.cov.diag().sqrt().expand(B, -1)
        K = self.cov[took[:, :, None], took[:, None, :]] + self.noise ** 2 * torch.eye(n, device=took.device)
        L = torch.linalg.cholesky(K)
        C = self.cov[took]                                                                   # [B, n, G]
        a = torch.cholesky_solve((seen - self.mean[took])[..., None], L)
        V = torch.linalg.solve_triangular(L, C, upper=False)
        return self.mean + (C * a).sum(1), (self.cov.diag() - V.square().sum(1)).clamp(min=1e-8).sqrt()

    def __call__(self, took, seen, blind=None):
        m, s = self.posterior(took, seen)
        best = seen.max(1, keepdim=True).values.clamp(min=0) if took.shape[1] else torch.zeros(len(took), 1, device=m.device)
        z = (m - best) / s
        ei = (m - best) * 0.5 * (1 + torch.erf(z / 2 ** 0.5)) + s * torch.exp(-z * z / 2) / math.sqrt(2 * math.pi)
        ei = ei.clamp(min=1e-12)                                                             # rounding must not make an impossible choice look good
        return ei / self.cost if self.cheap else ei


def play(t, strategy, steps, told=None):
    """``told`` [P]: the outcomes of these other problems are reported instead of the own ones -> [P, steps] graphs in the order in which they were trained"""
    took = torch.zeros(t.P, 0, dtype=torch.long, device=t.s.device)
    src = t.s if told is None else t.s[told]
    for _ in range(steps):
        v = strategy(took, src.gather(1, took)).clone()
        took = torch.cat([took, v.scatter(1, took, -math.inf).argmax(1)[:, None]], 1)
    return took


def worth(t, took, purses):
    """Private loss of the best held graph among the first ones that each purse [m] pays for -> [P, m]. Who cannot pay for the first graph has even odds only in name: the first is always paid"""
    w = t.work.gather(1, took).cumsum(1)
    h, l = t.held.gather(1, took), t.loss.gather(1, took)
    out = []
    for p in purses:
        on = w <= p
        on[:, 0] = True
        out.append(l.gather(1, h.masked_fill(~on, -1e9).argmax(1)[:, None])[:, 0])
    return torch.stack(out, 1)
