"""A second way for evidence to change the belief, after the closed-form one.

The closed form explains the *increments* of an experiment, one step at a time; with noisy sensors a single increment says little, and small systematic errors add up over a long prediction. ``Relive`` lets the
learner go through its own experiments again, start to end, with its present belief, and corrects the belief from the whole-course errors, measured in the metric of what the evidence has already settled
(posterior covariance). How far to go, how much a late error counts against an early one, how much of an error is the learner's own inability: trained, together with the features, through the unrolled update.

    c_0 = closed form;   c_{j+1} = c_j - a_j S dL/dc_j;   L = sum over runs, steps  w(t) (course under c_j - measured)^2 / (2 (sigma^2 + s_t^2))  + distance to the prior
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from . import nets as N


class Relive(N.Basis):
    def __init__(self, k=8, h=48, steps=3, **_):
        super().__init__(k, h)
        self.cfg, self.steps = {"kind": "relive", "k": k, "h": h, "steps": steps}, steps
        self.rate_ = nn.Parameter(torch.full((steps,), -1.0))                                  # log step sizes
        self.own = nn.Parameter(torch.tensor([-3.0, 0.0]))                                    # log of the learner's own error per step, and its growth with the length of the prediction
        self.keep = nn.Parameter(torch.tensor(0.0))                                           # weight of the closed-form belief as a prior for the correction

    def posterior(self, ev, k):
        """Like ``Basis.infer`` but also returns the precision of the belief."""
        x, m = self.nodes(ev.y[:, :k, :-1], ev.U[:, :k], ev.dt)
        X, r = self.feats(x, m, ev), (ev.y[:, :k, 1:] - ev.y[:, :k, :-1]) / ev.dt[:, None, None, None]
        s2 = torch.exp(self.logs) + 2 * (ev.sig[:, :k] / ev.dt[:, None, None]) ** 2
        w = (ev.step[:, :k, :, None] / s2[:, :, None]).float()
        X, r, w = X.flatten(1, 2).transpose(1, 2), r.flatten(1, 2).transpose(1, 2), w.flatten(1, 2).transpose(1, 2)
        P = X.shape[-1]
        Xw = (X * w[..., None]).transpose(-1, -2)
        G, g = Xw @ X, Xw @ r[..., None]
        lv = torch.cat([self.logv.repeat(ev.V), self.logc[None]]).expand(ev.W, ev.C, P)
        for it in range(2):
            A = G + torch.diag_embed(torch.exp(-lv)) + 1e-4 * torch.eye(P)
            Lc = torch.linalg.cholesky(A)
            c = torch.cholesky_solve(g, Lc)[..., 0]
            if it == 0:
                e = torch.log((c[..., :-1].reshape(ev.W, ev.C, ev.V, self.k) ** 2).mean(-1) + 1e-5)
                z = self.sparse(torch.stack([e, e - e.mean(-1, keepdim=True), torch.full_like(e, math.log(self.k))], -1))
                lv = lv + torch.cat([z.expand(ev.W, ev.C, ev.V, self.k).flatten(-2), torch.zeros(ev.W, ev.C, 1)], -1).clamp(-8, 4)
        return c, A, Lc

    def misfit(self, c, c0, A, ev, k):
        """Whole-course error of all runs under belief c, one number per world."""
        P = self.rollout(c, ev, ev.y[:, :k, 0], ev.U[:, :k], ev.T)[:, :, 1:]
        t = torch.arange(1, ev.T + 1) / 8.0
        own = torch.exp(2 * self.own[0]) * (1 + torch.nn.functional.softplus(self.own[1]) * t) ** 2
        v = ev.sig[:, :k, None] ** 2 + own[None, None, :, None]
        e = (P - ev.y[:, :k, 1:]) ** 2 / v
        w = (ev.step[:, :k, :, None] * ev.chan[:, None, None]).float()
        d = c - c0
        near = torch.einsum("wcp,wcpq,wcq->w", d, A, d)
        return 0.5 * (torch.log1p(e / 4) * 4 * w).sum((1, 2, 3)) + 0.5 * torch.exp(self.keep) * near          # robust: a course that ran away must not dominate

    def infer(self, ev, k, prior=None, train=None):
        c, A, Lc = self.posterior(ev, k)
        c0 = c
        live = self.training if train is None else train
        for j in range(self.steps):
            with torch.enable_grad():
                q = c if live else c.detach().requires_grad_(True)
                if live and not q.requires_grad:
                    q = q.clone().requires_grad_(True)
                g, = torch.autograd.grad(self.misfit(q, c0, A, ev, k).sum(), q, create_graph=live)
            d = torch.cholesky_solve(g[..., None], Lc)[..., 0]
            n = torch.sqrt(torch.einsum("wcp,wcpq,wcq->wc", d, A, d) + 1e-9)[..., None]
            c = c - torch.exp(self.rate_[j]) * d * torch.clamp(6.0 / n, max=1.0)               # never further than a few posterior deviations at once
            if not live:
                c = c.detach()
        return c


N.KIND.update(relive=Relive)
fit, measure = N.fit, N.measure


def warm(tag, donor, steps=3):
    """A finished ``Basis`` inside, correction added with its starting numbers."""
    import pickle

    from .rec import art
    st = pickle.load(open(art(f"P_{donor}.pkl"), "rb"))
    net = Relive(**{k: v for k, v in st["cfg"].items() if k != "kind"}, steps=steps)
    net.load_state_dict(st["state"], strict=False)
    pickle.dump({"cfg": net.cfg, "state": net.state_dict(), "steps": 0, "seed": 0}, open(art(f"P_{tag}.pkl"), "wb"), 4)
    return net
