"""Strong baselines without learned representation: the same Bayesian evidence machinery, the same training of how evidence is weighed, but

hand     a broad hand-written library of pair terms (powers, products, saturation, sine, two memories with trained time constants)
frozen   the feature network of ``Basis`` as it was drawn at random, never trained
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from . import nets as N


class Terms(nn.Module):
    k = 12

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(3))                                            # width of the saturations and of the sine

    def forward(self, z):
        xi, xj, xy, f, s, own = z[..., 0], z[..., 1], z[..., 2], z[..., 3], z[..., 4], z[..., 5]
        a = self.scale.exp()
        return torch.stack([xj, xj ** 2 / 2, xj ** 3 / 6, xy, xi * xy / 2, torch.tanh(2 * a[0] * xj), torch.sin(2 * a[1] * xj), f, s, xi * s, s ** 2 / 2, torch.tanh(2 * a[2] * (xi - xj))], -1)


class Hand(N.Basis):
    def __init__(self, **_):
        super().__init__(k=Terms.k, h=8)
        self.cfg, self.phi = {"kind": "hand"}, Terms()


    def infer(self, ev, k, prior=None):
        """``Basis.infer`` with the linear algebra in double precision: hand-written terms are nearly collinear."""
        x, m = self.nodes(ev.y[:, :k, :-1], ev.U[:, :k], ev.dt)
        X, r = self.feats(x, m, ev), (ev.y[:, :k, 1:] - ev.y[:, :k, :-1]) / ev.dt[:, None, None, None]
        s2 = torch.exp(self.logs) + 2 * (ev.sig[:, :k] / ev.dt[:, None, None]) ** 2
        w = (ev.step[:, :k, :, None] / s2[:, :, None])
        X, r, w = (q.double().flatten(1, 2).transpose(1, 2) for q in (X, r, w))
        Xw = (X * w[..., None]).transpose(-1, -2)
        G, g, n = Xw @ X, Xw @ r[..., None], X.shape[-1]
        lv = torch.cat([self.logv.repeat(ev.V), self.logc[None]]).double().expand(ev.W, ev.C, n)
        for it in range(2):
            c = torch.cholesky_solve(g, torch.linalg.cholesky(G + torch.diag_embed(torch.exp(-lv)) + 1e-4 * torch.eye(n, dtype=torch.double)))[..., 0]
            if it == 0:
                e = torch.log((c[..., :-1].reshape(ev.W, ev.C, ev.V, self.k) ** 2).mean(-1) + 1e-5).float()
                z = self.sparse(torch.stack([e, e - e.mean(-1, keepdim=True), torch.full_like(e, math.log(self.k))], -1))
                lv = lv + torch.cat([z.expand(ev.W, ev.C, ev.V, self.k).flatten(-2), torch.zeros(ev.W, ev.C, 1)], -1).clamp(-8, 4)
        return c.float()


class Frozen(N.Basis):
    def __init__(self, k=8, h=48, **_):
        super().__init__(k, h)
        self.cfg = {"kind": "frozen", "k": k, "h": h}
        for p in self.phi.parameters():
            p.requires_grad_(False)


N.KIND.update(hand=Hand, frozen=Frozen)
fit, measure = N.fit, N.measure
