"""The investigator: labelled rows in, competing executable specialists and a learning rule for them out.

phi (all parameters here) is trained only through the loss of the generated specialists on independent rows. ``K`` hypotheses are ``K`` child networks with
a probability each; the update rule is 12 numbers per child tensor. ``blind`` cuts the evidence and leaves what every problem has in common
(a learned starting point and a learned rule, as in MAML), the control for "it only learned a good prior".
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import child as CH
from . import core as CO
from . import rule as R
from . import upstream as U
from .episodes import C, D


FAST = [True]


class Investigator(nn.Module):
    def __init__(self, core="hrm", d=192, blocks=4, depth=2, low=2, slots=32, K=4, hidden=48, layers=1, dec=512, blind=False, per_tensor=True):
        super().__init__()
        self.cfg = dict(core=core, d=d, blocks=blocks, depth=depth, low=low, slots=slots, K=K, hidden=hidden, layers=layers, dec=dec, blind=blind, per_tensor=per_tensor)
        self.K, self.hidden, self.layers, self.blind = K, hidden, layers, blind
        self.x_in, self.y_in = nn.Linear(D, d), nn.Embedding(C + 1, d)
        self.size_in = nn.Linear(4, d)
        self.enc = CO.Block(d, max(1, d // 64))
        self.S0 = nn.Parameter(torch.randn(slots, d))
        self.H0 = nn.Parameter(torch.randn(K, d))
        self.core = CO.Core(core, d, blocks, depth, low)
        # upstream MotherNet decoder: state of one hypothesis -> all weights of one child
        self.gen = U.mothernet().MLPModelDecoder(emsize=d, n_out=C, hidden_size=dec, decoder_type="average", predicted_hidden_layer_size=hidden, predicted_hidden_layers=layers, in_size=D, decoder_activation="gelu")
        with torch.no_grad():
            self.gen.mlp[-1].weight.mul_(0.3)
        self.belief = nn.Linear(d, 1)
        self.n_tensors = 2 * (layers + 1)
        self.tensor_in = nn.Parameter(torch.randn(self.n_tensors, d))
        self.rule = nn.Sequential(nn.Linear(2 * d, 128), nn.GELU(), nn.Linear(128, R.D))
        nn.init.zeros_(self.rule[-1].weight)
        with torch.no_grad():
            self.rule[-1].bias.copy_(R.inverse(lr=3e-3, wd=1e-3, warmup=0.0))                # starts as an ordinary AdamW step
        self.per_tensor = per_tensor

    def evidence(self, ep):
        """Rows as tokens. ep: X [B,n,D], y [B,n], d, k. Absent rows are marked by y = -1."""
        X, y = ep["X"], ep["y"]
        have = y >= 0
        sc = (D / ep["d"].to(X.dtype)).sqrt()[:, None, None]
        t = self.x_in(X * sc) + self.y_in(torch.where(have, y, torch.full_like(y, C)))
        n = have.sum(1).float()
        c = torch.stack([ep["d"].float() / D, ep["k"].float() / C, torch.log(n + 1) / 5, (n / 64).clamp(max=4)], -1).to(X.dtype)
        t = torch.cat([self.size_in(c)[:, None], t], 1)
        m = torch.cat([torch.ones(len(X), 1, dtype=torch.bool), have], 1)
        if self.blind:
            t, m = t * 0, torch.cat([m[:, :1], have & False], 1)
        return self.enc(t, None, m[:, None, None]), m

    def think(self, ep, depth=None, carry=None, every=False, tamper=None):
        with torch.autocast("cpu", torch.bfloat16, enabled=FAST[0]):                           # matrix units of the CPU; children and their derivatives stay in 32 bits
            E, m = self.evidence(ep)
            B = len(E)
            S = torch.cat([self.S0, self.H0]).unsqueeze(0).expand(B, -1, -1)
            z, out = self.core(S, E, m, depth, carry, every, tamper)
        return (z if z.dtype == torch.float64 else z.float()), out

    def decode(self, z):
        """State -> (children weights [B*K, ...], log belief [B, K], rule [B, tensors, 12])."""
        B, d = z.shape[0], z.shape[-1]
        h = z[:, -self.K:]
        w = self.gen(h.reshape(1, B * self.K, d), None)
        P = []
        for b, a in w:
            P += [a, b[:, None]]
        s = z[:, :-self.K].mean(1)
        s = s[:, None].expand(-1, self.n_tensors, -1)
        r = self.rule(torch.cat([s, self.tensor_in[None].expand(B, -1, -1)], -1))
        return P, torch.log_softmax(self.belief(h)[..., 0], -1), (r if self.per_tensor else r.mean(1))

    def forward(self, ep, depth=None, **kw):
        return self.decode(self.think(ep, depth, **kw)[0])


def classes(ep):
    return torch.arange(C)[None] < ep["k"][:, None]


def rep(t, K):
    return t.repeat_interleave(K, 0)


def study(P, r, ep, steps, K, **kw):
    """Every child of every problem learns ``steps`` updates from the rows its parent has seen, under the generated rule."""
    if steps == 0:
        return P
    have = ep["y"] >= 0
    return CH.unroll(P, rep(r, K), rep(ep["X"], K), rep(ep["y"].clamp(min=0), K), steps, rep(classes(ep), K), rep(have.float(), K), **kw)


def logp(P, X, ep, K):
    """Class log probabilities of every child: [B, K, q, C]."""
    z = CH.forward(P, rep(X, K), rep(classes(ep), K))
    return torch.log_softmax(z, -1).reshape(len(X), K, X.shape[1], -1)


def mixture(lp, w, y, block=1):
    """-log of the probability of the answers per problem and row. ``block`` answers are explained by one and the same hypothesis; 1 = ordinary averaging of forecasts."""
    l = torch.gather(lp, 3, y[:, None, :, None].expand(-1, lp.shape[1], -1, 1))[..., 0]
    B, K, q = l.shape
    l = l[:, :, :q // block * block].reshape(B, K, -1, block).sum(3)
    return -torch.logsumexp(l + w[:, :, None], 1).mean(1) / block


def tensors(b):
    return {k: (torch.as_tensor(v) if k != "tag" else v) for k, v in b.items()}
