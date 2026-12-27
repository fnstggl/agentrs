"""The conventional way to learn from evidence in context: a small Transformer. Every measured transition is a token; self-attention over the evidence, cross-attention from the present state, output = rate of
change of all channels. Trained on exactly the same worlds, prefixes, questions and loss as ``Basis`` and ``Slots``. Channels have no order, so it practises with random orders (and signs are left alone, as for the others)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import nets as N
from .packs import MMAX, NMAX

VX = NMAX + MMAX


class Attention(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.h, self.q, self.kv, self.o = heads, nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)

    def keys(self, z):
        k, v = self.kv(z).chunk(2, -1)
        s = lambda a: a.unflatten(-1, (self.h, -1)).transpose(1, 2)
        return s(k), s(v)

    def forward(self, x, kv, mask):
        q = self.q(x).unflatten(-1, (self.h, -1)).transpose(1, 2)
        return self.o(F.scaled_dot_product_attention(q, *kv, attn_mask=mask[:, None, None]).transpose(1, 2).flatten(-2))


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.a, self.n1, self.n2, self.nk = Attention(d), nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.f = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))

    def forward(self, x, kv, mask):
        x = x + self.a(self.n1(x), kv, mask)
        return x + self.f(self.n2(x))


class Attend(N.Core):
    def __init__(self, d=64, layers=2, **_):
        super().__init__()
        self.cfg = {"kind": "attend", "d": d, "layers": layers}
        self.past, self.now = nn.Linear(3 * VX + NMAX + VX, d), nn.Linear(3 * VX + VX, d)
        self.empty = nn.Parameter(torch.zeros(1, 1, d))
        self.enc, self.dec = nn.ModuleList([Block(d) for _ in range(layers)]), nn.ModuleList([Block(d) for _ in range(layers)])
        self.out = nn.Linear(d, NMAX)
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)

    def pad(self, a, ev, perm):
        """[..., V] (channels then actuators, cut to this batch) -> [..., VX] in the batch's random order of channels."""
        c = F.pad(a[..., :ev.C], (0, NMAX - ev.C))[..., perm]
        return torch.cat([c, F.pad(a[..., ev.C:], (0, MMAX - ev.A))], -1)

    def state(self, x, m, ev, perm):
        node = ev.node.float().reshape((ev.W,) + (1,) * (x.dim() - 2) + (ev.V,)).expand(x.shape)
        return torch.cat([self.pad(x, ev, perm), self.pad(m[..., 0], ev, perm), self.pad(m[..., 1], ev, perm), self.pad(node, ev, perm)], -1)

    def infer(self, ev, k):
        perm = torch.randperm(NMAX) if self.training else torch.arange(NMAX)
        x, m = self.nodes(ev.y[:, :k, :-1], ev.U[:, :k], ev.dt)
        r = (ev.y[:, :k, 1:] - ev.y[:, :k, :-1]) / ev.dt[:, None, None, None]
        z = self.past(torch.cat([self.state(x, m, ev, perm), F.pad(r, (0, NMAX - ev.C))[..., perm]], -1)).flatten(1, 2)
        z = torch.cat([self.empty.expand(ev.W, 1, -1), z], 1)
        mask = torch.cat([torch.ones(ev.W, 1, dtype=torch.bool), ev.step[:, :k].flatten(1)], 1)
        for b in self.enc:
            z = b(z, b.a.keys(b.nk(z)), mask)
        return {"kv": [b.a.keys(b.nk(z)) for b in self.dec], "mask": mask, "perm": perm}

    def rate(self, c, ev, x, m, h):
        s = self.state(x, m, ev, c["perm"])                                                   # [W,B,T,...]
        z = self.now(s).flatten(1, 2)
        for b, kv in zip(self.dec, c["kv"]):
            z = b(z, kv, c["mask"])
        d = self.out(z).unflatten(1, x.shape[1:3])
        inv = torch.argsort(c["perm"])
        return d[..., inv][..., :ev.C] * ev.dt[:, None, None, None] * ev.chan[:, None, None], h


N.KIND.update(attend=Attend)
fit, measure = N.fit, N.measure
