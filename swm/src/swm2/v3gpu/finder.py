"""Round 55: a recurrent reader of labelled rows that says where a hidden operation u = g(f(a, b), c) sits: which quantity it replaces, a and b inside, c beside. It is trained on problems it makes for itself (operations of its own makers or waves, readouts of
other draws), never on a host's truth, and it only PROPOSES: the ordinary search starts from its belief and weighs it back, so a bad proposal costs work and no correctness."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from . import inventor as I


class Block(nn.Module):
    """Cells [B, rows, columns + 1, w]: across the columns of a row, across the rows of a column, then every cell by itself"""

    def __init__(self, w, heads):
        super().__init__()
        self.heads, self.n = heads, nn.ModuleList(nn.LayerNorm(w) for _ in range(3))
        self.a, self.ao, self.b, self.bo = nn.Linear(w, 3 * w), nn.Linear(w, w), nn.Linear(w, 3 * w), nn.Linear(w, w)
        self.f = nn.Sequential(nn.Linear(w, 3 * w), nn.GELU(), nn.Linear(3 * w, w))
        for m in (self.ao, self.bo, self.f[2]):
            nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)

    def attend(self, h, qkv, out, mask=None):
        B, n, w = h.shape
        q, k, v = qkv(h).view(B, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        return out(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(B, n, w))

    def forward(self, h, on):
        B, n, c, w = h.shape
        m = on[:, None].expand(-1, n, -1).reshape(B * n, 1, 1, c)
        h = h + self.attend(self.n[0](h).view(B * n, c, w), self.a, self.ao, m).view(B, n, c, w)
        h = h + self.attend(self.n[1](h).transpose(1, 2).reshape(B * c, n, w), self.b, self.bo).view(B, c, n, w).transpose(1, 2)
        return h + self.f(self.n[2](h))


class Finder(nn.Module):
    def __init__(self, w=256, blocks=4, heads=8, waves=12, rank=64, histories=9, recurrent=True, turns=6):
        super().__init__()
        self.cfg = dict(w=w, blocks=blocks, heads=heads, waves=waves, rank=rank, histories=histories, recurrent=recurrent, turns=turns)
        self.register_buffer("freq", torch.linspace(.3, 4., waves))
        self.cell, self.label = nn.Linear(2 * waves + 1, w), nn.Sequential(nn.Linear(2 * I.BINS, w), nn.GELU(), nn.Linear(w, w))
        self.kind, self.start = nn.Embedding(histories, w), nn.Linear(w, w)
        self.blocks = nn.ModuleList(Block(w, heads) for _ in range(blocks if recurrent else blocks * turns))
        self.out, self.pool = nn.LayerNorm(w), nn.Linear(w, 1)
        self.inside, self.beside, self.node = nn.Linear(w, 2 * rank), nn.Linear(w, 2 * rank), nn.Linear(w, 2)
        self.one_in, self.one_out = nn.Linear(w, 2), nn.Linear(w, 2)
        self.rank = rank

    def forward(self, x, says, on, kind, turns=None):
        """x [B, n, c] standardised columns, says [B, n, 2, BINS] log chance of the label over either quantity, on [B, c] columns in use, kind [B] (0: unknown) -> log q [B, 2, c, c, c] over (quantity, a, b, beside), a list over the turns"""
        B, n, c = x.shape
        a = x[..., None] * self.freq
        h = self.cell(torch.cat([a.sin(), a.cos(), x[..., None] / 4], -1))
        r = self.label((says.clamp(min=-6) + 1.5).flatten(2)) + self.kind(kind)[:, None]
        first = torch.cat([r[:, :, None], h + self.start(r)[:, :, None]], 2)                 # the row's label is with every cell from the start
        on = torch.cat([torch.ones_like(on[:, :1]), on], 1)
        h, out, T = first, [], turns or self.cfg["turns"]
        for t in range(T):
            for b in (self.blocks if self.cfg["recurrent"] else self.blocks[t * self.cfg["blocks"]:(t + 1) * self.cfg["blocks"]]):
                h = checkpoint(b, h, on, use_reentrant=False) if self.training and torch.is_grad_enabled() else b(h, on)      # memory, not time, is short
            out.append(self.said(h, on[:, 1:]))
        return out

    def said(self, h, on):
        h = self.out(h)
        p = torch.softmax(self.pool(h), 1)
        h = (h * p).sum(1)                                                                   # [B, c + 1, w]
        s, h = h[:, 0], h[:, 1:]
        B, c, _ = h.shape
        U, V = self.inside(h).view(B, c, 2, self.rank), self.beside(h).view(B, c, 2, self.rank)
        pair = torch.einsum("baqr,bbqr->bqabr".replace("bbqr", "bdqr").replace("bqabr", "bqadr"), U, U)
        L = torch.einsum("bqadr,beqr->bqade", pair, V) / math.sqrt(self.rank)
        i, o = self.one_in(h).transpose(1, 2), self.one_out(h).transpose(1, 2)               # [B, 2, c]
        L = L + i[..., None, None] + i[:, :, None, :, None] + o[:, :, None, None] + self.node(s)[:, :, None, None, None]
        eye = torch.eye(c, dtype=torch.bool, device=h.device)
        off = eye[None, :, :, None] | eye[None, :, None] | eye[None, None] | ~on[:, :, None, None] | ~on[:, None, :, None] | ~on[:, None, None]
        L = L.float().masked_fill(off[:, None], -torch.inf)
        return torch.log_softmax(L.flatten(1), 1).view(B, 2, c, c, c)


def loss(L, place):
    """place [B, 4]; the two inside may be exchanged"""
    r = torch.arange(len(L), device=L.device)
    q, a, b, c = place.unbind(1)
    return -torch.logaddexp(L[r, q, a, b, c], L[r, q, b, a, c])


@torch.no_grad()
def says_of(curves, k, y):
    """curves [B, n, C, BINS], y [B, n] -> [B, n, BINS] log chance of the label, one percent of doubt"""
    ok = (torch.arange(I.C, device="cuda")[None] < k[:, None])[:, None, :, None]
    p = torch.softmax(curves.float().masked_fill(~ok, -torch.inf), 2)
    p = (1 - I.DOUBT) * p + I.DOUBT * ok / k[:, None, None, None]
    return p.gather(2, y[:, :, None, None].expand(-1, -1, 1, I.BINS))[:, :, 0].clamp(min=1e-6).log()


@torch.no_grad()
def problems(B, n, g, shelf, makers, most=15, waves=.3):
    """B problems of its own making: ``shelf`` readouts (I.readouts), ``makers`` twins.Makers or None. Chance alone, no host"""
    dev = "cuda"
    rnd = lambda *s: torch.randn(*s, device=dev, generator=g)
    count = torch.randint(4, most + 1, (B,), device=dev, generator=g)
    on = torch.arange(most, device=dev)[None] < count[:, None]
    x = rnd(B, n, most)
    three = (torch.rand(B, most, device=dev, generator=g) + 9. * ~on).argsort(1)[:, :3]
    node = torch.randint(2, (B,), device=dev, generator=g)
    col = lambda i: x.gather(2, three[:, i][:, None, None].expand(-1, n, 1))[..., 0]
    W = [I.Waves(B, g) for _ in range(4)]
    old = torch.stack([W[0](rnd(B, n, 2)), W[1](rnd(B, n, 2))], 2)
    u = W[3](torch.stack([W[2](torch.stack([col(0), col(1)], -1)), col(2)], -1))
    kind = torch.zeros(B, dtype=torch.long, device=dev)
    if makers is not None:
        H = makers.S.shape[0]
        kind = torch.where(torch.rand(B, device=dev, generator=g) < waves, 0, 1 + torch.randint(H, (B,), device=dev, generator=g))
        makers.serve((kind - 1).clamp(min=0))
        z = rnd(B, 2, makers.z + 1)
        f = makers(z[:, :1], torch.stack([col(0), col(1)], -1)[:, None]).clamp(-4, 4)[:, 0]
        v = makers(z[:, 1:], torch.stack([f, col(2)], -1)[:, None]).clamp(-4, 4)[:, 0]
        u = torch.where((kind > 0)[:, None], v, u)
    i = torch.randint(len(shelf["k"]), (B,), device=dev, generator=g)
    d = {k: v[i] for k, v in shelf.items()}
    law = torch.where((torch.arange(2, device=dev)[None] == node[:, None])[:, None], u[..., None], old)
    y = I.truth(d, law)
    T = d["table"]
    says = torch.stack([says_of(I.curves(T, old[..., 1]), d["k"], y), says_of(I.curves(T.transpose(2, 3), old[..., 0]), d["k"], y)], 2)
    keep = torch.rand(B, device=dev, generator=g) < .7                                       # sometimes it is not told whose past the problem belongs to
    return dict(x=x, says=says, on=on, kind=kind * keep), torch.cat([node[:, None], three], 1)
