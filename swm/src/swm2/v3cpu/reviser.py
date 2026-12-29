"""Learning to revise: a small network that gets the donor's forecasts, the bought rows and the questions, and was trained on practice groups in which a law had changed in several ways (results/swm3/v3cpu/DESIGN_REVISE.md, second part)

It treats all classes alike (tokens are pairs of a row and a class, names mean nothing) and has no hypothesis about kinds of change built in. What it can use: how alike two rows are in the inputs, in the donor's forecasts, and whether they lie on the same side."""
import hashlib

import numpy as np
import torch
from torch import nn

from . import revise as RV

PRACTISED, NOVEL = ("holds", "reversed", "renamed", "other", "shifted"), ("merged", "column swapped")
ASKED = 128


def group(key, fams, kinds=PRACTISED + NOVEL):
    """One donor and a recipient of every kind, same first eight rows, same inputs everywhere -> arrays; outside the law is changed, inside it is the donor's"""
    for t in range(400):
        r = np.random.default_rng(int.from_bytes(hashlib.sha256(repr(("reviser", key, t)).encode()).digest()[:8], "big"))
        d, k, seed, n = int(r.integers(6, 11)), int(r.integers(2, 5)), int(r.integers(2 ** 62)), RV.DONOR + 2048 + RV.REF
        X = RV.inputs(seed, d, n)
        c, side = int(r.integers(d)), int(r.choice([-1, 1]))
        inside = side * X[:, c] < 0
        cuts = lambda s, q: np.searchsorted(np.quantile(s[-RV.REF:], q), s)
        even, state = np.arange(1, k) / k, r.bit_generator.state
        s = RV._law(r, X, fams)
        r.bit_generator.state = state                                                        # the same law with two columns exchanged: one that matters and one that does not
        a = np.random.default_rng(seed % 2 ** 32)
        r2 = np.random.default_rng(0)
        r2.bit_generator.state = state
        used = r2.permutation(d)[:int(r2.integers(2, 5))]
        p = np.arange(d)
        i, j = int(a.choice(used)), int(a.choice([q for q in range(d) if q not in used]))
        p[[i, j]] = p[[j, i]]
        swapped = RV._law(r, X[:, p], fams)
        f, h = cuts(s, even), cuts(RV._law(r, X, fams), even)
        off = [q for q in (r.permutation(k) for _ in range(20)) if (q != np.arange(k)).any() and (k == 2 or (q != np.arange(k)[::-1]).any())]
        low, one = float(r.choice([-1, 1])), int(r.integers(k - 1))
        laws = {"holds": f, "reversed": k - 1 - f, "renamed": off[0][f] if off else k - 1 - f, "other": h, "shifted": cuts(s, np.clip(even + low * .6 / k, .04, .96)),
                "merged": np.where(f == one, one + 1, f), "column swapped": cuts(swapped, even)}
        pool = np.arange(RV.DONOR, RV.DONOR + 2048)
        ins, outs = pool[inside[pool]], pool[~inside[pool]]
        first = ins[:RV.FIRST]
        if len(np.unique(f[first])) < 2 or np.bincount(f[:RV.DONOR], minlength=k).min() < RV.DONOR / k / 3:
            continue
        w = RV.LOT * RV.LOTS
        rows = np.concatenate([first, ins[RV.FIRST:RV.FIRST + w], outs[:w], ins[200:200 + ASKED // 4], outs[200:200 + 3 * ASKED // 4]])
        names = r.permutation(k)
        y = np.stack([names[np.where(inside, f, laws[q])][rows] for q in kinds]).astype(np.uint8)
        return dict(seed=seed, d=d, k=k, donor_y=names[f[:RV.DONOR]].astype(np.uint8), rows=rows, y=y, column=c, side=side)
    raise RuntimeError("no group found")


def seen(X, P, column, side, k, dim=10, classes=4):
    """What the network may see of the rows: inputs filled up to ten columns, the donor's forecasts filled up to four classes, the coordinate that tells the sides apart"""
    x, p = np.zeros((len(X), dim), np.float32), np.zeros((len(X), classes), np.float32)
    x[:, :X.shape[1]], p[:, :k] = X * (dim / X.shape[1]) ** .5, P
    return x, p, (side * X[:, column]).astype(np.float32)


class Block(nn.Module):
    def __init__(self, w, heads, pair):
        super().__init__()
        self.h, self.n1, self.n2, self.n3 = heads, nn.LayerNorm(w), nn.LayerNorm(w), nn.LayerNorm(w)
        self.q, self.k, self.v, self.o = nn.Linear(w, w), nn.Linear(w, w), nn.Linear(w, w), nn.Linear(w, w)
        self.pair = nn.Linear(pair, heads)
        self.mix, self.mlp = nn.Linear(2 * w, w), nn.Sequential(nn.Linear(w, 2 * w), nn.GELU(), nn.Linear(2 * w, w))

    def forward(self, z, near, live, real):
        """``z`` [B, N, C, w]; rows look at the E labelled rows, the first of N; ``near`` [B, N, E, pair]; ``live`` [B, E]; ``real`` [B, C]"""
        B, N, C, w = z.shape
        E, a = near.shape[2], self.n1(z)
        split = lambda t: t.view(*t.shape[:-1], self.h, w // self.h)
        s = torch.einsum("bnchd,bechd->bcnhe", split(self.q(a)), split(self.k(a[:, :E]))) / (w // self.h) ** .5 + self.pair(near).permute(0, 1, 3, 2)[:, None]
        s = s.masked_fill(~live[:, None, None, None], -1e9).softmax(-1)
        z = z + self.o(torch.einsum("bcnhe,bechd->bnchd", s, split(self.v(a[:, :E]))).reshape(B, N, C, w))
        m = real[:, None, :, None].float()
        b = self.n2(z)
        z = z + self.mix(torch.cat([b, ((b * m).sum(2, keepdim=True) / m.sum(2, keepdim=True)).expand_as(b)], -1))
        return z + self.mlp(self.n3(z))


class Reviser(nn.Module):
    """Forecast = the donor's log probabilities, times a learned trust, plus what the network adds. ``worth``: expected fall of the loss through one, two or four further lots, telling or placebo"""

    def __init__(self, w=48, heads=4, depth=3):
        super().__init__()
        self.enter, self.blocks = nn.Linear(6, w), nn.ModuleList([Block(w, heads, 24) for _ in range(depth)])
        self.near = nn.Sequential(nn.Linear(6, 24), nn.GELU(), nn.Linear(24, 24), nn.GELU())
        self.out, self.worth = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 2)), nn.Sequential(nn.LayerNorm(2 * w), nn.Linear(2 * w, 64), nn.GELU(), nn.Linear(64, 6))

    def forward(self, x, p, s, y, live, real, deaf=False):
        """``x`` [B, N, 10], ``p`` [B, N, C], ``s`` [B, N], ``y`` [B, E] labels of the first E rows, ``live`` [B, E] which of them are bought; ``deaf``: labels of rows after the first eight are not heard -> log probabilities [B, N - E, C], worth [B, 6]"""
        B, N, C = p.shape
        E = y.shape[1]
        lp, r = p.clamp_min(1e-4).log(), real.float()
        hot = torch.zeros(B, N, C).scatter_(2, nn.functional.pad(y, (0, N - E)).long()[..., None], 1.)
        lab = torch.zeros(N)
        lab[:E] = 1
        if deaf:
            lab[RV.FIRST:] = 0
        lab = lab[None, :, None].expand(B, N, C)
        side = (s > 0).float()
        z = self.enter(torch.stack([lp / 3, p, hot * lab, lab, side[..., None].expand(B, N, C), s[..., None].expand(B, N, C)], -1))
        e = slice(0, E)
        dist = ((x[:, :, None] - x[:, None, e]) ** 2).mean(-1)
        q = p / p.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        near = torch.stack([dist, dist.sqrt(), torch.einsum("bnc,bec->bne", q, q[:, e]), torch.einsum("bnc,bec->bne", p, p[:, e]), (side[:, :, None] == side[:, None, e]).float(), (s[:, :, None] - s[:, None, e]).abs()], -1)
        near = self.near(near)
        for b in self.blocks:
            z = b(z, near, live, real)
        o = self.out(z[:, E:])
        l = (lp[:, E:] * nn.functional.softplus(o[..., 0] + .54) + 3 * o[..., 1]).masked_fill(~real[:, None], -1e9).log_softmax(-1)
        m, t = r[:, None, :, None], z * r[:, None, :, None]
        have = live.float()[:, :, None, None]
        pooled = torch.cat([(t[:, :E] * have).sum((1, 2)) / (have * m).sum((1, 2)).clamp_min(1), t[:, E:].mean(1).sum(1) / r.sum(1, keepdim=True)], -1)
        return l, self.worth(pooled.detach())


def bought(n, m, far_first=False):
    """Which of the 8 + 24 + 24 rows are there after ``n`` telling and ``m`` placebo lots [B, 56]; the order in a group is first, inside, outside"""
    w = RV.LOT * RV.LOTS
    i, n, m = torch.arange(RV.FIRST + 2 * w)[None], torch.as_tensor(n)[:, None], torch.as_tensor(m)[:, None]
    return (i < RV.FIRST) | ((i >= RV.FIRST) & (i < RV.FIRST + m * RV.LOT)) | ((i >= RV.FIRST + w) & (i < RV.FIRST + w + n * RV.LOT))
