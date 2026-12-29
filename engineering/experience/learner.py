"""Recurrent context-dependent deep kernels for active few-shot adaptation."""

import math
import torch
from torch import nn
from torch.nn import functional as F


def tr(x):
    return x.transpose(-1, -2)


def diag(x):
    return x.diagonal(dim1=-2, dim2=-1)


def meanvar(x, y, gram, noise=0.06):
    n = y.shape[1]
    if not n:
        return torch.zeros_like(x[:, :, 0]), diag(gram)
    v = gram[:, :, :n]
    A = torch.linalg.inv(v[:, :n] + torch.eye(n) * noise)
    mu = (v @ (A @ y.unsqueeze(2))).squeeze(2)
    var = diag(gram) - ((v @ A) * v).sum(-1)
    # Leave each observation out of its own prediction.
    e = (A @ y.unsqueeze(2)).squeeze(2) / diag(A)
    return torch.cat([y - e, mu[:, n:]], 1), torch.cat([diag(A).reciprocal(), var[:, n:]], 1)


def base(x):
    d = (x @ tr(x)) * (0.375)
    r = diag(d)
    dist = (r.unsqueeze(1) + r.unsqueeze(2) - 2 * d).clamp_min(0)
    return 0.11 + 0.47 * d + 0.12 * d.square() + 0.3 * torch.exp(-0.85 * dist)


def solve(K, labels, rho, noise, old=16):
    """One joint model per slot. Differentiate through the entire conditioning step."""
    b, h, total, _ = K.shape
    n = labels.size(1)
    source = torch.arange(total) < old
    cross = source[None, :] != source[:, None]
    K = K * torch.where(cross, rho[:, :, None, None], 1.0)
    C = K[:, :, :n, :n] + noise[:, :, None, None] * torch.eye(n)
    L = torch.linalg.cholesky(C)
    y = labels[:, None, :, None].expand(-1, h, -1, -1)
    rhs = torch.cat([y, K[:, :, :n, n:]], -1)
    z = torch.linalg.solve_triangular(L, rhs, upper=False)
    u, v = z[:, :, :, :1], z[:, :, :, 1:]
    mu = (tr(u) @ v).squeeze(-2)
    cov = K[:, :, n:, n:] - tr(v) @ v
    logp = -diag(L).log().sum(-1) - (1.0 + 0.5 * n) * torch.log1p(0.5 * u.square().sum((-1, -2)))
    return mu, cov, logp


def combine(means, cov, w):
    m = (w[:, :, None] * means).sum(1)
    delta = means - m[:, None]
    S = (w[:, :, None, None] * (cov + delta[:, :, :, None] * delta[:, :, None, :])).sum(1)
    return m, S


def design(S, a):
    # Expected reduction of integrated variance under a moment-matched Gaussian.
    return S[:, :a, a:].square().mean(-1) / (0.065 + diag(S)[:, :a].clamp_min(0))


def bayes(ox, oy, x, y, q, mode="bayes"):
    if mode == "reset":
        ox, oy = ox[:, :0], oy[:, :0]
    X = torch.cat((ox, x, q), 1)
    B = base(X)
    lin = 0.09 + 0.34 * X @ tr(X)
    d = diag(lin)
    rbf = 0.08 + torch.exp(-0.65 * (d[:, :, None] + d[:, None] - 2 * lin).clamp_min(0))
    # Fixed reference with 3 kernels and 4 transfer strengths, marginalized analytically.
    bank = torch.stack([B, lin, rbf], 1).repeat_interleave(4, dim=1)
    rho = torch.tensor([-0.96, 0.0, 0.6, 0.98] * 3).expand(len(x), -1)
    noise = torch.tensor([0.06] * 4 + [0.13] * 4 + [0.04] * 4).expand_as(rho)
    m, S, lp = solve(bank, torch.cat((oy, y), 1), rho, noise, old=oy.size(1))
    if mode in ("reset", "transfer", "reverse"):
        keep = {"reset": 1, "transfer": 3, "reverse": 0}[mode]
        lp[:, torch.arange(12) % 4 != keep] = -torch.inf
    elif mode == "prior":
        lp = torch.zeros_like(lp)
    return combine(m, S, lp.softmax(-1))


class Loop(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, 4, batch_first=True)
        self.ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 3 * width), nn.GELU(), nn.Linear(3 * width, width)
        )

    def forward(self, h):
        t = self.norm(h)
        h = h + self.attn(t, t, t, need_weights=False)[0]
        return h + self.ff(h)


class Investigator(nn.Module):
    """One shared network. All task information comes from actions and past outcomes."""

    def __init__(self, width=64, loops=3, blind=False, static=False):
        super().__init__()
        self.loops, self.blind, self.static = loops, blind, static
        self.slots = nn.Parameter(0.18 * torch.randn(4, width))
        self.embed = nn.Sequential(nn.Linear(19, width), nn.GELU(), nn.Linear(width, width))
        self.loop = Loop(width)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 8 + 8 + 2 * 24))
        self.phi = nn.Sequential(nn.Linear(8, 48), nn.SiLU(), nn.Linear(48, 24))
        self.risk = nn.Sequential(
            nn.Linear(11, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 2)
        )
        self.register_buffer("prior", torch.tensor([-0.96, 0.0, 0.60, 0.98]).atanh())
        self.register_buffer("basis", torch.tensor([0.11, 0.47, 0.12, 0.25, 0.05]).log())
        nn.init.normal_(self.out[-1].weight, std=0.008)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, ox, oy, x, y, q, a=0):
        # A probe is a candidate in q[:,:a]. Its outcome is never an argument.
        B, n = y.shape
        obs = torch.cat((ox, x), 1)
        X = torch.cat((obs, q), 1)
        Z = torch.cat((oy, y), 1)
        old, so = meanvar(X, oy, base(X))
        new, sn = meanvar(X[:, 16:], y, base(X[:, 16:]))
        newp, snp = F.pad(new, (16, 0)), F.pad(sn, (16, 0))
        mask = (torch.arange(16 + n) < 16).float().expand(B, -1)
        time = torch.cat([torch.linspace(-1, 0, 16), torch.linspace(0.1, 1, max(n, 1))[:n]]).expand(
            B, -1
        )
        o = old[:, : 16 + n]
        u = newp[:, : 16 + n]
        extra = torch.stack(
            (
                Z,
                mask,
                time,
                o,
                u,
                so[:, : 16 + n],
                snp[:, : 16 + n],
                Z - o,
                Z - u,
                (Z - o).abs(),
                (Z - u).abs(),
            ),
            -1,
        )
        if self.blind:
            extra = torch.stack((0 * Z, mask, time, *([0 * Z] * 8)), -1)
        features = torch.cat((obs, extra), -1)
        h = torch.cat((self.slots.expand(B, -1, -1), self.embed(features)), 1)
        for _ in range(self.loops):
            h = self.loop(h)
        p = self.out(h[:, :4])
        if self.static:
            p = torch.cat([p[:, :, :1], 0 * p[:, :, 1:]], -1)
        rho = (self.prior + 0.85 * p[:, :, 1]).tanh()
        noise = 0.005 + 0.055 * torch.exp(p[:, :, 2].clamp(-3, 2))
        mix = (self.basis + p[:, :, 3:8]).softmax(-1)
        rel = 1 + 0.85 * p[:, :, 8:16].tanh()
        feat = X[:, None] * rel[:, :, None, :]
        lin = 0.375 * feat @ tr(feat)
        d = diag(lin)
        dist = (d[:, :, :, None] + d[:, :, None, :] - 2 * lin).clamp_min(0)
        u, v = p[:, :, 16:].chunk(2, -1)
        phi = torch.tanh(self.phi(X)[:, None] * (1 + u[:, :, None]) + v[:, :, None])
        neural = phi @ tr(phi) / 12
        c0, c1, c2, c3, c4 = mix[:, :, :, None, None].unbind(2)
        K = c0 + c1 * lin + c2 * lin.square() + c3 * torch.exp(-0.85 * dist) + c4 * neural
        m, S, ll = solve(K, Z, rho, noise)
        # Predictions built from task-conditioned kernels are empirical Bayes, not exact posteriors.
        w = (
            p[:, :, 0]
            + (0 if self.blind else 0.55 * (ll - ll.amax(1, keepdim=True)).clamp_min(-30))
        ).softmax(-1)
        pred, cov = combine(m, S, w)
        donor, reset = old[:, 16 + n :], new[:, n:]
        mass = (w * rho).sum(1, keepdim=True).expand_as(pred)
        disagree = (w[:, :, None] * (pred[:, None] - m).square()).sum(1)
        ref = F.pad(design(cov, a), (0, q.size(1) - a)) if a else torch.zeros_like(pred)
        aux = torch.stack(
            (
                pred,
                donor,
                reset,
                (donor - reset).abs(),
                so[:, 16 + n :],
                sn[:, n:],
                diag(cov),
                disagree,
                mass,
                ref,
                torch.full_like(pred, n / 8.0),
            ),
            -1,
        )
        # Score per-probe expected payoff and probability of useful transfer before reveal.
        risk = self.risk(aux.detach())
        return dict(
            mu=pred,
            cov=cov,
            weights=w,
            rho=rho,
            params=p,
            trust=risk[:, :, 0],
            gain=risk[:, :a, 1],
            design=ref[:, :a],
            donor=donor,
            reset=reset,
            means=m,
        )
