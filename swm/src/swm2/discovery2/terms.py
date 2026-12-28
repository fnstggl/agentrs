"""Kinds from few worlds. ``laws.Kind`` learns freely in which directions the laws of a kind vary; from one or two worlds nothing can be learned about that, so a kind met once is hardly recognised the second time.

Here the directions are given by what laws are made of. A law is a sum of functions, one for every pair (channel, influence); another law of the same kind has the same functions with other strengths and other stretches along their
inputs, and only what these cannot say is left to free directions as in ``laws``. How much strengths and stretches usually vary is learned in practice, over all kinds, and handed to a new kind as its starting expectation (``habit``):
that is what earlier kinds say about a kind met for the first time.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from .laws import assign, orders, score, turn, worlds
from .rec import rng

HABIT = {"strength": (-0.9, 0.5), "stretch": (-0.7, 0.5), "free": (-2.0, 1.0)}                # log size of the variation: expectation, spread (starting values by hand; replaced by ``habit`` of practice)
STRETCH = 1.3


class Terms(nn.Module):
    """Same interface as ``laws.Kind``."""

    def __init__(self, N, M, R=4, h=16, free=48):
        super().__init__()
        V = N + M
        self.N, self.M, self.free, self.h, self.R = N, M, R, h, 2 * N * V + R
        self.a, self.b, self.c = (nn.Parameter(torch.randn(N, V, i, o) / math.sqrt(i) * g) for i, o, g in ((7, h, 1.0), (h, h, 1.0), (h, 1, 0.3)))
        self.lin = nn.Parameter(0.1 * torch.randn(N, V, 6, 1))
        self.net = nn.Sequential(nn.Linear(3 * V, free), nn.SiLU(), nn.Linear(free, free), nn.SiLU(), nn.Linear(free, N * (R + 1)))
        self.strength, self.stretch, self.loose = nn.Parameter(torch.full((N, V), HABIT["strength"][0])), nn.Parameter(torch.full((N, V), HABIT["stretch"][0])), nn.Parameter(torch.full((R + 1,), HABIT["free"][0]))
        self.ltau, self.logs = nn.Parameter(torch.tensor([math.log(0.5), math.log(2.0)])), nn.Parameter(torch.full((N,), -3.0))
        own = torch.zeros(N, V)
        own[torch.arange(N), torch.arange(N)] = 1
        self.register_buffer("own", own)

    def terms(self, x):
        """x [B,3V] -> [B,N,V]: what influence v does to channel i, given i's own state."""
        V = self.N + self.M
        z = x.unflatten(-1, (3, V)).transpose(-1, -2)                                         # [B,V,3]
        i, v = z[:, : self.N, None].expand(-1, -1, V, -1), z[:, None].expand(-1, self.N, -1, -1)
        q = torch.cat([i, v * (1 - self.own)[None, ..., None]], -1)
        f = lambda q: torch.einsum("bnvi,nvio->bnvo", torch.cat([q, torch.ones_like(q[..., :1])], -1), self.a)
        g = lambda q: (torch.einsum("bnvi,nvio->bnvo", torch.tanh(torch.einsum("bnvi,nvio->bnvo", torch.tanh(f(q)), self.b)), self.c) + torch.einsum("bnvi,nvio->bnvo", q, self.lin))[..., 0]
        return g(q), g(STRETCH * q)

    def fields(self, x):
        flat = x.reshape(-1, x.shape[-1])
        F, G = self.terms(flat)
        L = (self.net(flat)).unflatten(-1, (self.N, self.free + 1)) * torch.exp(self.loose)
        e = torch.eye(self.N)[None, :, :, None]
        A = (e * (F * torch.exp(self.strength))[:, None]).flatten(2)                          # [B,N,N*V]
        B = (e * ((G - F) * torch.exp(self.stretch))[:, None]).flatten(2)
        return torch.cat([(F.sum(-1) + L[..., 0])[..., None], A, B, L[..., 1:]], -1).unflatten(0, x.shape[:-1])

    def surprise(self, habit):
        """Minus log probability of the sizes of variation under what is usual."""
        return sum((((p - habit[k][0]) / habit[k][1]) ** 2).sum() / 2 for k, p in (("strength", self.strength), ("stretch", self.stretch), ("free", self.loose)))


def learn(D, family, first=None, size=None, R=4, h=16, free=48, rounds=14, steps=60, lr=6e-3, seed=0, bs=10, habit=None, decay=1e-3):
    """As ``laws.learn``, with the expectation about variation."""
    torch.manual_seed(int(rng("terms", family, seed).integers(2 ** 31)))
    E = worlds(D, family, first, size)
    n, A, r, habit = len(E["y"]), orders(E["N"], E["M"]), np.random.default_rng(seed), habit or HABIT
    K = Terms(E["N"], E["M"], R, h, free)
    with torch.no_grad():
        for k, p in (("strength", K.strength), ("stretch", K.stretch), ("free", K.loose)):
            p.fill_(habit[k][0])
    now, known, hist, total = [0] * n, [0], [], rounds * steps
    opt = torch.optim.AdamW(K.parameters(), lr=lr, weight_decay=decay)
    numbers = float(E["live"].sum()) * E["N"]                                                # all measured numbers of the kind: the expectation counts once against all of them
    for g in range(rounds):
        for q in range(steps):
            for p in opt.param_groups:
                p["lr"] = lr * min(1, (g * steps + q + 1) / 30) * (0.5 * (1 + math.cos(math.pi * (g * steps + q) / total)) * 0.97 + 0.03)
            i = r.choice(known, min(bs, len(known)), replace=False)
            T = [turn(E["y"][j], E["U"][j], [a[now[j]] for a in A]) for j in i]
            lp = score(K, torch.stack([t[0] for t in T]), torch.stack([t[1] for t in T]), torch.stack([E["sig"][j][A[0][now[j]]] for j in i]), E["live"][i], E["dt"])[0]
            loss = -(lp / E["live"][i].sum((1, 2)) / E["N"]).mean() + K.surprise(habit) / numbers
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(K.parameters(), 1.0)
            opt.step()
        hist.append(float(loss.detach()))
        if g < rounds - 1:
            best = []
            for j in range(n):
                s = assign(K, E["y"][j], E["U"][j], E["sig"][j], E["live"][j], E["dt"], A)
                now[j] = int(s.argmax())
                best.append(float(s.max() / E["live"][j].sum()))
            known = sorted(int(q) for q in np.argsort(best)[::-1][: max(2, math.ceil(n * min(1.0, (g + 1) / (rounds * 0.5))))])
    return K, {"loss": hist, "roles": now, "worlds": n, "at": E["at"].tolist()}
