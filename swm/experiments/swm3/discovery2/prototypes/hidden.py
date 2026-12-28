"""Kinds with a past of their own: spaces of whole laws (``laws``) whose memory is learned.

``laws.Kind`` remembers through two fading averages of everything it sees. That cannot hold a latch, count a delay or notice that a threshold was crossed. Here the kind learns what to remember: a small recurrent cell reads channels and actuators
step by step, its state is what the vector fields may depend on besides the present. The cell belongs to the kind and is the same in all its worlds; what differs between worlds stays a linear combination of fields, so the belief about a new
world is still exact Bayesian regression and still takes milliseconds. Learning the kind goes through time.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from swm2.discovery2 import laws as W
from swm2.discovery2.rec import rng


class Kind(nn.Module):
    def __init__(self, N, M, R=12, h=64, H=12):
        super().__init__()
        self.N, self.M, self.R, self.H = N, M, R, H
        V = N + M
        self.ltau = nn.Parameter(torch.tensor([math.log(0.5), math.log(2.0)]))
        self.cell = nn.GRUCell(V, H)
        self.net = nn.Sequential(nn.Linear(3 * V + H, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, N * (R + 1)))
        self.lin = nn.Linear(3 * V, N * (R + 1), bias=False)
        nn.init.normal_(self.lin.weight, std=0.1)
        self.logs = nn.Parameter(torch.full((N,), -3.0))

    def start(self, B):
        return torch.zeros(B, self.N + self.M, 2), torch.zeros(B, self.H)

    def step(self, x, m, s, dt):
        """x [B,V] what is seen now, memories before -> memories after, including now."""
        a = 1 - torch.exp(-dt / self.ltau.exp())
        return m + a * (x[..., None] - m), self.cell(x, s)

    def fields(self, x, m, s):
        v = torch.cat([x, m[..., 0], m[..., 1]], -1)
        return (self.net(torch.cat([v, s], -1)) + self.lin(v)).unflatten(-1, (self.N, self.R + 1))


def score(K, y, U, sig, live, dt):
    """As ``laws.score``."""
    B, k, T = live.shape
    X = torch.cat([y[:, :, :-1], U], -1).flatten(0, 1)
    m, s = K.start(len(X))
    A, C = [], []
    for t in range(T):
        m, s = K.step(X[:, t], m, s, dt)
        A.append(m), C.append(s)
    F = K.fields(X, torch.stack(A, 1), torch.stack(C, 1)).unflatten(0, (B, k))
    r = (y[:, :, 1:] - y[:, :, :-1]) / dt - F[..., 0]
    w = live[..., None] / (torch.exp(K.logs) + 2 * (sig / dt) ** 2)[:, None, None]
    return W.evidence(F[..., 1:].flatten(1, 3).double(), r.flatten(1, 3).double(), w.expand_as(r).flatten(1, 3).double())


def assign(K, y, U, sig, live, dt, A, chunk=192):
    out = []
    with torch.no_grad():
        for i in range(0, len(A[0]), chunk):
            a = [q[i:i + chunk] for q in A]
            n = len(a[0])
            out.append(score(K, torch.stack([y[..., p] for p in a[0]]), torch.stack([U[..., p] * s for p, s in zip(a[1], a[2])]), torch.stack([sig[p] for p in a[0]]), live[None].expand(n, *live.shape), dt)[0])
    return torch.cat(out)


def roll(K, z, V, w, dt, limit=20.0):
    """Free-running course [B,T+1,N] of the law with coefficients w [R+1]."""
    m, s = K.start(len(z))
    out = [z]
    for t in range(V.shape[1]):
        x = torch.cat([z, V[:, t]], -1)
        m, s = K.step(x, m, s, dt)
        z = (z + dt * (K.fields(x, m, s) @ w)).clamp(-limit, limit)
        out.append(z)
    return torch.stack(out, 1)


def learn(D, family, first=None, size=None, R=12, h=64, H=12, rounds=14, steps=100, lr=4e-3, seed=0, bs=10, course=0.0):
    """As ``laws.learn``. course: weight of the error of whole free-running courses, coefficients from the evidence of the same world (gradients go through time and through the belief)."""
    torch.manual_seed(int(rng("hidden", family, seed).integers(2 ** 31)))
    E = W.worlds(D, family, first, size)
    n, A, r = len(E["y"]), W.orders(E["N"], E["M"]), np.random.default_rng(seed)
    K = Kind(E["N"], E["M"], R, h, H)
    now, known, hist, total = [0] * n, [0], [], rounds * steps
    opt = torch.optim.AdamW(K.parameters(), lr=lr, weight_decay=1e-3)
    for g in range(rounds):
        for q in range(steps):
            for p in opt.param_groups:
                p["lr"] = lr * min(1, (g * steps + q + 1) / 30) * (0.5 * (1 + math.cos(math.pi * (g * steps + q) / total)) * 0.97 + 0.03)
            i = r.choice(known, min(bs, len(known)), replace=False)
            T = [W.turn(E["y"][j], E["U"][j], [a[now[j]] for a in A]) for j in i]
            Y, V, S = torch.stack([t[0] for t in T]), torch.stack([t[1] for t in T]), torch.stack([E["sig"][j][A[0][now[j]]] for j in i])
            lp, c, _ = score(K, Y, V, S, E["live"][i], E["dt"])
            loss = -(lp / E["live"][i].sum((1, 2)) / E["N"]).mean()
            if course and g >= rounds // 3:
                j = int(r.integers(len(i)))
                P = roll(K, Y[j, :, 0], V[j], torch.cat([torch.ones(1), c[j].float()]), E["dt"], 4.0)
                L = E["live"][i[j]][..., None]
                e = (((P[:, 1:] - Y[j, :, 1:]) ** 2) * L).sum((0, 1)) / (((Y[j, :, 1:] - Y[j, :, :1]) ** 2 * L).sum((0, 1)) + 4 * L.sum() * S[j] ** 2 + 1e-6)
                loss = loss + course * torch.log(e.mean() + 0.02)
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


def fit(K, obs, spec):
    y, U, sig, live = W.pad(obs, spec)
    A = W.orders(K.N, K.M)
    s = assign(K, y, U, sig, live, spec["dt"], A)
    t = [q[int(s.argmax())] for q in A]
    Y, V = W.turn(y, U, t)
    with torch.no_grad():
        _, c, C = score(K, Y[None], V[None], sig[t[0]][None], live[None], spec["dt"])
    return float(torch.logsumexp(s, 0)) - math.log(len(s)), (float(s.max()), t, c[0].float(), C[0].float())


def predict(K, belief, spec, y0, U, T):
    _, t, c, _ = belief
    sc = torch.tensor(np.asarray(spec["size"]), dtype=torch.float32)
    z, V = W.turn(torch.tensor(np.asarray(y0), dtype=torch.float32) / sc, torch.tensor(np.asarray(U), dtype=torch.float32), t)
    with torch.no_grad():
        Y = roll(K, z, V[:, :T], torch.cat([torch.ones(1), c]), spec["dt"])
    return (Y[..., torch.argsort(t[0])] * sc).numpy().astype(float)
