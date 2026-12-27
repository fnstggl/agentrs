"""A memory of mechanisms: every kind of world met in practice becomes a small space of whole laws.

Why. A learner that is told the kind of a mechanism understands a new law of it after one experiment (``known``, E17). The practised learner has seen 60 worlds of each kind and gains almost nothing from that: its functions describe pairs of
channels and are shared by all kinds, its numbers say how smooth the world is. Nothing in it can hold "in worlds like this one, the first channel eats the second".

Belief about a kind:    dz/dt = g_0(z, u, m) + sum_l c_l g_l(z, u, m),   c ~ N(0, 1),   noise per channel
    z channels in units of their range, u actuators, m two fading memories of everything (time constants learned per kind). The g are vector fields over all channels at once: one coefficient moves the whole law, so what is seen in one
    channel says something about the others. A law with few open numbers is described by few coefficients and therefore understood from few experiments.
Learning a kind:        the g, the time constants and the noise are chosen so that the evidence of all its practice worlds is as probable as possible, coefficients integrated out exactly (hierarchical Bayes). Only the learner's own
    observations are used, no answers to questions.
Roles:                  channels and actuators come in a new order and with new signs in every world. The assignment is a hidden variable: for every world all assignments are tried and the most probable one is kept, in practice (expectation
    maximisation) as well as in a new world.
Recognition:            in a new world every known kind with the right number of channels competes, by the probability of the evidence, with the general belief that knows no kinds.
"""
from __future__ import annotations

import itertools
import math
import pickle

import numpy as np
import torch
import torch.nn as nn

from .rec import art, rng


def orders(N, M):
    """All assignments: (order of channels [A,N], order of actuators [A,M], signs [A,M])."""
    P, Q, S = list(itertools.permutations(range(N))), list(itertools.permutations(range(M))), list(itertools.product((1.0, -1.0), repeat=M))
    A = [(p, q, s) for p in P for q in Q for s in S]
    return torch.tensor([a[0] for a in A]), torch.tensor([a[1] for a in A]), torch.tensor([a[2] for a in A])


class Kind(nn.Module):
    def __init__(self, N, M, R=8, h=48):
        super().__init__()
        self.N, self.M, self.R = N, M, R
        V = N + M
        self.net = nn.Sequential(nn.Linear(3 * V, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, N * (R + 1)))
        self.lin = nn.Linear(3 * V, N * (R + 1), bias=False)
        nn.init.normal_(self.lin.weight, std=0.1)
        self.ltau, self.logs = nn.Parameter(torch.tensor([math.log(0.5), math.log(2.0)])), nn.Parameter(torch.full((N,), -3.0))

    def fields(self, x):
        """x [...,3V] -> [...,N,R+1]"""
        return (self.net(x) + self.lin(x)).unflatten(-1, (self.N, self.R + 1))


def traces(y, U, dt, tau):
    """y [B,T,N], U [B,T,M] before every step -> inputs [B,T,3V]: state, actuators and their two fading memories (rule of ``nets``: the memory follows after the step)."""
    x = torch.cat([y, U], -1)
    a = 1 - torch.exp(-dt / tau)
    m, out = x.new_zeros(x.shape[0], x.shape[2], 2), []
    for t in range(x.shape[1]):
        m = m + a * (x[:, t][..., None] - m)
        out.append(torch.cat([x[:, t], m[..., 0], m[..., 1]], -1))
    return torch.stack(out, 1)


def turn(y, U, a):
    """Sees a world in another assignment. a = (order [N], order [M], sign [M])."""
    return y[..., a[0]], U[..., a[1]] * a[2]


def evidence(X, r, w):
    """Bayesian linear regression with prior N(0,1). X [...,n,R], r [...,n], w weights (0 = missing). -> log probability, posterior mean, precision."""
    XT = (X * w[..., None]).transpose(-1, -2)
    P = XT @ X + torch.eye(X.shape[-1], dtype=X.dtype)
    g = (XT @ r[..., None])[..., 0]
    L = torch.linalg.cholesky(P)
    c = torch.cholesky_solve(g[..., None], L)[..., 0]
    live = w > 0
    lp = -0.5 * ((r ** 2 * w).sum(-1) - (g * c).sum(-1)) - torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1) + 0.5 * torch.where(live, torch.log(w.clamp(min=1e-30)), torch.zeros_like(w)).sum(-1)
    return lp, c, L


def score(K, y, U, sig, live, dt, soft=False):
    """Log probability of the evidence of worlds that are already turned. y [W,k,T+1,N], U [W,k,T,M], sig [W,N], live [W,k,T]."""
    W, k, T = live.shape
    x = traces(y[:, :, :-1].flatten(0, 1), U.flatten(0, 1), dt, K.ltau.exp())
    F = K.fields(x).unflatten(0, (W, k))                                                      # [W,k,T,N,R+1]
    r = (y[:, :, 1:] - y[:, :, :-1]) / dt - F[..., 0]
    s2 = torch.exp(K.logs) + 2 * (sig / dt) ** 2                                              # [W,N]
    w = live[..., None] / s2[:, None, None]
    return evidence(F[..., 1:].flatten(1, 3).double(), r.flatten(1, 3).double(), w.expand_as(r).flatten(1, 3).double())


def assign(K, y, U, sig, live, dt, A, chunk=256):
    """Log probability under every assignment, one world. y [k,T+1,N] ..."""
    out = []
    with torch.no_grad():
        for i in range(0, len(A[0]), chunk):
            a = [q[i:i + chunk] for q in A]
            n = len(a[0])
            Y = torch.stack([y[..., p] for p in a[0]])
            V = torch.stack([U[..., p] * s for p, s in zip(a[1], a[2])])
            out.append(score(K, Y, V, torch.stack([sig[p] for p in a[0]]), live[None].expand(n, *live.shape), dt)[0])
    return torch.cat(out)


def sizes(D, least=8):
    """[(kind, channels, actuators)]: a kind whose worlds come in several sizes gives one space per size."""
    from collections import Counter
    c = Counter((str(f), int(n), int(m)) for f, n, m in zip(D["family"], D["N"], D["M"]))
    return sorted(k for k, v in c.items() if v >= least)


def worlds(D, family, first=None, size=None):
    """Own observations of the practice worlds of a kind, in units of the range."""
    at = np.where(D["family"] == family)[0]
    N, M = size or (int(D["N"][at[0]]), int(D["M"][at[0]]))
    at = at[(D["N"][at] == N) & (D["M"][at] == M)][:first]
    t = lambda q: torch.tensor(np.asarray(q), dtype=torch.float32)
    y, U, n = t(D["y"][at][..., :N]), t(D["U"][at][..., :M]), torch.tensor(D["n"][at])
    return {"y": y, "U": U, "sig": t(D["sig"][at][:, 0, :N]), "live": (torch.arange(U.shape[2])[None, None] < n[..., None]).float(), "dt": float(D["dt"][at[0]]), "N": N, "M": M, "at": at}


def learn(D, family, first=None, size=None, R=8, h=48, rounds=14, steps=60, lr=4e-3, seed=0, told=None, bs=10):
    """A kind from its practice worlds. told: assignments from outside [worlds] (control: how much is lost by finding the roles oneself)."""
    torch.manual_seed(int(rng("law", family, seed).integers(2 ** 31)))
    E = worlds(D, family, first, size)
    n, A, r = len(E["y"]), orders(E["N"], E["M"]), np.random.default_rng(seed)
    K = Kind(E["N"], E["M"], R, h)
    now = [0] * n if told is None else list(told)
    known = [0] if told is None else list(range(n))                                          # start from one world, take in the others in order of how well they fit
    opt, hist = torch.optim.AdamW(K.parameters(), lr=lr, weight_decay=1e-3), []
    total = rounds * steps
    for g in range(rounds):
        for q in range(steps):
            for p in opt.param_groups:
                p["lr"] = lr * min(1, (g * steps + q + 1) / 30) * (0.5 * (1 + math.cos(math.pi * (g * steps + q) / total)) * 0.97 + 0.03)
            i = r.choice(known, min(bs, len(known)), replace=False)
            T = [turn(E["y"][j], E["U"][j], [a[now[j]] for a in A]) for j in i]
            lp = score(K, torch.stack([t[0] for t in T]), torch.stack([t[1] for t in T]), torch.stack([E["sig"][j][A[0][now[j]]] for j in i]), E["live"][i], E["dt"])[0]
            loss = -(lp / E["live"][i].sum((1, 2)) / E["N"]).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(K.parameters(), 1.0)
            opt.step()
        hist.append(float(loss.detach()))
        if told is None and g < rounds - 1:
            best = []
            for j in range(n):
                s = assign(K, E["y"][j], E["U"][j], E["sig"][j], E["live"][j], E["dt"], A)
                now[j] = int(s.argmax())
                best.append(float(s.max() / E["live"][j].sum()))
            known = list(np.argsort(best)[::-1][: max(2, math.ceil(n * min(1.0, (g + 1) / (rounds * 0.5))))])
            known = sorted(int(q) for q in known)
    return K, {"loss": hist, "roles": now, "worlds": n, "at": E["at"].tolist()}


def pad(obs, spec):
    """Observations of a laboratory in the form of ``worlds``."""
    T, sc = max(o["T"] for o in obs), spec["size"]
    y, U, live = np.zeros((len(obs), T + 1, spec["N"])), np.zeros((len(obs), T, spec["M"])), np.zeros((len(obs), T))
    for i, o in enumerate(obs):
        y[i, : o["T"] + 1], y[i, o["T"] + 1:], U[i, : o["T"]], live[i, : o["T"]] = o["y"] / sc, o["y"][-1] / sc, o["U"], 1
    t = lambda q: torch.tensor(q, dtype=torch.float32)
    return t(y), t(U), t(np.asarray(obs[0]["sigma"]) / sc), t(live)


def fit(K, obs, spec, top=1):
    """The kind in a new world: log probability over all assignments, and the belief under the best ones."""
    y, U, sig, live = pad(obs, spec)
    A = orders(K.N, K.M)
    s = assign(K, y, U, sig, live, spec["dt"], A)
    out = []
    for a in torch.argsort(s, descending=True)[:top]:
        t = [q[a] for q in A]
        Y, V = turn(y, U, t)
        with torch.no_grad():
            _, c, C = score(K, Y[None], V[None], sig[t[0]][None], live[None], spec["dt"])
        out.append((float(s[a]), t, c[0].float(), C[0].float()))
    return float(torch.logsumexp(s, 0)) - math.log(len(s)), out


def predict(K, belief, spec, y0, U, T):
    """Course of the most probable law."""
    _, t, c, _ = belief
    sc = torch.tensor(np.asarray(spec["size"]), dtype=torch.float32)
    z, V = turn(torch.tensor(np.asarray(y0), dtype=torch.float32) / sc, torch.tensor(np.asarray(U), dtype=torch.float32), t)
    a, m, out = 1 - torch.exp(-spec["dt"] / K.ltau.exp()), torch.zeros(len(z), K.N + K.M, 2), [z]
    w = torch.cat([torch.ones(1), c])
    with torch.no_grad():
        for q in range(T):
            x = torch.cat([z, V[:, q]], -1)
            m = m + a * (x[..., None] - m)
            z = (z + spec["dt"] * (K.fields(torch.cat([x, m[..., 0], m[..., 1]], -1)) @ w)).clamp(-20, 20)
            out.append(z)
    Y = torch.stack(out, 1)
    back = torch.argsort(t[0])
    return (Y[..., back] * sc).numpy().astype(float)
