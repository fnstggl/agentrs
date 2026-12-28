"""How long should a kind be studied? The learner decides by worlds it holds back.

Diagnosis that led here (2026-12-28, development kinds): with a fixed number of steps the space of ``allee`` is undertrained (four times the training: error in new laws from +1.0 to -1.6, same 16 worlds), the space of ``burst`` is overtrained.
A quarter of the earlier worlds is held back. After every round the space is asked what it is for: understand a held-back world from its first experiments and predict the courses of the others. The state that did best is kept.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn

from . import laws as W
from .rec import rng

SEEN = 4


def course(K, E, j, A, seen=SEEN):
    """Understands world j from its first experiments, predicts the others completely -> log of the unexplained share."""
    k = min(seen, E["live"].shape[1] - 1)
    s = W.assign(K, E["y"][j][:k], E["U"][j][:k], E["sig"][j], E["live"][j][:k], E["dt"], A)
    t = [q[int(s.argmax())] for q in A]
    Y, V = W.turn(E["y"][j], E["U"][j], t)
    with torch.no_grad():
        _, c, _ = W.score(K, Y[None, :k], V[None, :k], E["sig"][j][t[0]][None], E["live"][j][None, :k], E["dt"])
        w, a = torch.cat([torch.ones(1), c[0].float()]), 1 - torch.exp(-E["dt"] / K.ltau.exp())
        z, Vk, live = Y[k:, 0], V[k:], E["live"][j][k:]
        m, e, u = torch.zeros(len(z), K.N + K.M, 2), 0.0, 0.0
        for q in range(Vk.shape[1]):
            x = torch.cat([z, Vk[:, q]], -1)
            m = m + a * (x[..., None] - m)
            z = (z + E["dt"] * (K.fields(torch.cat([x, m[..., 0], m[..., 1]], -1)) @ w)).clamp(-20, 20)
            e, u = e + ((z - Y[k:, q + 1]) ** 2 * live[:, q, None]).sum(0), u + ((Y[k:, q + 1] - Y[k:, 0]) ** 2 * live[:, q, None]).sum(0)
        n = live.sum()
        return float(torch.log(torch.clamp(e / (u + n * 4 * E["sig"][j][t[0]] ** 2 + 1e-9), max=9.0).mean() + 0.01))


def learn(D, family, first=None, size=None, R=12, h=64, rounds=20, steps=250, lr=4e-3, seed=0, bs=10, short=100):
    """As ``laws.learn``. Fewer than six worlds: nothing can be held back, short training as before."""
    E = W.worlds(D, family, first, size)
    n = len(E["y"])
    if n < 6:
        K, q = W.learn(D, family, first=first, size=size, R=R, h=h, steps=short, seed=seed)
        return K, dict(q, best=None)
    torch.manual_seed(int(rng("law", family, seed).integers(2 ** 31)))
    A, r = W.orders(E["N"], E["M"]), np.random.default_rng(seed)
    K = W.Kind(E["N"], E["M"], R, h)
    held = sorted(int(q) for q in r.permutation(n)[: n // 4])
    own = [j for j in range(n) if j not in held]
    now, known = [0] * n, [own[0]]
    opt, hist, best, total = torch.optim.AdamW(K.parameters(), lr=lr, weight_decay=1e-3), [], (math.inf, None, -1), rounds * steps
    for g in range(rounds):
        for q in range(steps):
            for p in opt.param_groups:
                p["lr"] = lr * min(1, (g * steps + q + 1) / 30) * (0.5 * (1 + math.cos(math.pi * (g * steps + q) / total)) * 0.97 + 0.03)
            i = r.choice(known, min(bs, len(known)), replace=False)
            T = [W.turn(E["y"][j], E["U"][j], [a[now[j]] for a in A]) for j in i]
            lp = W.score(K, torch.stack([t[0] for t in T]), torch.stack([t[1] for t in T]), torch.stack([E["sig"][j][A[0][now[j]]] for j in i]), E["live"][i], E["dt"])[0]
            loss = -(lp / E["live"][i].sum((1, 2)) / E["N"]).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(K.parameters(), 1.0)
            opt.step()
        v = float(np.mean([course(K, E, j, A) for j in held]))
        hist.append([round(float(loss.detach()), 3), round(v, 3)])
        if v < best[0]:
            best = (v, copy.deepcopy(K.state_dict()), g)
        fit = {}
        for j in own:
            s = W.assign(K, E["y"][j], E["U"][j], E["sig"][j], E["live"][j], E["dt"], A)
            now[j], fit[j] = int(s.argmax()), float(s.max() / E["live"][j].sum())
        known = sorted(sorted(fit, key=fit.get, reverse=True)[: max(2, math.ceil(len(own) * min(1.0, (g + 1) / (rounds * 0.35))))])
    K.load_state_dict(best[1])
    for j in range(n):
        now[j] = int(W.assign(K, E["y"][j], E["U"][j], E["sig"][j], E["live"][j], E["dt"], A).argmax())
    return K, {"loss": [q[0] for q in hist], "held": [q[1] for q in hist], "best": best[2], "roles": now, "worlds": n, "at": E["at"].tolist()}
