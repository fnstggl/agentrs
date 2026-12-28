"""Bridge to ordinary sequence learning: one unfamiliar rule, demonstrations (drive and course of an experiment), questions about longer sequences with new starts and drives.

conventional   a small Transformer (causal) or GRU trained from scratch on these demonstrations alone, AdamW, several step sizes, early stopping on held-out demonstrations; its best setting is chosen by held-out error
ours           the practised learner (network, or network with programs) that sees the same demonstrations once
Both get 2, 8, 32 or 128 demonstrations of the same world and answer the judge's questions; multiplications are counted for both. Practice of ours is reported apart: it is paid once for all worlds."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import graph as G
from . import hybrid as H
from . import induce as I
from . import labs as L
from . import lives as V
from .rec import rng, stable_seed


class Seq(nn.Module):
    """Causal: rate of change after step t from everything up to t."""

    def __init__(self, i, o, kind="transformer", d=32, layers=2, T=64):
        super().__init__()
        self.kind, self.d, self.layers = kind, d, layers
        self.inp, self.out = nn.Linear(i, d), nn.Linear(d, o)
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)
        if kind == "gru":
            self.core = nn.GRU(d, d, layers, batch_first=True)
        else:
            self.pos = nn.Parameter(torch.randn(T, d) * 0.02)
            self.qkv = nn.ModuleList([nn.Linear(d, 3 * d) for _ in range(layers)])
            self.ff = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d)) for _ in range(layers)])
            self.na, self.nf = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)]), nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])

    def forward(self, x):
        z = self.inp(x)
        if self.kind == "gru":
            return self.out(self.core(z)[0])
        z = z + self.pos[: x.shape[1]]
        for a, f, n, m in zip(self.qkv, self.ff, self.na, self.nf):
            q, k, v = (s.unflatten(-1, (4, -1)).transpose(1, 2) for s in a(n(z)).chunk(3, -1))
            z = z + F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).flatten(-2)
            z = z + f(m(z))
        return self.out(z)

    def price(self, B, T):
        """Multiplications of a forward pass."""
        d = self.d
        return B * T * (self.inp.in_features * d + d * self.out.out_features + self.layers * ((3 * 2 * d * d + 3 * d) if self.kind == "gru" else (3 * d * d + 2 * T * d + 4 * d * d)))


def demonstrations(w, n, name):
    r, spec, st = rng("demonstrations", name, *w.key), w.spec(), L.fresh_state(w)
    out = []
    for _ in range(n):
        st, ob = L.transition(w, dict(st, spent=0.0), L.sample_action(spec, r))
        out.append(ob)
    return out


def pack(obs, size, C, A):
    T = max(len(o["U"]) for o in obs)
    y, u, m = np.zeros((len(obs), T + 1, C), np.float32), np.zeros((len(obs), T, A), np.float32), np.zeros((len(obs), T), np.float32)
    for i, o in enumerate(obs):
        t = len(o["U"])
        y[i, :t + 1], y[i, t + 1:], u[i, :t], m[i, :t] = o["y"] / size, o["y"][-1] / size, o["U"], 1
    return torch.from_numpy(y), torch.from_numpy(u), torch.from_numpy(m)


def scratch(obs, w, kind, lr, seed=0, steps=1000, bs=32, noise=0.03):
    """Trained on these demonstrations alone. Returns net, held-out error, multiplications."""
    torch.manual_seed(stable_seed("scratch", kind, lr, seed, *w.key) % 2 ** 31)
    size, C, A = np.asarray(w.spec()["size"], float), w.N, w.M
    y, u, m = pack(obs, size, C, A)
    n = len(obs)
    hold = max(1, n // 5) if n > 1 else 0
    tr, va = np.arange(n - hold), np.arange(n - hold, n)
    net = Seq(C + A, C, kind)
    opt, r = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2), np.random.default_rng(seed)
    best, state, cost, since = (np.inf, None, 0.0, 0)
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (s + 1) / 50) * (0.5 * (1 + math.cos(math.pi * s / steps)) * 0.95 + 0.05)
        i = tr[r.integers(0, len(tr), min(bs, max(len(tr), 4)))]
        yy = y[i]
        x = torch.cat([yy[:, :-1] + noise * torch.randn_like(yy[:, :-1]), u[i]], -1)            # disturbed inputs, true targets: otherwise long predictions run away
        d = (yy[:, 1:] - x[..., :C]) / w.dt
        l = (((net(x) - d) ** 2).mean(-1) * m[i]).sum() / m[i].sum()
        opt.zero_grad(), l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        cost += 3 * net.price(len(i), x.shape[1])
        if (s + 1) % 100 == 0:
            with torch.no_grad():
                e = float((((roll(net, y[va, 0], u[va], w.dt) - y[va]) ** 2).mean(-1)[:, 1:] * m[va]).sum() / m[va].sum())
            cost += net.price(len(va), u.shape[1])
            since += 1
            if e < best:
                best, state, since = e, {k: v.clone() for k, v in net.state_dict().items()}, 0
            if since >= 6:
                break
    net.load_state_dict(state)
    with torch.no_grad():
        inside = float((((roll(net, y[tr, 0], u[tr], w.dt) - y[tr]) ** 2).mean(-1)[:, 1:] * m[tr]).sum() / m[tr].sum())
    return net, best, cost, inside


@torch.no_grad()
def roll(net, y0, U, dt):
    """Free-running prediction. Recomputes the prefix every step; the price is counted as if cached."""
    ys = [y0]
    if net.kind == "gru":
        h, y = None, y0
        for t in range(U.shape[1]):
            z, h = net.core(net.inp(torch.cat([y, U[:, t]], -1))[:, None], h)
            y = (y + dt * net.out(z[:, 0])).clamp(-4, 4)
            ys.append(y)
        return torch.stack(ys, 1)
    for t in range(U.shape[1]):
        x = torch.cat([torch.stack(ys, 1), U[:, : t + 1]], -1)
        ys.append((ys[-1] + dt * net(x)[:, -1]).clamp(-4, 4))
    return torch.stack(ys, 1)


def judge(j, P, T_seen=24):
    """Log unexplained share: all questions, and separately the part of the sequences no longer than practised and the part beyond."""
    e = lambda a, b: float(np.log(np.mean([np.mean(np.minimum(((P[i, a:b] - j.truth[i, a:b]) / j.scale) ** 2, 9).mean(0)) for i in range(len(P))]) + 0.01))
    return {"all": round(e(1, P.shape[1]), 4), "length seen": round(e(1, T_seen + 1), 4), "longer": round(e(T_seen + 1, P.shape[1]), 4)}


def study(family, split, first=15000, n=1, sizes=(2, 8, 32, 128), kinds=("transformer", "gru"), lrs=(3e-3, 1e-2), net="E4.basis.s0", library=None):
    torch.set_num_threads(1)
    pr, rows = H.Prior(net), []
    for i in L.usable(split, family, n, first=first)[0]:
        w, j, _ = L.cached(split, family, i)
        size, obs = np.asarray(w.spec()["size"], float), demonstrations(w, max(sizes), "sequence")
        row = {"family": family, "world": i, "still": judge(j, np.repeat(np.asarray(j.y0, float)[:, None], w.T_long + 1, 1)), "by demonstrations": {}}
        for k in sizes:
            q = {}
            for kind in kinds:
                t = time.process_time()
                R_ = [scratch(obs[:k], w, kind, lr) for lr in lrs]
                t = time.process_time() - t
                b = min(range(len(lrs)), key=lambda a: R_[a][1])
                P = roll(R_[b][0], torch.from_numpy((j.y0 / size).astype(np.float32)), torch.from_numpy(j.U.astype(np.float32)), w.dt).numpy() * size
                q[kind] = dict(judge(j, P), seconds=round(t, 2), rate=lrs[b], multiplications=float(sum(x[2] for x in R_)), inside=round(math.log(R_[b][3] + 1e-4), 3))
            if k <= 32:                                                                      # programs: the full weighing of hypotheses grows with every run
                for name, lib in (("ours: network", "none"), ("ours: network and programs", library or "base"), ("ours: network, programs and inventing", library or "base")):
                    t, looked = time.process_time(), 0
                    from .growth import Quiet
                    s = Quiet(pr, V.load_library("none"), seed=0) if lib == "none" else H.learner(pr, V.load_library(lib), seed=0)
                    b = s.begin(w.spec())
                    for o in obs[:k]:
                        b.add(o)
                    s.update(b)
                    for u in range(2 if "inventing" in name else 0):                     # at most two inventions from what is left unexplained, exactly as the integrated learner does it
                        z, m = I.invent(s, b, I.Proposer(True), 100 * i + u, 4000)
                        looked += m
                        a = s.lib.add(z["program"], "invented", used=0.0, seen=0.0) if z else None
                        if a is None:
                            break
                        s.lib.items[a]["trial"] = True
                        s.update(b)
                    P = np.asarray(s.predict(b, j.y0, j.U, w.T_long))
                    q[name] = dict(judge(j, P), seconds=round(time.process_time() - t, 2), multiplications=ours(w, k), candidates=looked, new=[G.show(z["p"]) for z in s.lib.items if z.get("trial")])
            row["by demonstrations"][str(k)] = q
        rows.append(row)
    return {"rows": rows}


def ours(w, k, terms=8, hidden=48):
    """Multiplications of the closed-form belief: features of every pair at every step, one Gram matrix and two solves per channel, then ten questions."""
    C, N = w.N, w.N + w.M
    f, P, n = 9 * hidden + hidden ** 2 + hidden * terms, N * terms + 1, 24 * k
    return float(C * (n * N * f + n * P * P + 2 * P ** 3 / 3) + 10 * w.T_long * C * (N * f + P))
