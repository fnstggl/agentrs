"""Delayed value in the construction of representations: which intermediate computation will be useful to ANOTHER computation, although it explains nothing by itself?

Setting: a library of stored computations and a problem in which one of them works on the output of another. Trying every pair is exact and expensive (``World.ahead`` without a
scout). A scout scores every inner computation from the learning rows; only the best few are tried with every outer one. The learned scout sees rows of (inner value, one input,
residual), one set for every input, and never the name of a computation. Experience: practice worlds with mechanisms of their own, in which the full search has been done; the
label of an inner computation is what the best outer one gained on INDEPENDENT rows, i.e. its delayed value, not its present one."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn

from . import builder as U
from . import memory as Y
from . import pool as P
from . import sources as S
from . import supervision as SV

D = U.D
PRIMITIVES = [(o, 0, 0) if o in U.UNARY else (o, 0, 1) for o in U.OPS] + [(o, 1, 0) for o in U.OPS if o not in U.UNARY and o not in U.COMM]


def chance(seed=0):
    return lambda w, i, I: S.rng("scout", seed, i, len(I)).random(len(I))


def present(w, i, I):
    """Myopic: what the inner computation gains by itself."""
    P, C = np.tile([i, 0, 0, 0], (len(I), 1)), I
    return w.outcomes(P, C)["loo"]


def screen(w, i, I):
    """Conventional and strong: the best single operation on the inner value and one input."""
    return w.outer(i, I, PRIMITIVES)[0]


def dependence(w, i, I):
    """Conventional: distance correlation of the inner value with the residual (sees any dependence of one variable)."""
    def centre(x):
        d = np.abs(x[..., None] - x[..., None, :])
        return d - d.mean(-1, keepdims=True) - d.mean(-2, keepdims=True) + d.mean((-1, -2), keepdims=True)
    a, b = centre(I[:, :w.n]), centre((w.y - w.p)[i, :w.n])
    return (a * b).sum((1, 2)) / np.sqrt((a ** 2).sum((1, 2)) * (b ** 2).sum() + 1e-12)


def rows(w, i, I):
    return stack(I[:, :w.n], w.Z[i, :D, :w.n], (w.y - w.p)[i, :w.n])


def stack(I, X, e):
    f = np.empty((len(I), D, len(e), 3), np.float32)
    f[..., 0], f[..., 1], f[..., 2] = I[:, None], X[None], e / (e.std() + 1e-9)
    return torch.as_tensor(np.clip(f, -4, 4))


class Scout(nn.Module):
    """Rows of (value, input, residual) -> mean -> one vector per input -> the strongest input -> score. Even in none of its arguments; learned from outcomes only."""

    def __init__(self, d=32, wide=64, kind="mlp"):
        """kind "product": learned functions of each single quantity, multiplied and averaged over the rows (interactions of two and three quantities) instead of one network on all three."""
        super().__init__()
        self.cfg = dict(d=d, wide=wide, kind=kind)
        self.kind = kind
        if kind == "product":
            self.one = nn.ModuleList(nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, d)) for _ in range(3))
            self.pair = nn.Sequential(nn.Linear(4 * d + 1, wide), nn.GELU(), nn.Linear(wide, wide))
            self.out = nn.Sequential(nn.Linear(2 * wide, wide), nn.GELU(), nn.Linear(wide, 1))
            return
        self.row = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.pair = nn.Sequential(nn.Linear(d + 1, wide), nn.GELU(), nn.Linear(wide, wide))
        self.out = nn.Sequential(nn.Linear(2 * wide, wide), nn.GELU(), nn.Linear(wide, 1))

    def forward(self, f):
        n = f.shape[2]
        if self.kind == "product":
            a, b, c = [g(f[..., q:q + 1]) for q, g in enumerate(self.one)]
            a, b, c = [x - x.mean(2, keepdim=True) for x in (a, b, c)]
            x = torch.cat([(a * c).mean(2), (a * b * c).mean(2), (a * b).mean(2), (b * c).mean(2)], -1) * math.sqrt(n)
        else:
            x = self.row(f).mean(2) * math.sqrt(n)                                           # in units of its own sampling noise
        x = self.pair(torch.cat([x, x.new_full((*x.shape[:2], 1), math.log(n / 48))], -1))
        return self.out(torch.cat([x.mean(1), x.amax(1)], -1))[..., 0]


def learned(net):
    def f(w, i, I):
        with torch.no_grad():
            return torch.cat([net(x) for x in rows(w, i, I).split(256)]).numpy()
    return f


def lesson(key, n, kind="nest2", extra=2):
    """One practice problem: (rows, delayed value of every inner computation). ``extra`` mechanisms of the library do not occur in the problem. All mechanisms come from the practice
    half of the stock; no relative of them is ever examined. (Until 2026-12-27 10:10 they came from ``memory.mechanisms``, which knows only 14: bank "a", ledger V19.)"""
    r = S.rng("lesson", *key)
    m = P.pick(0, ("lesson", *key), 2 + extra)
    w = Y.tasks(("lesson", *key), 1, n, m, kind, library=m, noise=float(r.choice([0.1, 0.2, 0.3])))
    I, _ = w.inner(0)
    g, what = w.outer(0, I)
    top = np.argsort(-g)[:64]                                                                # the independent rows decide among those the learner's own error calls good
    v = np.zeros(len(I))
    for c in top:
        k, slot, rest = what[c]
        a = [w.Z[0, q] for q in rest]
        a.insert(slot, I[c])
        o = w.outcomes(np.array([[0, 0, 0, 0]]), U.apply(m[k], a, n)[None])
        v[c] = max(0.0, float(o["gain"][0]))
    return (I[:, :n], w.Z[0, :D, :n], (w.y - w.p)[0, :n]), torch.as_tensor(v, dtype=torch.float32)


def bank(name, count, sizes=(32, 48, 64), start=0):
    """Practice problems computed once and used by every arm: list of ((values, inputs, residual), delayed values). Problems that nobody can solve are left out."""
    out, t0 = [], time.time()
    for q in range(start, start + count):
        if (q - start) % 200 == 0:
            SV.breathe()
        z = S.rng("bank size", name, q)
        (I, X, e), v = lesson(("bank", name, q), int(z.choice(sizes)), extra=int(z.integers(1, 7)))
        if float(v.max()) >= 0.3:
            out.append((I.astype(np.float32), X.astype(np.float32), e.astype(np.float32), v.numpy()))
    return out, {"problems": count, "kept": len(out), "wall_s": round(time.time() - t0)}


def learn(net, steps, lessons, seed=0, group=4, lr=3e-3, temp=0.2, wrong=False, log=None, sample=160, least=0.1):
    """List-wise: the scores of the inner computations of a problem should rank them by delayed value. ``wrong``: values shuffled within the problem."""
    o, hist, t0 = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3), [], time.time()
    order = S.rng("scout order", seed)
    todo = []
    for s in range(steps):
        if log and s % 50 == 0:
            SV.breathe()
        for g in o.param_groups:
            g["lr"] = lr * min(1, (s + 1) / 30) * (1 - (1 - least) * s / steps)
        loss, hit = 0.0, []
        for _ in range(group):
            todo = todo or order.permutation(len(lessons)).tolist()
            k = todo.pop()
            I, X, e, v = lessons[k]
            r = S.rng("scout learns", seed, s, k)
            if wrong:
                v = v[S.rng("wrong", k).permutation(len(v))]                                 # the same wrong lesson every time it is seen
            ix = np.unique(np.r_[np.argsort(-v)[:16], r.permutation(len(v))[:sample]])
            X = X[r.permutation(D)]
            z, t = net(stack(I[ix], X, e)), torch.as_tensor(v[ix])
            loss = loss - (torch.softmax(t / temp, 0) * torch.log_softmax(z, 0)).sum()
            hit.append(float(t[z.detach().topk(8).indices].max() > 0.7 * t.max()))
        o.zero_grad(set_to_none=True)
        (loss / group).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        o.step()
        hist.append((float(loss.detach()) / group, float(np.mean(hit))))
        if log and (s + 1) % log == 0:
            print(f"  scout {s + 1} loss {np.mean([h[0] for h in hist[-log:]]):.3f} found among 8: {np.mean([h[1] for h in hist[-log:]]):.2f} {time.time() - t0:.0f} s", flush=True)
    return {"hist": np.round(np.array(hist)[::max(1, len(hist) // 100)], 3).tolist(), "wall_s": round(time.time() - t0)}
