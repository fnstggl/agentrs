"""Positive control for recurrent depth (WS2): a problem in which every further step of thought is needed. Evidence: the links of a random permutation of 16 names, one token per link.
Query: a start and a number of steps k; answer: the name reached after k links. The same cores (core.py) as in the investigator, trained alike, no other help.

If the recurrent cores solve what one pass cannot, "recurrence brings nothing" on the investigator's problems is a finding about those problems and not a defect of the cores.
Measured per k and per number of passes at test time (more passes than in training included); ``still``: the state is frozen after two passes while the count goes on."""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from swm2.investigation import core as C
from swm2.investigation import meta as M

N, Q = 16, 4


class Chain(nn.Module):
    def __init__(self, kind, d=64, blocks=4, depth=8, most=12, low=2):
        super().__init__()
        self.key, self.val, self.start, self.count = nn.Embedding(N, d), nn.Embedding(N, d), nn.Embedding(N, d), nn.Embedding(most + 1, d)
        self.core, self.out = C.Core(kind, d, blocks, depth, low), nn.Linear(d, N)

    def forward(self, p, a, k, **kw):
        """p [B, N] permutation, a [B, Q] starts, k [B, Q] steps -> logits [B, Q, N], states"""
        E = self.key(torch.arange(N))[None] + self.val(p)
        S, states = self.core(self.start(a) + self.count(k), E, torch.ones(p.shape, dtype=torch.bool), **kw)
        return self.out(S), states


def batch(r, B, ks):
    p = np.argsort(r.random((B, N)), 1)
    a, k = r.integers(0, N, (B, Q)), r.choice(ks, (B, Q))
    y, z = a.copy(), a.copy()
    for i in range(max(ks)):
        z = np.take_along_axis(p, z, 1)
        y = np.where(k == i + 1, z, y)
    return tuple(torch.as_tensor(v) for v in (p, a, k, y))


def run(kind, lr=1e-3, seed=0, steps=4000, B=32, depth=8, train=tuple(range(1, 9)), low=2, recipe=False, tag=""):
    """``recipe`` (hrm): gradients through the last 2, later 5 module calls only, growing over the first fifth of training, as upstream trains it."""
    torch.manual_seed(seed)
    net, r, t = Chain(kind, depth=depth, low=low), np.random.default_rng([7, seed]), time.process_time()
    o = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.01, betas=(0.9, 0.95))
    curve = []
    for s in range(steps):
        for g in o.param_groups:
            g["lr"] = lr * min(1, (s + 1) / 200, (steps - s) / (0.4 * steps))
        p, a, k, y = batch(r, B, train)
        l = F.cross_entropy(net(p, a, k, **({"bp": 2 + int(min(1, s / (0.2 * steps)) * 3)} if recipe else {}))[0].flatten(0, 1), y.flatten())
        o.zero_grad(), l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        o.step()
        curve.append(float(l))
        if s % 500 == 499:
            print(kind, lr, seed, s + 1, round(float(np.mean(curve[-200:])), 4), round(time.process_time() - t), "s", flush=True)

    def right(k, **kw):
        q = np.random.default_rng([8, k])
        with torch.no_grad():
            return round(float(np.mean([(net(p, a, c, **kw)[0].argmax(-1) == y).float().mean().item() for p, a, c, y in (batch(q, 256, (k,)) for _ in range(1))])), 4)
    again = kind in ("gated", "hrm")
    out = {"kind": kind, "lr": lr, "seed": seed, "steps": steps, "depth": depth, "low": low, "recipe": recipe, "params": sum(x.numel() for x in net.parameters()), "cpu_s": round(time.process_time() - t, 1), "loss": np.round(np.array(curve).reshape(-1, 100).mean(1), 4).tolist(),
           "exam": {str(d): {k: right(k, depth=d) for k in train} for d in ((1, 2, 4, 8, 16) if again else (depth,))}}
    if again:
        kept = {}

        def still(i, x):
            kept.setdefault("s", x) if i == 1 else None
            return kept["s"] if i > 1 else x
        res = {}
        for k in train:
            q, ok = np.random.default_rng([8, k]), []
            for _ in range(1):
                kept.clear()
                p, a, c, y = batch(q, 256, (k,))
                with torch.no_grad():
                    ok.append((net(p, a, c, tamper=still)[0].argmax(-1) == y).float().mean().item())
            res[k] = round(float(np.mean(ok)), 4)
        out["still"] = res
    print(kind, lr, seed, "exam", out["exam"], out.get("still"), out["cpu_s"], flush=True)
    M.save(f"depth_{kind}{tag}_{lr}_{depth}_{seed}", out)
