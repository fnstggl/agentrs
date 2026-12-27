"""Behavioural gates of the audit (MASTER_DIRECTIVE 25, defects 1-8 and 15-16). They probe a system, not its description: every gate intervenes and looks at what changes.

Each returns {"ok", ..measurements}. ``ok`` False means: a positive claim that needs this property may not be made for this system. The broken versions that every gate must
refuse are in ``tests/swm2/investigation/test_defects.py``; the other defects are caught where records are read (evidence.py), problems are opened (exam.py), runs are continued
(lab.py) and origins are written down (provenance.py)."""
from __future__ import annotations

import copy
import math

import numpy as np
import torch

from . import decide as D
from . import investigator as I
from . import meta as M

LEAST = 0.01                                                                                 # smallest loss difference per problem that counts


def better(a, b):
    """Is a (losses per problem) smaller than b? One-sided 95% bound of the paired difference above LEAST."""
    d = np.asarray(b, float) - np.asarray(a, float)
    lo = float(d.mean() - 1.66 * d.std(ddof=1) / math.sqrt(len(d)))
    return {"ok": lo > LEAST, "gain": round(float(d.mean()), 4), "low": round(lo, 4)}


def _loss(m, ex, n, pub=None, depth=None, steps=0):
    return ex.grade(n, *M.adapt(m, pub or ex.public(n), (steps,), depth)[steps])[0]


def observations(m, ex, n=32):
    """1. The specialist must depend on the rows: with the answers of the learning rows exchanged inside every problem it must become worse."""
    pub, r = ex.public(n), np.random.default_rng(0)
    y = pub["y"].clone()
    for i in range(len(y)):
        y[i] = y[i, torch.as_tensor(r.permutation(n))]
    return better(_loss(m, ex, n), _loss(m, ex, n, dict(pub, y=y)))


def parameters(m, ex, n=32):
    """2. What was learned must matter: the same system with every weight tensor permuted at random must be worse."""
    q, g = copy.deepcopy(m), torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in q.parameters():
            p.copy_(p.flatten()[torch.randperm(p.numel(), generator=g)].reshape(p.shape))
    return better(_loss(m, ex, n), np.nan_to_num(_loss(q, ex, n), nan=9.0))


def passes(m, ex, n=32, few=1, many=None):
    """3. Additional passes must change the state AND the result must be better for it; a claim about recurrent thinking needs both."""
    many = many or m.cfg["depth"]
    pub = ex.public(n)
    with torch.no_grad():
        a, b = m.think(pub, few)[0], m.think(pub, many)[0]
    moved = float((a - b).norm() / (a.norm() + 1e-9))
    r = better(_loss(m, ex, n, depth=many), _loss(m, ex, n, depth=few))
    return {**r, "ok": moved > 1e-3 and r["ok"], "moved": round(moved, 5)}


def _forecasts(m, pub):
    with torch.no_grad():
        P, w, _ = m(pub)
        return torch.exp(I.logp(P, pub["X"], pub, m.K)), w                                  # [B, K, n, C]


def hypotheses(m, ex, n=32):
    """4. Several hypotheses must say different things: mean total variation between the forecasts of the hypotheses of one problem."""
    p, _ = _forecasts(m, ex.public(n))
    K = p.shape[1]
    d = [float((p[:, i] - p[:, j]).abs().sum(-1).mean() / 2) for i in range(K) for j in range(i)]
    return {"ok": bool(d) and float(np.mean(d)) > 0.02, "distance": round(float(np.mean(d)) if d else 0.0, 4)}


def children(m, ex, n=32):
    """8. Different problems must get different children: total variation between the children of two problems on the same inputs."""
    pub = ex.public(n)
    with torch.no_grad():
        P, _, _ = m(pub)
        a = torch.exp(I.logp(P, pub["X"], pub, m.K))
        Q = [torch.roll(p.reshape(len(pub["k"]), m.K, *p.shape[1:]), 1, 0).reshape(p.shape) for p in P]
        b = torch.exp(I.logp(Q, pub["X"], pub, m.K))
    d = float((a - b).abs().sum(-1).mean() / 2)
    return {"ok": d > 0.02, "distance": round(d, 4)}


def severed(m, ex, n=32, export=None):
    """7. A generated specialist must run without its parent: forecasts stay the same to the last bit after every weight of the parent has been overwritten.
    ``export(m, pub)`` -> function(X) -> forecasts."""
    q, pub = copy.deepcopy(m), ex.public(n)

    def plain(q, pub):
        with torch.no_grad():
            P, w, _ = q(pub)
        return lambda X: I.logp(P, X, pub, w.shape[1])
    f = (export or plain)(q, pub)
    a = f(pub["X"]).clone()
    with torch.no_grad():
        for p in q.parameters():
            p.fill_(0.123)
    b = f(pub["X"])
    return {"ok": bool(torch.equal(a, b)), "difference": float((a - b).abs().max())}


def selector(choose, fixed, situations):
    """5. A learned selector must not be the fixed policy under another name: share of situations in which it decides differently, over situations in which decisions exist."""
    a, b = np.concatenate([choose(s) for s in situations]), np.concatenate([fixed(s) for s in situations])
    d = float((a != b).mean())
    return {"ok": d > 0.02, "different": round(d, 4)}


def horizon(net, seed=0, B=400):
    """6. A planner must use its horizon: on problems in which looking one step ahead is a trap it must end better than the exact one-step planner."""
    make = lambda: D.Twins(np.random.default_rng([91, seed]), B, True)
    a, _ = D.play(D.by_policy(net), make(), net)
    b, _ = D.play(D.myopic_exact(net), make(), net)
    return better(a, b)


def cost(reported, counted, fallback_steps=0, reported_steps=None):
    """15, 16. Reported cost must equal what an independent counter saw, rejected candidates and retained fallback training included."""
    ok = reported == counted and (reported_steps is None or reported_steps >= fallback_steps)
    return {"ok": ok, "reported": reported, "counted": counted, "steps": reported_steps, "fallback_steps": fallback_steps}
