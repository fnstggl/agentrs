"""Many researchers, and many editors of researchers, side by side. Same computations as nested.py (tests: equal results), one pass through torch for all of them.

A flock is C researchers of one width as a matrix [C, numbers]. All see the same problems (paired by construction); every one has rows of its own, so nothing passes between
them. The editor may differ from row to row: this is how frozen, live, renamed and fixed editors of the frozen-ancestor experiment edit identical recipients at once."""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch

from . import nested as N
from . import sources as S


class Many:
    """C researchers as one callable: the first rows belong to the first researcher, and so on. ``W``: weights [C, ...] in the order of ``parameters()``."""

    def __init__(self, W, like):
        self.W, self.C, self.nf, self.base = W, W[0].shape[0], like.nf, like.base

    @classmethod
    def of(cls, whos):
        return cls(N.of(whos[0]).split(torch.cat([N.pack(w) for w in whos])), whos[0])

    def __call__(self, f, h=None):
        ew, eb, ih, hh, bi, bh, ow, ob = self.W
        B, n = f.shape[:2]
        C, b, w = self.C, B // self.C, ew.shape[1]
        f = f[..., :self.nf] if f.shape[-1] >= self.nf else torch.cat([f, f.new_zeros(B, n, self.nf - f.shape[-1])], -1)
        e = torch.tanh(f.reshape(C, b * n, -1) @ ew.mT + eb[:, None]).reshape(B, n, w)
        x = torch.cat([e, e.mean(1, keepdim=True).expand_as(e)], -1).reshape(C, b * n, 2 * w)
        h = x.new_zeros(C, b * n, w) if h is None else h.reshape(C, b * n, w)
        i, k = x @ ih.mT + bi[:, None], h @ hh.mT + bh[:, None]                                # the gated recurrent cell of torch, written out (tested equal)
        r, z = torch.sigmoid(i[..., :w] + k[..., :w]), torch.sigmoid(i[..., w:2 * w] + k[..., w:2 * w])
        c = torch.tanh(i[..., 2 * w:] + r * k[..., 2 * w:])
        h = c + z * (h - c)
        o = (h @ ow.mT + ob[:, None]).reshape(B, n, -1)
        return N.R.hold(self.base + o, -1.25, 1.25), h.reshape(B * n, w)


class Rules:
    """Fixed rules, one per row (or per group of rows)."""

    def __init__(self, Z):
        self.Z = torch.stack([torch.as_tensor(z, dtype=torch.float32) for z in Z])

    def __call__(self, f, h=None):
        b = f.shape[0] // len(self.Z)
        return self.Z.repeat_interleave(b, 0)[:, None].expand(*f.shape[:2], -1), h


def tile(t, C):
    """The same target problems for each of C researchers."""
    q = copy.copy(t)
    r = lambda x: x.repeat(C, *[1] * (x.dim() - 1)) if torch.is_tensor(x) else x
    q.ep = {k: r(v) for k, v in t.ep.items()}
    q.mask, q.wsc, q.B = r(t.mask), r(t.wsc), t.B * C
    q.rows, q.ar = t.rows.repeat(1, C, 1), torch.arange(q.B)[:, None]
    q.init = lambda which=0: r(t.init(which))
    return q


def study(who, t, C, J=2, graph=False, **how):
    """Independent loss relative to the start per researcher [C]: each investigates and trains fresh networks on the same problems."""
    return each(who, t, C, J, graph, **how).mean(1)


def each(who, t, C, J=2, graph=False, **how):
    """Per researcher and problem [C, problems]."""
    return N.research(who, tile(t, C), J, N.share(t, J), graph, each=True, **how).reshape(C, -1)


class Flock:
    """C researchers in training, the interface of ``nested.Pupil``. ``deep``: share of steps in which they practise on improving ``m`` researchers from ``pool`` at once
    for ``span`` steps (+ one trial)."""

    def __init__(self, whos, stream, T, deep=0.0, pool=(), b=8, m=2, span=16, how=None, judges=2, J=2):
        self.like, self.start, self.layout = whos[0], torch.cat([N.pack(w) for w in whos]), N.of(whos[0])
        self.stream, self.T, self.B, self.deep, self.pool, self.b, self.m, self.span, self.how, self.judges, self.J = stream, T, len(whos), deep, pool, b, m, span, how or {}, judges, J

    def init(self, which=0):
        return self.start.clone()

    def value(self, P, key):
        who = Many(self.layout.split(P), self.like)
        if self.deep and S.rng("deep", *key).random() < self.deep:
            r = S.rng("deep pupil", *key)
            g = self.pool[int(r.integers(len(self.pool)))]                                    # a group of recipients of one width
            q = [g[int(i)] for i in r.permutation(len(g))[:self.m]]
            sub = Flock(q * self.B, ("sub", *key), self.span, b=self.b, how=self.how, J=self.J)
            return N.research(who, sub, J=1, T=self.span, each=True).reshape(self.B, -1).mean(1)
        return study(who, N.Targets(key, self.b), self.B, self.J, True, **self.how)

    def grad(self, P, t, graph, which=0):
        q = P.detach().requires_grad_(True)
        l = self.value(q, (*self.stream, which, t))
        g = torch.autograd.grad(l.sum(), q)[0]
        n = g.norm(dim=1, keepdim=True)
        ok = torch.isfinite(n)
        return l.detach(), torch.where(ok, torch.nan_to_num(g) * (1 / (n + 1e-12)).clamp(max=1), torch.zeros_like(g))

    def judge(self, P):
        with torch.no_grad() if not P.requires_grad else torch.enable_grad():
            return torch.stack([self.value(P, ("judge", *self.stream, j)) for j in range(self.judges)]).mean(0)


def back(like, P):
    """Rows of a matrix -> researchers."""
    out = []
    for p in P:
        m = N.clone(like)
        out.append(N.unpack(m, p[None]))
    return out


def modify(editor, recipients, stream, M, J=1, memory=None, **kw):
    """Edits of all ``recipients`` (one width) at once on one practice stream. ``editor``: Many (its researchers take equal shares of the rows) or Rules. An editor that
    experiments pays out of the ``M`` steps. Returns (descendants, state of the editors, record)."""
    t0, tr = time.process_time(), Flock(recipients, stream, M, **kw)
    h, T = memory, M
    with torch.no_grad():
        if isinstance(editor, Many) and J:
            h, _ = N.investigate(editor, tr, J, False, h=h)
            T = M - J * N.CHUNK
        P, h, rec = N.drive(editor, tr, tr.init(1), T, h, False, 1, False)
    new = back(recipients[0], P)
    return new, h, {"loss": np.round(rec["loss"].numpy(), 4).tolist(), "steps": T + (M - T), "cpu_s": round(time.process_time() - t0, 1), "identity": [N.digest(a) == N.digest(b) for a, b in zip(new, recipients)]}


@torch.no_grad()
def measure(ev, whos, J=2, sets=("unseen", "near"), **how):
    """IndependentEvaluator.measure for many researchers of one width, or many fixed rules, at once -> list of {set: [losses]}."""
    who, C = (Rules([w.rule for w in whos]), len(whos)) if isinstance(whos[0], N.Fixed) else (Many.of(whos), len(whos))
    J = 0 if isinstance(who, Rules) else J
    out = {k: torch.stack([torch.stack([ev.score(r, t) for r in each(who, t, C, J, **how)]) for t in {"unseen": ev.new, "near": ev.near}[k]], 1) for k in sets}
    return [{k: [round(float(x), 5) for x in out[k][i]] for k in sets} for i in range(C)]
