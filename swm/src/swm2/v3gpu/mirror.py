"""The researcher as its own problem. Which unpaid child will do well? is asked in the format of every other problem: 8 positions of 16 numbers, four classes, labelled rows. What answers it is a graph of the same language, found
by the same research loop, and it then sits inside that loop and decides which children are trained (``lab.guided``). So the same machine can change the part of itself that proposes the next change.

Rows are made from public numbers alone: held scores of trained graphs, their computations, the child's computation. Labels: how the child's held score ranked among the children of its pool. Private losses are not used."""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from . import graph as G
from . import keyed as KE
from . import learn as LE

BINS = (0.08, 0.25, 0.55)                                                                    # best 8% of a pool: class 3; to 25%: 2; to 55%: 1; the rest: 0
WORTH = (0.0, 0.1, 0.4, 1.0)
GROUP = dict(end=0, lin=0, flat=1, pos=2, const=2, add=3, mul=4, max2=5, relu=6, tanh=6, sig=6, abs=7, sin=7, norm=8, mean=9, top=10, shift=11, now=12, match=13, read=13, flip=13, recall=14, pick=15)
_G = torch.tensor([GROUP[n] for n in G.NAMES])


def look(g, flops):
    """What a graph is made of: [M, 16] counts of operations that matter; [M, 8] nodes, live nodes, rounds (4), log operations, carried"""
    live = G.alive(g)
    h = torch.zeros(len(g), 16, device=g.op.device).scatter_add(1, _G.to(g.op.device)[g.op], live.float())
    r = torch.searchsorted(G.fixed("rounds", g.op.device), g.rounds)
    n = (g.op > 0).sum(1).float()
    s = torch.stack([n / G.N, live.sum(1).float() / G.N, *torch.nn.functional.one_hot(r, 4).float().unbind(1), (torch.log10(flops.float().clamp(min=1)) - 3.5), ((g.nv >= G.REG) | (g.ns >= G.REG)).float() * (g.rounds > 1)], 1)
    return h, s


def rows(held, on, hist, size, gain, child, csize, parent, place, k):
    """held, on [B, N], hist [B, N, 16], size [B, N, 8], gain [B, N] over the own parent (0: none) of everything trained; child [B, m, 16], csize [B, m, 8], parent, place [B, m]; k [B] -> X [B, m, 8, 16]"""
    B, m = parent.shape
    big = 1e9
    h = held.float()
    best = h.masked_fill(~on, -big).max(1, keepdim=True).values
    n = on.sum(1, keepdim=True).float()
    mean = (h.masked_fill(~on, 0)).sum(1, keepdim=True) / n
    sd = (((h - mean).masked_fill(~on, 0) ** 2).sum(1, keepdim=True) / n).sqrt().clamp(min=1e-3)
    z = ((h - mean) / sd).clamp(-3, 3).masked_fill(~on, 0)
    rank = (h[:, :, None] < h.masked_fill(~on, -big)[:, None]).float().sum(2) / n
    lead = torch.zeros_like(h).scatter(1, h.masked_fill(~on, -big).topk(min(12, h.shape[1]), 1).indices, 1.0) * on
    lk = torch.log(k.float())[:, None]
    out = torch.zeros(B, m, 8, 16, device=held.device)
    scene = torch.cat([lk, n.log() / 5, best + lk, sd * 3, mean + lk, (h > best - 0.03).float().mul(on).sum(1, keepdim=True) / n * 5], 1)
    out[:, :, 0, :6] = scene[:, None]
    up = lambda v: v.gather(1, parent)
    out[:, :, 1, :5] = torch.stack([(up(h) - best).clamp(min=-1) * 4, up(z) / 1.5, up(rank) * 4, up(gain).clamp(-0.5, 0.5) * 4, (up(gain) != 0).float()], -1)
    ps = size.gather(1, parent[..., None].expand(-1, -1, 8))
    out[:, :, 1, 5:13] = ps
    out[:, :, 2, :8] = csize
    out[:, :, 2, 8:16] = (csize - ps) * 2
    out[:, :, 2, 15] = place.float() / G.N
    ph = hist.gather(1, parent[..., None].expand(-1, -1, 16))
    out[:, :, 3], out[:, :, 4] = child / 2, child - ph
    w = on.float()[..., None]
    has = (hist > 0).float() * w
    out[:, :, 5] = ((z[..., None] * has).sum(1) / (has.sum(1) + 1))[:, None]                 # what graphs with this operation did on this problem
    out[:, :, 6] = (3 * ((lead[..., None] * has).sum(1) / lead.sum(1, keepdim=True) - has.sum(1) / n))[:, None]      # how much more often the best ones have it
    d = torch.cdist(torch.cat([child, csize * 2], 2), torch.cat([hist, size * 2], 2)).masked_fill(~on[:, None], big)
    near = []
    for s in (0.7, 1.5, 3.0):                                                                # how graphs like this one did
        a = torch.softmax(-((d / s) ** 2).clamp(max=1e6), 2)
        near += [(a * z[:, None]).sum(2), (a * (h - best).clamp(min=-1).masked_fill(~on, 0)[:, None]).sum(2) * 4]
    j = d.min(2)
    near += [j.values.clamp(max=6) / 2, z.gather(1, j.indices), (d < 0.3).float().sum(2).clamp(max=4), ((d < 1.6).float() * lead[:, None]).sum(2).clamp(max=6) / 2]
    out[:, :, 7, :len(near)] = torch.stack(near, -1)
    return out.clamp(-4, 4)


def blind(X):
    """The same rows without anything that came out of a training: only the child, how it differs from its parent, and where it was changed stay. Whoever learns from these learns a general habit of mutation."""
    X = X.clone()
    X[:, :, [0, 1, 5, 6, 7]] = 0
    return X


def labels(held):
    """held [B, m] of one pool -> class [B, m]"""
    m = held.shape[1]
    r = held.argsort(1, descending=True).argsort(1).float() / m
    return sum((r < b).long() for b in BINS)


class Decide:
    """Trained learners (``lab.deploy``) for ``rows``, put into the research loop. ``which`` [B]: whose learners decide for each problem of the loop. ``blind``: they were trained on, and get, ``blind`` rows.
    ``shuffled``: an experimenter gives every trained graph the score of another one of the same problem."""

    def __init__(self, learners, k, owners, which, blind=False, shuffled=False):
        self.learners, self.k, self.owners, self.which, self.blind, self.shuffled = learners, k, owners, which, blind, shuffled

    def scores(self, X):
        """X [B, m, 8, 16] -> expected worth [B, m], operations [B] in millions"""
        B, m = X.shape[:2]
        said = []
        O = self.owners                                                                      # the learners sit in batches over all owners: every owner answers the rows of the problems it serves
        most = int(torch.bincount(self.which, minlength=O).max())
        Q = torch.zeros(O, most * m, 8, 16, device=X.device)
        place = torch.zeros(B, dtype=torch.long, device=X.device)
        for o in range(O):
            w = (self.which == o).nonzero()[:, 0]
            place[w] = torch.arange(len(w), device=X.device)
            Q[o, :len(w) * m] = X[w].flatten(0, 1)
        flops = 0
        for c in self.learners:
            w = c.work.clone()
            said.append(torch.cat([c.logp(x) for x in Q.split(1024, 1)], 1).view(O, -1, most * m, 4))
            c.work = w
            flops = flops + c.plan.flops.view(O, -1).sum(1)
        p = torch.cat(said, 1).exp().mean(1).view(O, most, m, 4)[self.which, place]
        return (p * torch.tensor(WORTH, device=X.device)).sum(-1), flops[self.which] * m / 1e6

    def __call__(self, notes, g, parent, place):
        B, m = parent.shape
        N = notes.N
        if getattr(notes, "hist", None) is None or notes.hist.shape[1] < N:
            a = 0 if getattr(notes, "hist", None) is None else notes.hist.shape[1]
            x = notes.pick(torch.arange(a, N, device=parent.device).expand(B, -1))
            fl = G.Plan(x, torch.arange(B, device=parent.device).repeat_interleave(N - a), B, check=False).flops
            h, s = (v.view(B, N - a, -1) for v in look(x, fl))
            notes.hist, notes.size = (h, s) if a == 0 else (torch.cat([notes.hist, h], 1), torch.cat([notes.size, s], 1))
        on, held = notes.held > -5e3, notes.held
        if self.shuffled:                                                                    # the paid graphs of a problem change scores among each other; how many there are and how the scores are spread stays
            u = KE.uniform(notes.key, ("shuffled", N), N)
            a, b = (u + 9.0 * ~on).argsort(1), (KE.uniform(notes.key, ("shuffled too", N), N) + 9.0 * ~on).argsort(1)
            held = held.scatter(1, a, held.gather(1, b))
        gain = torch.where((notes.parent >= 0) & on, held - held.gather(1, notes.parent.clamp(min=0)), 0.0)
        fl = G.Plan(g, torch.arange(B, device=parent.device).repeat_interleave(m), B, check=False).flops
        ch, cs = (v.view(B, m, -1) for v in look(g, fl))
        X = rows(held.masked_fill(~on, 0), on, notes.hist, notes.size, gain, ch, cs, parent, place, notes.env.k)
        s, cost = self.scores(blind(X) if self.blind else X)
        return s, cost + (N * m * 24 * 3 + (N + m) * 200) / 1e6                              # making the rows: distances to everything trained


class Mirror:
    """The problem itself, in the shape of ``worlds.Public``: rows [O, n, 8, 16] and labels of O owners; the last ``back`` rows are other research problems than the first and score the trials."""

    def __init__(self, X, y, back):
        self._X, self._y, self.B, self.dev, self.most = X, y, len(X), X.device, X.shape[1]
        self.k = torch.full((self.B,), 4, device=self.dev)
        self.classes = torch.ones(self.B, 4, dtype=torch.bool, device=self.dev)
        self.back = (torch.arange(self.most, device=self.dev) >= self.most - back).expand(self.B, -1)

    def rows(self, n):
        m = int(n.max())
        return self._X[:, :m], self._y[:, :m], torch.ones(self.B, m, dtype=torch.bool, device=self.dev)

    def pick(self, i):
        return Mirror(self._X[i], self._y[i], int(self.back[0].sum()))


def judge(X, y):
    """Further rows from research problems that no owner has seen (public outcomes of others; it reports, it does not choose)"""
    return SimpleNamespace(X=X, y=y)


def pack(d):
    """Deciders of all owners (``lab.deploy``) as plain data: sentences of the language and numbers"""
    return [dict(texts=[c.plan.g.text(i) for i in range(len(c.plan.g))], prob=c.plan.prob.cpu(), owners=c.plan.problems, P={k: v.detach().cpu() for k, v in c.P.items()}, classes=c.classes.cpu()) for c in d.learners]


def unpack(x, device="cuda", owner=None):
    """-> learners. ``owner``: only this one's, as the only owner"""
    out = []
    for c in x:
        i = torch.arange(len(c["texts"])) if owner is None else (c["prob"] == owner).nonzero()[:, 0]
        if len(i):
            g, pr = G.parse([c["texts"][j] for j in i.tolist()]).to(device), c["prob"][i].to(device) if owner is None else torch.zeros(len(i), dtype=torch.long, device=device)
            out.append(LE.Child(G.Plan(g, pr, c["owners"] if owner is None else 1), G.Params({k: v[i].to(device) for k, v in c["P"].items()}), (c["classes"] if owner is None else c["classes"][owner:owner + 1]).to(device)))
    return out
