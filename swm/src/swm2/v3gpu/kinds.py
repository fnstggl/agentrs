"""Drawn kinds of operation, for the card; my own version of the CPU worker's public description (kinds.py, DESIGN_KINDS.md): a kind is a random form with habits (how its constants, turn and shift vary), every operation of it has either sign.
Practice only: the judged kinds come from the CPU worker as data."""
from __future__ import annotations

import math

import torch

ONE = {"same": lambda v, c: v, "sine": lambda v, c: torch.sin(c * v), "size": lambda v, c: (v - .5 * c).abs(), "square": lambda v, c: v * v, "squash": lambda v, c: torch.tanh(c * v), "above": lambda v, c: (v - .3 * c).clamp(min=0),
       "hill": lambda v, c: torch.exp(-c.abs() * v * v / 2), "step": lambda v, c: torch.sign(v - .3 * c), "round": lambda v, c: torch.round(v * .8), "root": lambda v, c: torch.sign(v) * v.abs().sqrt()}
TWO = {"plus": lambda u, v: u + v, "times": lambda u, v: u * v, "larger": torch.maximum, "smaller": torch.minimum, "over": lambda u, v: u / (1 + v * v), "far": lambda u, v: (u * u + v * v).sqrt(),
       "choose": lambda u, v: torch.where(u.abs() > v.abs(), u, v), "same side": lambda u, v: u.abs() * torch.sign(v)}


class Kind:
    def __init__(self, c):
        """``c``: a CPU generator; one kind is drawn from it"""
        u, r = lambda: float(torch.rand((), generator=c)), lambda n: int(torch.randint(n, (), generator=c))
        one, two = lambda: list(ONE)[r(len(ONE))], lambda: list(TWO)[r(len(TWO))]
        leaf = lambda: one() if u() < .5 else "same"
        self.parts, self.join = [(two(), leaf(), leaf(), one()) for _ in range(1 + (u() < .5))], two()
        sign = torch.where(torch.rand(2, 3, generator=c) < .5, -1., 1.)
        self.centre, self.spread = (.6 + 1.6 * torch.rand(2, 3, generator=c)) * sign, torch.tensor([.1, .3, .7])[torch.randint(3, (2, 3), generator=c)]
        self.turn, self.free, self.shift, self.wide = 2 * math.pi * u(), u() < .4, .5 * torch.randn(2, generator=c), (.1, .4, .8)[r(3)]

    def operations(self, n, g):
        return Operations(self, n, g)


class Operations:
    """n operations of one kind; call with x [n, rows, 2]; mean 0 and spread 1 on normal inputs; ``ok`` [n]: not flat"""

    def __init__(self, kind, n, g, either=True):
        z, dev = (lambda *s: torch.randn(*s, device="cuda", generator=g)), "cuda"
        self.kind, self.c = kind, kind.centre.to(dev) + kind.spread.to(dev) * z(n, 2, 3)
        w = 2 * math.pi * torch.rand(n, device=dev, generator=g) if kind.free else kind.turn + .15 * z(n)
        self.R = torch.stack([torch.stack([w.cos(), -w.sin()], 1), torch.stack([w.sin(), w.cos()], 1)], 1) * torch.exp(.2 * z(n, 1, 2))
        self.shift = kind.shift.to(dev) + kind.wide * z(n, 2)
        self.sign = torch.where(torch.rand(n, 1, device=dev, generator=g) < .5, -1., 1.) if either else torch.ones(n, 1, device=dev)
        z, out = torch.randn(1, 2048, 2, device=dev, generator=torch.Generator(dev).manual_seed(5)), []
        for i in torch.arange(n, device=dev).split(8192):
            v = self.raw(z.expand(len(i), -1, -1), i)
            out.append(torch.stack([v.mean(1), v.std(1)], 1))
        o = torch.cat(out)
        self.m, self.s = o[:, :1], o[:, 1:]
        self.ok = self.s[:, 0] > .05

    def raw(self, x, i):
        p, c = x @ self.R[i] + self.shift[i][:, None], self.c[i]
        t = [ONE[h](TWO[o](ONE[a](p[..., 0], c[:, j, :1]), ONE[b](p[..., 1], c[:, j, 1:2])), c[:, j, 2:]) for j, (o, a, b, h) in enumerate(self.kind.parts)]
        return self.sign[i] * torch.nan_to_num(TWO[self.kind.join](*t) if len(t) > 1 else t[0])

    def __call__(self, x, i=None):
        i = torch.arange(len(x), device="cuda") if i is None else i
        return ((self.raw(x, i) - self.m[i]) / self.s[i].clamp(min=.05)).clamp(-4, 4)


def fit_for_use(kind, seed, tries=24):
    g, x = torch.Generator("cuda").manual_seed(seed), torch.randn(4000, 2, device="cuda", generator=torch.Generator("cuda").manual_seed(6))
    f = kind.operations(tries, g)
    v = f(x.expand(tries, -1, -1))

    def explained(v, a, bins=40):
        code = a.argsort().argsort() * bins // len(a)
        m = torch.zeros(len(v), bins, device="cuda").index_add_(1, code, v) / (len(a) / bins)
        return m[:, code].var(1) / v.var(1).clamp(min=1e-9)
    A = torch.cat([x, torch.ones_like(x[:, :1])], 1)
    lines = 1 - (v - (A @ torch.linalg.lstsq(A, v.T).solution).T).var(1) / v.var(1).clamp(min=1e-9)
    few = torch.tensor([len(q.mul(1e5).round().unique()) < 3 for q in v], device="cuda")
    bad = ~f.ok | few | (torch.stack([explained(v, x[:, 0]), explained(v, x[:, 1]), lines]).amax(0) > .85)
    q = torch.corrcoef(v[f.ok]).abs() if int(f.ok.sum()) > 1 else torch.ones(2, 2)
    n = len(q)
    return int(bad.sum()) <= tries // 4 and float((q.sum() - q.diagonal().sum()) / (n * n - n)) < .9


def draw(salt, count):
    c, out = torch.Generator().manual_seed(90000 + salt), []
    while len(out) < count:
        k = Kind(c)
        if fit_for_use(k, len(out)):
            out.append(k)
    return out
