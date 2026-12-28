"""Worlds made of shared parts. Every kind is a new arrangement: which law each of three channels follows, and what it listens to. The twelve laws are the same everywhere, their numbers are new in every world. Kinds are named by number and
arranged by lot from that number; importing the module registers them under the split "mix". The learner sees neither names nor parts.
"""
from __future__ import annotations

import numpy as np

from . import labs as L
from .rec import rng

COUNT, N, M = 200, 3, 2
u = lambda r, a, b: float(r.uniform(a, b))
soft = lambda x: 1 / (1 + np.exp(-np.clip(x, -30, 30)))

# name: (number of inputs, numbers of a world, law(own state, first input, second input, numbers))
PARTS = {
    "lag": (1, lambda r: (u(r, .6, 1.8), u(r, .7, 1.3)), lambda s, a, b, p: p[0] * (p[1] * a - s)),
    "root": (1, lambda r: (u(r, .6, 1.4), u(r, .8, 1.6)), lambda s, a, b, p: p[1] * a - p[0] * s / np.sqrt(np.abs(s) + .05)),
    "hill": (1, lambda r: (u(r, 1.2, 2.6), u(r, .3, .7), u(r, .6, 1.4)), lambda s, a, b, p: p[0] * a * a / (p[1] ** 2 + a * a) - p[2] * s - .4),
    "switch": (1, lambda r: (u(r, .8, 1.8), u(r, -.3, .3), u(r, .6, 1.4)), lambda s, a, b, p: p[0] * np.tanh((a - p[1]) / .12) - p[2] * s),
    "product": (2, lambda r: (u(r, 1.5, 3.2), u(r, .5, 1.2)), lambda s, a, b, p: p[0] * a * b - p[1] * s),
    "two wells": (1, lambda r: (u(r, .8, 1.8), u(r, 1., 2.), u(r, .5, 1.1)), lambda s, a, b, p: p[0] * s - p[1] * s ** 3 + p[2] * a),
    "swing": (1, lambda r: (u(r, .8, 1.8), u(r, .6, 1.3)), lambda s, a, b, p: -p[0] * np.sin(2.5 * s) + p[1] * a - .25 * s),
    "gate": (2, lambda r: (u(r, 1.2, 2.4), u(r, .5, 1.2)), lambda s, a, b, p: p[0] * a * soft(8 * b) - p[1] * s),
    "difference": (2, lambda r: (u(r, .8, 1.8), u(r, .5, 1.2)), lambda s, a, b, p: p[0] * (a - b) - p[1] * s),
    "drag": (1, lambda r: (u(r, .8, 2.), u(r, .8, 1.6)), lambda s, a, b, p: p[1] * a - p[0] * s * np.abs(s)),
    "brake": (1, lambda r: (u(r, 1.2, 2.4), u(r, 1.5, 3.), u(r, .6, 1.2)), lambda s, a, b, p: p[0] / (1 + (p[1] * a) ** 2) - p[2] * s - .5),
    "ripple": (1, lambda r: (u(r, .9, 1.8), u(r, 2.5, 3.5), u(r, .6, 1.2)), lambda s, a, b, p: p[0] * np.sin(p[1] * a) - p[2] * s),
}


def plan(number, parts=None, n=N, m=M, tag=()):
    """[(part, inputs)] per channel; every actuator is used and at least one channel listens to another."""
    parts, r = parts or PARTS, rng("arrangement", *tag, number)
    while True:
        out = []
        for i in range(n):
            name = str(r.choice(list(parts)))
            others = [v for v in range(n + m) if v != i]
            out.append((name, [int(v) for v in r.choice(others, parts[name][0], replace=False)]))
        used = {v for _, q in out for v in q}
        if set(range(n, n + m)) <= used and len({k for k, _ in out}) == n and sum(v < n for _, q in out for v in q) >= 1:
            return out


def kind(layout, parts=None):
    parts, n = parts or PARTS, len(layout)

    def make(r):
        numbers = [parts[k][1](r) for k, _ in layout]

        def f(s, a, h):
            x = np.concatenate([s, a], 1)
            return np.stack([parts[k][2](x[:, i], x[:, q[0]], x[:, q[-1]], p) for i, ((k, q), p) in enumerate(zip(layout, numbers))], 1)
        return dict(D=n, N=n, M=M, f=f, lo=np.full(n, -1.1), hi=np.full(n, 1.1))
    return make


def register(prefix, split, count=COUNT, parts=None, n=N, tag=()):
    for q in range(count):
        L.REG[f"{prefix}{q:03d}"] = {"make": kind(plan(q, parts, n, M, tag), parts), "cls": "A", "ops": "arrangement", "split": split}


register("mix", "mix")
register("big", "big", 40, n=5, tag=("five channels",))                                      # same parts, larger worlds
