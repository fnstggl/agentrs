"""Surprises: mechanisms chosen because no sum of functions of two present values can say them. Only for the one-surprise experiment; never in a life, a training set or the ordinary examinations."""
from __future__ import annotations

import numpy as np

EXTRA = {}


def ex(cls, ops, split="surprise"):
    def deco(fn):
        EXTRA[fn.__name__] = {"make": fn, "cls": cls, "ops": ops, "split": split}
        return fn
    return deco


U = lambda r, a, b, *n: r.uniform(a, b, n or None)
sg = lambda r, *n: r.choice([-1.0, 1.0], n or None)
cat = lambda *a: np.stack(a, 1)


@ex("C", "long_delay")
def longecho(r):
    t, a, g, b = U(r, 1.0, 2.5), U(r, .5, 1.2, 3), U(r, 1.2, 2.2, 3) * sg(r, 3), U(r, .8, 1.5, 2)
    return dict(D=3, N=3, M=2, lag=t, f=lambda s, u, h: cat(-a[0] * s[:, 0] + b[0] * u[:, 0], -a[1] * s[:, 1] + g[0] * h(t)[:, 0], -a[2] * s[:, 2] + g[1] * h(t)[:, 1] + b[1] * u[:, 1]), lo=np.full(3, -1.2), hi=np.full(3, 1.2))


@ex("B", "third_party_switches_sign")
def switchyard(r):
    n, k, d, w = 4, U(r, .9, 1.8, 3), U(r, .2, .6, 4), U(r, .1, .3)
    g, t = int(r.integers(4)), U(r, -.3, .3)
    o = [i for i in range(4) if i != g]
    b = U(r, .6, 1.3, 2)

    def f(s, u, h):
        z = np.tanh((s[:, g] - t) / w)
        q = -d * s
        q[:, g] += b[0] * u[:, 0]
        q[:, o[0]] += k[0] * z * s[:, o[1]]
        q[:, o[1]] += k[1] * z * s[:, o[2]] + b[1] * u[:, 1]
        q[:, o[2]] -= k[2] * z * s[:, o[0]]
        return q
    return dict(D=n, N=n, M=2, f=f, lo=np.full(n, -1.2), hi=np.full(n, 1.2))


@ex("E", "trip_and_reset")
def tripwire(r):
    hi, lo, a, g, b = U(r, .3, .7), U(r, -.7, -.3), U(r, .5, 1.2, 3), U(r, 1, 2, 2) * sg(r, 2), U(r, 1, 1.8)

    def after(o, s, x, q):
        s[:, 3] = np.where(s[:, 0] > hi, 1.0, np.where(s[:, 0] < lo, 0.0, s[:, 3]))
        return s
    return dict(D=4, N=3, M=1, rest=np.zeros(1), f=lambda s, u, h: cat(-a[0] * s[:, 0] + b * u[:, 0], -a[1] * s[:, 1] + g[0] * (2 * s[:, 3] - .5), -a[2] * s[:, 2] + g[1] * s[:, 3] * s[:, 1], 0 * s[:, 3]), after=after,
                lo=np.full(3, -1.2), hi=np.full(3, 1.2))


@ex("C", "highest_ever", "surprise_confirm")
def highwater(r):
    a, g, b = U(r, .5, 1.2, 3), U(r, 1, 2, 2) * sg(r, 2), U(r, .9, 1.7)

    def after(o, s, x, q):
        s[:, 3] = np.maximum(s[:, 3], np.abs(s[:, 0]))
        return s
    return dict(D=4, N=3, M=1, rest=np.zeros(1), f=lambda s, u, h: cat(-a[0] * s[:, 0] + b * u[:, 0], -a[1] * s[:, 1] + g[0] * s[:, 3], -a[2] * s[:, 2] + g[1] * (s[:, 3] - .6) * s[:, 1], 0 * s[:, 3]), after=after, lo=np.full(3, -1.2), hi=np.full(3, 1.2))


@ex("C", "delayed_product", "surprise_confirm")
def lateproduct(r):
    t, a, g, b = U(r, 1.0, 2.2), U(r, .5, 1.2, 3), U(r, 1.4, 2.4, 2) * sg(r, 2), U(r, .8, 1.5, 2)
    return dict(D=3, N=3, M=2, lag=t, f=lambda s, u, h: cat(-a[0] * s[:, 0] + b[0] * u[:, 0], -a[1] * s[:, 1] + b[1] * u[:, 1], -a[2] * s[:, 2] + g[0] * h(t)[:, 0] * h(t)[:, 1] + g[1] * h(t)[:, 0]), lo=np.full(3, -1.2), hi=np.full(3, 1.2))


@ex("B", "difference_of_two_opens_third", "surprise_confirm")
def crossgate(r):
    n, k, d, w = 4, U(r, 1, 2, 2) * sg(r, 2), U(r, .3, .8, 4), U(r, .1, .25)
    b = U(r, .7, 1.4, 2)

    def f(s, u, h):
        z = 1 / (1 + np.exp(-(s[:, 0] - s[:, 1]) / w))
        return cat(-d[0] * s[:, 0] + b[0] * u[:, 0], -d[1] * s[:, 1] + b[1] * u[:, 1], -d[2] * s[:, 2] + k[0] * z * s[:, 3], -d[3] * s[:, 3] + k[1] * z * s[:, 2])
    return dict(D=n, N=n, M=2, f=f, lo=np.full(n, -1.2), hi=np.full(n, 1.2))
