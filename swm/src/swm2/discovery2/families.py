"""Registry of mechanisms, engine 1: explicit equations, vectorised over experiments. Trusted; no learner reads this file's contents or a family name.

A family is a function r -> dict:
  D  hidden+visible state size, the first N are measured;  M actuators in [-1,1];  f(s,u,h)->ds/dt  (h(lag)-> earlier state) or  map(s,u)->next state (discrete time)
  after(s_old,s_new,aux,tape)-> s_new  events at every substep;  noise(s)-> diffusion;  lo,hi  range of settable starts;  rest  start of hidden states;  fixed  channels nobody can set
Classes: A smooth, B spatial/collective, C hidden past, D transport, E events, F chance, G networks, H computation. ``ops`` names the operator that makes a family what it is (used for the split only).
"""
from __future__ import annotations

import numpy as np

FAM = {}


def fam(cls, ops, split="train"):
    def deco(fn):
        FAM[fn.__name__] = {"make": fn, "cls": cls, "ops": ops, "split": split}
        return fn
    return deco


def U(r, a, b, *n):
    return r.uniform(a, b, n or None)


def sg(r, *n):
    return r.choice([-1.0, 1.0], n or None)


def drive(r, n, m, k=1, lo=0.6, hi=1.4):
    """Actuator matrix [n,m]: every actuator pushes k of the n targets."""
    B = np.zeros((n, m))
    for j in range(m):
        for i in r.permutation(n)[:k]:
            B[i, j] = sg(r) * U(r, lo, hi)
    return B


cat = lambda *a: np.stack(a, 1)
box = lambda n, a=-1.2, b=1.2: (np.full(n, a), np.full(n, b))


# ---- A smooth ---------------------------------------------------------------------------------------------------------------------------------------
@fam("A", "cube")
def duffing(r):
    k, a, c, g, B = U(r, .3, 1.5, 2), U(r, .5, 2, 2), U(r, .05, .5, 2), U(r, .2, 1), drive(r, 2, 2)

    def f(s, u, h):
        x, v = s[:, :2], s[:, 2:]
        return np.concatenate([v, -k * x - a * x ** 3 - c * v + g * (x[:, ::-1] - x) + u @ B.T], 1)
    return dict(D=4, N=4, M=2, f=f, lo=np.full(4, -1.3), hi=np.full(4, 1.3))


@fam("A", "square_times_rate")
def vdp(r):
    m, t, b, w = U(r, .4, 2), U(r, .5, 2), U(r, .5, 1.3) * sg(r), U(r, .7, 1.6)
    return dict(D=3, N=3, M=1, f=lambda s, u, h: cat(s[:, 1], m * (1 - s[:, 0] ** 2) * s[:, 1] - w * s[:, 0] + b * u[:, 0], (s[:, 0] - s[:, 2]) / t), lo=np.full(3, -1.8), hi=np.full(3, 1.8))


@fam("A", "sine")
def pendula(r):
    a, c, k, B = U(r, .8, 2.5, 2), U(r, .05, .4, 2), U(r, .1, .8), drive(r, 2, 2)

    def f(s, u, h):
        x, v = s[:, :2], s[:, 2:]
        return np.concatenate([v, -a * np.sin(x) - c * v + k * (x[:, ::-1] - x) + u @ B.T], 1)
    return dict(D=4, N=4, M=2, f=f, lo=np.array([-2.6, -2.6, -1, -1.]), hi=np.array([2.6, 2.6, 1, 1.]))


@fam("A", "abs_square")
def dragchain(r):
    c, k, k0, B = U(r, .4, 1.6, 2), U(r, .3, 1.2), U(r, .1, .8, 2), drive(r, 2, 2, 1, 1, 2)

    def f(s, u, h):
        x, v = s[:, :2], s[:, 2:]
        return np.concatenate([v, -c * np.abs(v) * v - k0 * x + k * (x[:, ::-1] - x) + u @ B.T], 1)
    return dict(D=4, N=4, M=2, f=f, lo=np.array([-1.2, -1.2, -2, -2.]), hi=np.array([1.2, 1.2, 2, 2.]))


@fam("A", "pair_product")
def lotka(r):
    A = -np.diag(U(r, .5, 1.2, 3)) + (1 - np.eye(3)) * U(r, .2, 1.1, 3, 3) * sg(r, 3, 3)
    g, B = U(r, .2, 1, 3), drive(r, 3, 2, 1, .2, .6)
    return dict(D=3, N=3, M=2, f=lambda s, u, h: s * (g + np.clip(s, 0, 5) @ A.T) + s * (u @ B.T), after=lambda a, s, x, q: np.clip(s, 0, 8), lo=np.full(3, .05), hi=np.full(3, 1.8))


@fam("A", "cross_product")
def spinner(r):
    I = np.sort(U(r, .5, 2.5, 3))[r.permutation(3)]
    k, c, B = np.array([(I[1] - I[2]) / I[0], (I[2] - I[0]) / I[1], (I[0] - I[1]) / I[2]]) * 1.5, U(r, .03, .3, 3), drive(r, 3, 2)
    return dict(D=3, N=3, M=2, f=lambda s, u, h: k * s[:, [1, 0, 0]] * s[:, [2, 2, 1]] - c * s + u @ B.T, lo=np.full(3, -1.5), hi=np.full(3, 1.5))


@fam("A", "convection_products")
def convect(r):
    a, p, b, t, g = U(r, 3, 8), U(r, 10, 26), U(r, 1, 3), U(r, .12, .22), U(r, .5, 2)
    return dict(D=3, N=3, M=1, f=lambda s, u, h: t * cat(a * (s[:, 1] - s[:, 0]) + 4 * g * u[:, 0], s[:, 0] * (p - 10 * s[:, 2]) - s[:, 1], 10 * s[:, 0] * s[:, 1] - b * s[:, 2]), lo=np.array([-1.5, -1.5, .1]), hi=np.array([1.5, 1.5, 3.]))


@fam("A", "cubic_recovery")
def spiker(r):
    e, a, b, k, B = U(r, .1, .4, 2), U(r, .4, .9, 2), U(r, .5, .9, 2), U(r, .1, .5), drive(r, 2, 2, 1, .4, 1)

    def f(s, u, h):
        v, w = s[:, :2], s[:, 2:]
        return np.concatenate([v - v ** 3 / 3 - w + k * (v[:, ::-1] - v) + u @ B.T, e * (v + a - b * w)], 1)
    return dict(D=4, N=4, M=2, f=f, lo=np.full(4, -1.8), hi=np.full(4, 1.8))


@fam("A", "saturating_product")
def contagion(r):
    b, g, k, w, c = U(r, 1.2, 3), U(r, .2, .8), U(r, .5, 3), U(r, .05, .4), U(r, .3, .8)

    def f(s, u, h):
        i = b * (1 + c * u[:, 0]) * s[:, 0] * s[:, 1] / (1 + k * s[:, 1])
        return cat(-i + w * s[:, 2], i - g * s[:, 1], g * s[:, 1] - w * s[:, 2])
    return dict(D=3, N=3, M=1, f=f, lo=np.array([.2, .02, 0]), hi=np.array([1.5, .8, .8]))


@fam("A", "mass_action")
def reactor(r):
    k1, k2, k3, B = U(r, .5, 2), U(r, .1, .8), U(r, .1, .6), drive(r, 4, 2, 1, .2, .6)

    def f(s, u, h):
        a, b = k1 * s[:, 0] * s[:, 1], k2 * s[:, 2]
        return cat(-a + b, -a + k3 * s[:, 3], a - b, b - k3 * s[:, 3]) + np.abs(u) @ np.abs(B).T
    return dict(D=4, N=4, M=2, f=f, after=lambda a, s, x, q: np.clip(s, 0, 9), lo=np.zeros(4), hi=np.full(4, 1.6))


@fam("A", "saturation")
def enzymes(r):
    V, K, d, b = U(r, .5, 2, 3), U(r, .15, .9, 3), U(r, .05, .4), U(r, .3, .9)

    def f(s, u, h):
        p = np.clip(s, 0, None)
        q = V * p / (K + p)
        return cat(b * (1 + u[:, 0]) / 2 - q[:, 0], q[:, 0] - q[:, 1], q[:, 1] - q[:, 2] - d * s[:, 2])
    return dict(D=3, N=3, M=1, f=f, lo=np.zeros(3), hi=np.full(3, 2.))


@fam("A", "power_repression")
def repress(r):
    n, a, d, B = float(r.choice([2, 3, 4])), U(r, 1.2, 3, 3), U(r, .5, 1.3, 3), drive(r, 3, 2, 1, .3, .8)
    return dict(D=3, N=3, M=2, f=lambda s, u, h: a / (1 + np.clip(s[:, [2, 0, 1]], 0, None) ** n) - d * s + u @ B.T, after=lambda a_, s, x, q: np.clip(s, 0, 9), lo=np.zeros(3), hi=np.full(3, 2.2))


# ---- B spatial, collective -----------------------------------------------------------------------------------------------------------------------------
@fam("B", "gaussian_range")
def shortrange(r):
    n = int(r.integers(3, 5))
    A, w, k, B = U(r, .8, 2.5, n, n) * sg(r, n, n), U(r, .5, 1.1), U(r, .1, .5, n), drive(r, n, 2)
    A = np.triu(A, 1) + np.triu(A, 1).T

    def f(s, u, h):
        d = s[:, None] - s[:, :, None]
        return (A * d * np.exp(-(d / w) ** 2)).sum(2) - k * s + u @ B.T
    return dict(D=n, N=n, M=2, f=f, lo=np.full(n, -1.5), hi=np.full(n, 1.5))


@fam("B", "saturated_sum")
def meanfield(r):
    n = int(r.integers(3, 6))
    a, g, c, B = U(r, .4, 1.2, n), U(r, .8, 2.2, n) * sg(r, n), U(r, .8, 1.6, n) * sg(r, n), drive(r, n, 2)
    return dict(D=n, N=n, M=2, f=lambda s, u, h: -a * s + g * np.tanh(s @ c)[:, None] + u @ B.T, lo=np.full(n, -1.2), hi=np.full(n, 1.2))


@fam("B", "field_of_squares")
def medium(r):
    n = int(r.integers(3, 5))
    a, k, t, B = U(r, .2, .8, n), U(r, .5, 1.6, n) * sg(r, n), U(r, .5, 2), drive(r, n, 2)
    return dict(D=n + 1, N=n, M=2, rest=np.zeros(1), f=lambda s, u, h: np.concatenate([-a * s[:, :n] + k * s[:, n:] / (1 + s[:, n:]) + u @ B.T, (((s[:, :n] ** 2).sum(1) - s[:, n]) / t)[:, None]], 1), lo=np.full(n, -1.2), hi=np.full(n, 1.2))


@fam("B", "shared_capacity")
def crowding(r):
    n = int(r.integers(3, 6))
    g, K, B = U(r, .4, 1.6, n), U(r, 1.5, 3), drive(r, n, 2, 1, .2, .6)
    return dict(D=n, N=n, M=2, f=lambda s, u, h: g * s * (1 - s.sum(1, keepdims=True) / K) + s * (u @ B.T), after=lambda a, s, x, q: np.clip(s, 0, 9), lo=np.full(n, .05), hi=np.full(n, 1.2))


# ---- C hidden past -----------------------------------------------------------------------------------------------------------------------------------------
@fam("C", "delay")
def echo(r):
    t, a, g, B = U(r, .6, 2.2), U(r, .3, 1, 3), U(r, .8, 1.8, 3) * sg(r, 3), drive(r, 3, 2)
    return dict(D=3, N=3, M=2, lag=t, f=lambda s, u, h: -a * s + g * np.tanh(h(t)[:, [1, 2, 0]]) + u @ B.T, lo=np.full(3, -1.2), hi=np.full(3, 1.2))


@fam("C", "hysteresis")
def yielding(r):
    A, b, g, k, c, w = U(r, 1, 2.5), U(r, .8, 2), U(r, -.5, .8), U(r, 1, 2.5), U(r, .1, .5), U(r, 1, 2)

    def f(s, u, h):
        x, v, z = s[:, 0], s[:, 1], s[:, 2]
        return cat(v, -k * z - .2 * x - c * v + w * u[:, 0], A * v - b * np.abs(v) * z - g * v * np.abs(z))
    return dict(D=3, N=2, M=1, rest=np.zeros(1), f=f, lo=np.full(2, -1.2), hi=np.full(2, 1.2))


@fam("C", "stored_square")
def reservoir(r):
    t, a, g, B = U(r, 1, 4), U(r, .3, 1, 3), U(r, .5, 1.5, 3) * sg(r, 3), U(r, .6, 1.4, 2)

    def f(s, u, h):
        return np.concatenate([-a * s[:, :3] + g * (s[:, 3:] ** 2) + np.outer(u[:, 1], [B[1], 0, 0]), (B[0] * u[:, 0] - s[:, 3] / t)[:, None]], 1)
    return dict(D=4, N=3, M=2, rest=np.zeros(1), f=f, lo=np.full(3, -1.2), hi=np.full(3, 1.2))


@fam("C", "gain_fatigue")
def fatigue(r):
    t, a, g, k = U(r, .8, 3), U(r, .4, 1.2, 2), U(r, 1, 2.2, 2), U(r, 1, 4)

    def f(s, u, h):
        q = g[0] * u[:, 0] / (1 + k * np.abs(s[:, 2]))
        return cat(-a[0] * s[:, 0] + q, -a[1] * s[:, 1] + g[1] * s[:, 0] / (1 + k * np.abs(s[:, 2])), (np.abs(u[:, 0]) + np.abs(s[:, 0]) - s[:, 2]) / t)
    return dict(D=3, N=2, M=1, rest=np.zeros(1), f=f, lo=np.full(2, -1.2), hi=np.full(2, 1.2))


@fam("C", "latch")
def latch(r):
    hi, lo, a, g, B = U(r, .4, .8), U(r, -.8, -.2), U(r, .4, 1.2, 3), U(r, .8, 2, 2) * sg(r, 2), U(r, .8, 1.6)

    def f(s, u, h):
        return np.concatenate([cat(-a[0] * s[:, 0] + B * u[:, 0], -a[1] * s[:, 1] + g[0] * s[:, 3], -a[2] * s[:, 2] + g[1] * s[:, 3] * s[:, 0]), 0 * s[:, 3:]], 1)

    def after(o, s, x, q):
        s[:, 3] = np.where(s[:, 0] > hi, 1.0, np.where(s[:, 0] < lo, 0.0, s[:, 3]))
        return s
    return dict(D=4, N=3, M=1, rest=np.zeros(1), f=f, after=after, lo=np.full(3, -1.2), hi=np.full(3, 1.2))


@fam("C", "filtered_influence")
def lagged(r):
    n = 3
    t, a, C, B = U(r, .5, 3, n), U(r, .4, 1.2, n), U(r, .4, 1.5, n, n) * sg(r, n, n) * (1 - np.eye(n)), drive(r, n, 2)
    return dict(D=2 * n, N=n, M=2, rest=np.zeros(n), f=lambda s, u, h: np.concatenate([-a * s[:, :n] + s[:, n:] @ C.T + u @ B.T, (s[:, :n] - s[:, n:]) / t], 1), lo=np.full(n, -1.2), hi=np.full(n, 1.2))


# ---- D transport ------------------------------------------------------------------------------------------------------------------------------------------------
def _pairs(r, n, p=.6):
    A = np.triu(r.random((n, n)) < p, 1)
    for i in range(n - 1):
        A[i, i + 1] = True
    return A | A.T


@fam("D", "difference")
def conduct(r):
    n = int(r.integers(4, 6))
    K, B = _pairs(r, n) * U(r, .3, 1.5, n, n), drive(r, n, 2)
    K = np.triu(K, 1) + np.triu(K, 1).T
    return dict(D=n, N=n, M=2, f=lambda s, u, h: (K * (s[:, None] - s[:, :, None])).sum(2) + u @ B.T, lo=np.full(n, -1.2), hi=np.full(n, 1.2))


@fam("D", "driven_flow")
def ring(r):
    n = int(r.integers(4, 6))
    v0, v1, d, b = U(r, .3, 1), U(r, .4, 1.2), U(r, .05, .3), U(r, .4, 1)

    def f(s, u, h):
        v = v0 + v1 * u[:, :1]
        up, dn = np.roll(s, 1, 1), np.roll(s, -1, 1)
        q = np.where(v > 0, v * (up - s), v * (s - dn)) + d * (up + dn - 2 * s)
        q[:, 0] += b * u[:, 1]
        return q
    return dict(D=n, N=n, M=2, f=f, lo=np.full(n, -1.2), hi=np.full(n, 1.2))


@fam("D", "difference_of_powers")
def porous(r):
    n, m = 4, float(r.choice([2, 3]))
    K, B = _pairs(r, n) * U(r, .3, 1.3, n, n), drive(r, n, 2, 1, .4, 1)
    K = np.triu(K, 1) + np.triu(K, 1).T

    def f(s, u, h):
        p = np.clip(s, 0, None) ** m
        return (K * (p[:, None] - p[:, :, None])).sum(2) + u @ B.T
    return dict(D=n, N=n, M=2, f=f, after=lambda a, s, x, q: np.clip(s, 0, 9), lo=np.zeros(n), hi=np.full(n, 1.6))


@fam("D", "overflow")
def spill(r):
    n = 4
    k, c, g, b = U(r, .1, .5, n), U(r, .5, 1.1, n), U(r, 1.5, 4), U(r, .5, 1.2, 2)

    def f(s, u, h):
        o = g * np.clip(s - c, 0, None)
        q = -k * s - o
        q[:, 1:] += o[:, :-1]
        q[:, 0] += b[0] * (1 + u[:, 0]) / 2
        q[:, 2] += b[1] * u[:, 1]
        return q
    return dict(D=n, N=n, M=2, f=f, after=lambda a, s, x, q: np.clip(s, 0, 9), lo=np.zeros(n), hi=np.full(n, 1.8))


@fam("D", "conserved_competition")
def shares(r):
    n = int(r.integers(3, 6))
    a, B = U(r, -1.2, 1.2, n), drive(r, n, 2, 1, .8, 2)

    def f(s, u, h):
        w = a + u @ B.T
        return s * (w - (s * w).sum(1, keepdims=True) / (s.sum(1, keepdims=True) + 1e-9))
    return dict(D=n, N=n, M=2, f=f, lo=np.full(n, .05), hi=np.full(n, 1.))


@fam("D", "cross_flux")
def thermo(r):
    a, b, c, d, B = U(r, .4, 1.2), U(r, .2, .8), U(r, .4, 1.2), U(r, .1, .4), drive(r, 4, 2)

    def f(s, u, h):
        x, y = s[:, 1] - s[:, 0], s[:, 3] - s[:, 2]
        j, q = a * x + b * y, b * x + c * y
        return cat(j, -j, q, -q) - d * s + u @ B.T
    return dict(D=4, N=4, M=2, f=f, lo=np.full(4, -1.2), hi=np.full(4, 1.2))


# ---- E events ------------------------------------------------------------------------------------------------------------------------------------------------------
@fam("E", "impact")
def bounce(r):
    g, e, c, t, b = U(r, .5, 1), U(r, .4, .7), U(r, .02, .2), U(r, .4, 1.2), U(r, .2, .45)

    def after(o, s, x, q):
        hit = s[:, 0] < 0
        s[:, 0] = np.where(hit, -s[:, 0] * e, s[:, 0])
        s[:, 1] = np.where(hit, np.abs(s[:, 1]) * e, s[:, 1])
        return s
    return dict(D=3, N=3, M=1, f=lambda s, u, h: cat(s[:, 1], -g - c * s[:, 1] + b * u[:, 0], (s[:, 0] - s[:, 2]) / t), after=after, lo=np.array([.1, -1, 0]), hi=np.array([1.8, 1, 1.5]), nsub=48)


@fam("E", "fire_reset")
def firing(r):
    n = 3
    a, W, b, B = U(r, .2, .8, n), U(r, .1, .5, n, n) * sg(r, n, n) * (1 - np.eye(n)), U(r, .2, .7, n), drive(r, n, 2, 1, .5, 1.2)

    def after(o, s, x, q):
        k = s[:, :n] > 1
        s[:, :n] = np.where(k, 0.0, s[:, :n] + k.astype(float) @ W.T)
        return s
    return dict(D=n, N=n, M=2, f=lambda s, u, h: -a * s + b + u @ B.T, after=after, lo=np.full(n, -.5), hi=np.full(n, .95))


@fam("E", "relay")
def relay(r):
    hi, lo, k, q, o, c = U(r, .5, .9), U(r, -.1, .3), U(r, .3, .8), U(r, 1, 2), U(r, .2, .6), U(r, .3, .8)

    def after(a, s, x, w):
        s[:, 2] = np.where(s[:, 0] < lo, 1.0, np.where(s[:, 0] > hi, 0.0, s[:, 2]))
        return s
    return dict(D=3, N=2, M=1, rest=np.zeros(1), f=lambda s, u, h: cat(-k * (s[:, 0] - s[:, 1]) + q * s[:, 2] - o, c * (s[:, 0] - s[:, 1]) + u[:, 0], 0 * s[:, 2]), after=after, lo=np.full(2, -.8), hi=np.full(2, 1.4))


@fam("E", "dry_friction")
def stick(r):
    k, m, c, w = U(r, .5, 1.5, 2), U(r, .2, .6, 2), U(r, .02, .2), U(r, 1, 2)

    def f(s, u, h):
        x, v = s[:, :2], s[:, 2:]
        push = -k * x + cat(w * u[:, 0], .6 * (x[:, 0] - x[:, 1]))
        return np.concatenate([v, push - m * np.tanh(v / .05) - c * v], 1)
    return dict(D=4, N=4, M=1, f=f, lo=np.full(4, -1.2), hi=np.full(4, 1.2), nsub=16)


@fam("E", "one_way")
def valves(r):
    n = 4
    K, p, B, d = np.triu(U(r, .6, 2, n, n), 1) * np.triu(r.random((n, n)) < .7, 1), U(r, .0, .3), drive(r, n, 2), U(r, .05, .3)
    K[0, 1], K[1, 2], K[2, 3] = U(r, .6, 2, 3)

    def f(s, u, h):
        q = K * np.clip(s[:, :, None] - s[:, None] - p, 0, None)
        return q.sum(1) - q.sum(2) - d * s + u @ B.T
    return dict(D=n, N=n, M=2, f=f, lo=np.full(n, -1.2), hi=np.full(n, 1.2))


# ---- F chance ---------------------------------------------------------------------------------------------------------------------------------------------------------
@fam("F", "state_noise")
def geometric(r):
    n = 3
    a, C, z, B = U(r, .3, 1, n), U(r, .2, .8, n, n) * sg(r, n, n) * (1 - np.eye(n)), U(r, .1, .3, n), drive(r, n, 2)
    return dict(D=n, N=n, M=2, f=lambda s, u, h: -a * s + s @ C.T + u @ B.T, noise=lambda s: z * np.abs(s), lo=np.full(n, -1.3), hi=np.full(n, 1.3))


@fam("F", "switching_drift")
def telegraph(r):
    a, g, p, b = U(r, .3, 1, 3), U(r, .6, 1.4, 3) * sg(r, 3), U(r, .05, .25), U(r, .5, 1.2)

    def after(o, s, x, q):
        s[:, 3] = np.where(q[:, 0] < p * x, -s[:, 3], s[:, 3])
        return s
    return dict(D=4, N=3, M=1, rest=np.ones(1), f=lambda s, u, h: np.concatenate([-a * s[:, :3] + g * s[:, 3:] + np.outer(u[:, 0], [b, 0, 0]), 0 * s[:, 3:]], 1), after=after, chance=True, lo=np.full(3, -1.2), hi=np.full(3, 1.2))


@fam("F", "common_cause")
def commoncause(r):
    n = 4
    a, g, t, z, B = U(r, .3, 1, n), U(r, .5, 1.4, n) * sg(r, n), U(r, .6, 2), U(r, .3, .7), drive(r, n, 2)
    return dict(D=n + 1, N=n, M=2, rest=np.zeros(1), f=lambda s, u, h: np.concatenate([-a * s[:, :n] + g * s[:, n:] + u @ B.T, -s[:, n:] / t], 1), noise=lambda s: np.concatenate([0 * s[:, :n], 0 * s[:, n:] + z], 1),
                lo=np.full(n, -1.2), hi=np.full(n, 1.2))


# ---- H computation -------------------------------------------------------------------------------------------------------------------------------------------------------
@fam("H", "gradient_steps")
def descent(r):
    n = 3
    Q = np.linalg.qr(r.normal(size=(n, n)))[0]
    A = Q @ np.diag(np.exp(U(r, np.log(.15), np.log(1.6), n))) @ Q.T
    b, e = U(r, -.6, .6, n), U(r, .15, .4)
    return dict(D=n, N=n, M=1, map=lambda s, u: s - e * np.exp(1.2 * u[:, :1]) * (s @ A - b), lo=np.full(n, -1.5), hi=np.full(n, 1.5))


@fam("H", "momentum_steps")
def heavyball(r):
    a, e, m, c = U(r, .5, 1.5, 2), U(r, .05, .2), U(r, .6, .9), U(r, -.3, .3, 2)

    def step(s, u):
        x, v = s[:, :2], s[:, 2:]
        g = a * (x ** 3 - x) + c + .3 * x[:, ::-1]
        w = m * (1 + .1 * u[:, 1:]) * v - e * np.exp(u[:, :1]) * g
        return np.concatenate([x + w, w], 1)
    return dict(D=4, N=4, M=2, map=step, lo=np.array([-1.5, -1.5, -.3, -.3]), hi=np.array([1.5, 1.5, .3, .3]))


@fam("H", "softmax_share")
def scheduler(r):
    n = int(r.integers(3, 5))
    c, d, w, B = U(r, 1.5, 3), U(r, .4, 1.2, n), U(r, .8, 2, n), drive(r, n, 2, 1, .8, 1.6)

    def f(s, u, h):
        z = w * s + u @ B.T
        p = np.exp(z - z.max(1, keepdims=True))
        return .35 - c * p / p.sum(1, keepdims=True) * s / (.3 + np.abs(s)) + .5 * (d - .4)
    return dict(D=n, N=n, M=2, f=f, after=lambda a, s, x, q: np.clip(s, 0, 9), lo=np.zeros(n), hi=np.full(n, 1.8))


@fam("H", "normalised_iteration")
def powerit(r):
    n = 3
    A = r.normal(size=(n, n))
    A = (A + A.T) / 2 + np.eye(n) * U(r, .3, 1.2)
    b = U(r, .3, .8, n)

    def step(s, u):
        z = s @ A + b * u[:, :1]
        return z / (np.sqrt((z ** 2).sum(1, keepdims=True)) + .3)
    return dict(D=n, N=n, M=1, map=step, lo=np.full(n, -1.2), hi=np.full(n, 1.2))


# ---- development families: operators that no practice family has -----------------------------------------------------------------------------------------------------------
@fam("B", "three_way_gate", "dev")
def gate3(r):
    n = 4
    K, w, t, B, d = _pairs(r, n, .5) * U(r, .8, 2.4, n, n), U(r, .15, .4), U(r, .1, .6), drive(r, n, 2), U(r, .1, .4)
    K = np.triu(K, 1) + np.triu(K, 1).T
    g = int(r.integers(n))
    return dict(D=n, N=n, M=2, f=lambda s, u, h: (K * (s[:, None] - s[:, :, None])).sum(2) / (1 + np.exp(-(s[:, g:g + 1] - t) / w)) - d * s + u @ B.T, lo=np.full(n, -1.4), hi=np.full(n, 1.4))


@fam("A", "extinction_threshold", "dev")
def allee(r):
    a, k, c, B = U(r, .25, .6, 3), U(r, 1.4, 2.2, 3), U(r, .5, 1.4, 3), drive(r, 3, 2, 1, .2, .7)
    return dict(D=3, N=3, M=2, f=lambda s, u, h: c * s * (s - a) * (k - s) - .3 * s * s[:, [1, 2, 0]] + u @ B.T, after=lambda a_, s, x, q: np.clip(s, 0, 9), lo=np.zeros(3), hi=np.full(3, 2.))


@fam("C", "state_dependent_delay", "dev")
def vardelay(r):
    t0, t1, a, g, B = U(r, .4, .8), U(r, .5, 1.4), U(r, .3, .9, 3), U(r, .8, 1.8, 3) * sg(r, 3), drive(r, 3, 2)
    return dict(D=3, N=3, M=2, lag=t0 + 2.4 * t1, f=lambda s, u, h: -a * s + g * np.tanh(h(t0 + t1 * np.clip(np.abs(s[:, 0]), 0, 2))[:, [1, 2, 0]]) + u @ B.T, lo=np.full(3, -1.2), hi=np.full(3, 1.2))


@fam("E", "irreversible_break", "dev")
def fuse(r):
    c, K, B, d = U(r, .7, 1.2), U(r, .8, 2, 3), drive(r, 4, 2, 1, .8, 1.6), U(r, .1, .4)

    def f(s, u, h):
        q = K * (s[:, 1:4] - s[:, :3]) * cat(s[:, 4], np.ones(len(s)), np.ones(len(s)))
        z = -d * s[:, :4] + u @ B.T
        z[:, :3] += q
        z[:, 1:4] -= q
        return np.concatenate([z, 0 * s[:, 4:]], 1)

    def after(o, s, x, q):
        s[:, 4] = np.where(np.abs(K[0] * (s[:, 1] - s[:, 0])) > c, 0.0, s[:, 4])
        return s
    return dict(D=5, N=4, M=2, rest=np.ones(1), f=f, after=after, lo=np.full(4, -1), hi=np.full(4, 1.))


@fam("D", "moving_boundary", "dev")
def melt(r):
    k, L, q, d = U(r, .4, 1.2, 2), U(r, .4, 1), U(r, .8, 1.6), U(r, .05, .3)

    def f(s, u, h):
        T, w, z = s[:, 0], np.clip(s[:, 1], 0, None), s[:, 2]
        melt = np.where(w > 0, np.clip(T - .3, 0, None) * k[0], 0.0)
        return cat(q * u[:, 0] - d * T - melt + .4 * (z - T), -melt / L, .4 * (T - z) - k[1] * z * w)
    return dict(D=3, N=3, M=1, f=f, after=lambda o, s, x, q_: np.concatenate([s[:, :1], np.clip(s[:, 1:2], 0, None), s[:, 2:]], 1), lo=np.array([-1, 0, -1.]), hi=np.array([1.4, 1.2, 1.]))


@fam("F", "chance_gate", "dev")
def burst(r):
    a, g, p, d, b = U(r, .4, 1, 3), U(r, 1, 2.2, 3), U(r, .3, .9), U(r, .4, 1.2), U(r, .5, 1.1)

    def after(o, s, x, q):
        on, off = q[:, 0] < p * x / (1 + np.exp(-4 * s[:, 0])), q[:, 0] < d * x
        s[:, 3] = np.where(s[:, 3] > .5, np.where(off, 0.0, 1.0), np.where(on, 1.0, 0.0))
        return s
    return dict(D=4, N=3, M=1, rest=np.zeros(1), chance=True, f=lambda s, u, h: np.concatenate([-a * s[:, :3] + g * s[:, 3:] * np.array([0, 1, 1.]) + np.outer(u[:, 0], [b, 0, 0]), 0 * s[:, 3:]], 1), after=after,
                lo=np.full(3, -1.2), hi=np.full(3, 1.2))


@fam("H", "quotient_iteration", "dev")
def rootfinder(r):
    a, c, w = U(r, .5, 3, 3), U(r, .1, .5), U(r, .5, 1)
    return dict(D=3, N=3, M=1, map=lambda s, u: s + w * np.exp(.5 * u[:, :1]) * .5 * (a / (s + .15) - s) + c * (s[:, [1, 2, 0]] - s) * .5, after1=lambda s: np.clip(s, .02, 9), lo=np.full(3, .15), hi=np.full(3, 3.))


@fam("G", "integral_control", "dev")
def controller(r):
    kp, ki, a, g, d = U(r, .5, 2), U(r, .3, 1.5), U(r, .3, 1), U(r, .6, 1.4), U(r, .4, 1)

    def f(s, u, h):
        e = u[:, 0] - s[:, 0]
        act = np.clip(kp * e + s[:, 2], -1.2, 1.2)
        return cat(-a * s[:, 0] + g * act + d * s[:, 1] * .5, u[:, 1] - .6 * s[:, 1], ki * e)
    return dict(D=3, N=2, M=2, rest=np.zeros(1), f=f, lo=np.full(2, -1.2), hi=np.full(2, 1.2))


# ---- confirmation families: never run for a learner before the freeze ------------------------------------------------------------------------------------------------------
@fam("A", "minimum", "confirm")
def liebig(r):
    m, d, k, B = U(r, 1, 2.4), U(r, .2, .6), U(r, .4, 1, 2), U(r, .4, 1, 2)

    def f(s, u, h):
        g = m * np.minimum(s[:, 0], s[:, 1]) * s[:, 2]
        return cat(k[0] - g - .3 * s[:, 0] + B[0] * u[:, 0], k[1] - g - .3 * s[:, 1] + B[1] * u[:, 1], g - d * s[:, 2])
    return dict(D=3, N=3, M=2, f=f, after=lambda a, s, x, q: np.clip(s, 0, 9), lo=np.full(3, .05), hi=np.full(3, 1.8))


@fam("A", "ratio", "confirm")
def ratio(r):
    a, b, e, d, B = U(r, .6, 1.6), U(r, 1, 2.4), U(r, .4, .9), U(r, .2, .7), drive(r, 3, 2, 1, .2, .6)

    def f(s, u, h):
        q = b * s[:, 0] * s[:, 1] / (s[:, 0] + s[:, 1] + .05)
        return cat(a * s[:, 0] * (1 - s[:, 0] / 2) - q, e * q - d * s[:, 1], .5 * (s[:, 1] - s[:, 2])) + u @ B.T
    return dict(D=3, N=3, M=2, f=f, after=lambda a_, s, x, q: np.clip(s, 0, 9), lo=np.full(3, .05), hi=np.full(3, 1.8))


@fam("B", "maximum", "confirm")
def leader(r):
    n = 4
    a, g, B = U(r, .3, .9, n), U(r, .5, 1.4, n), drive(r, n, 2)
    return dict(D=n, N=n, M=2, f=lambda s, u, h: -a * s + g * (s.max(1, keepdims=True) - s) + u @ B.T, lo=np.full(n, -1.3), hi=np.full(n, 1.3))


@fam("C", "memory_of_maximum", "confirm")
def scar(r):
    a, g, k, B = U(r, .4, 1.1, 3), U(r, .8, 1.8, 2), U(r, 1, 3), U(r, .9, 1.7)

    def after(o, s, x, q):
        s[:, 3] = np.maximum(s[:, 3], np.abs(s[:, 0]))
        return s
    return dict(D=4, N=3, M=1, rest=np.zeros(1), f=lambda s, u, h: np.concatenate([cat(-a[0] * s[:, 0] + B * u[:, 0], -a[1] * s[:, 1] + g[0] * s[:, 0] / (1 + k * s[:, 3] ** 2), -a[2] * s[:, 2] + g[1] * s[:, 3]), 0 * s[:, 3:]], 1), after=after,
                lo=np.full(3, -1.2), hi=np.full(3, 1.2))


@fam("D", "threshold_flow", "confirm")
def bingham(r):
    n = 4
    K, y, B, d = U(r, .8, 2, 3), U(r, .2, .6), drive(r, n, 2), U(r, .05, .3)

    def f(s, u, h):
        g = s[:, 1:] - s[:, :-1]
        q = K * np.sign(g) * np.clip(np.abs(g) - y, 0, None)
        z = -d * s + u @ B.T
        z[:, :-1] += q
        z[:, 1:] -= q
        return z
    return dict(D=n, N=n, M=2, f=f, lo=np.full(n, -1.3), hi=np.full(n, 1.3))


@fam("E", "conditional_link", "confirm")
def confidence(r):
    n = 4
    e, k, B = U(r, .4, .9), U(r, .6, 1.8), drive(r, n, 2)

    def f(s, u, h):
        g = s[:, None] - s[:, :, None]
        return k * (g * (np.abs(g) < e)).sum(2) - .1 * s + u @ B.T
    return dict(D=n, N=n, M=2, f=f, lo=np.full(n, -1.4), hi=np.full(n, 1.4))


@fam("G", "phase_coupling", "confirm")
def phases(r):
    n = 4
    K, w, B = U(r, .3, 1.4, n, n) * (1 - np.eye(n)), U(r, -.5, .5, n), drive(r, n, 2)
    return dict(D=n, N=n, M=2, f=lambda s, u, h: w + (K * np.sin(s[:, None] - s[:, :, None])).sum(2) + u @ B.T, lo=np.full(n, -2.5), hi=np.full(n, 2.5))


@fam("G", "limited_service", "confirm")
def queues(r):
    c, b, k = U(r, .4, 1.1, 3), U(r, .5, 1.2), U(r, .1, .3)

    def f(s, u, h):
        o = c * (1 - np.exp(-np.clip(s, 0, None) / k)) * cat(np.ones(len(s)), 1 + .5 * u[:, 1], np.ones(len(s)))
        return cat(b * (1 + u[:, 0]) / 2 - o[:, 0], o[:, 0] - o[:, 1], o[:, 1] - o[:, 2])
    return dict(D=3, N=3, M=2, f=f, after=lambda a, s, x, q: np.clip(s, 0, 9), lo=np.zeros(3), hi=np.full(3, 1.8))


@fam("G", "cost_routing", "confirm")
def routes(r):
    b, k, q, d = U(r, 2, 6), U(r, .5, 1.5, 3), U(r, .8, 1.6), U(r, .4, 1, 3)

    def f(s, u, h):
        w = -b * k * s
        w[:, 0] += 2 * u[:, 1]
        p = np.exp(w - w.max(1, keepdims=True))
        return q * (1 + u[:, :1]) / 2 * p / p.sum(1, keepdims=True) - d * s
    return dict(D=3, N=3, M=2, f=f, lo=np.zeros(3), hi=np.full(3, 1.5))


@fam("G", "threshold_units", "confirm")
def settling(r):
    n = 4
    W, t, B = r.normal(0, 1.4, (n, n)) * (1 - np.eye(n)), U(r, .4, 1, n), drive(r, n, 2)
    W = (W + W.T) / 2
    return dict(D=n, N=n, M=2, f=lambda s, u, h: (-s + np.tanh(3 * s) @ W.T + u @ B.T) * t, lo=np.full(n, -1.3), hi=np.full(n, 1.3))


@fam("H", "error_driven_rate", "confirm")
def adaptive(r):
    n = 2
    a, m, e, c = np.exp(U(r, np.log(.3), np.log(2), n)), U(r, .8, .95), U(r, .1, .3), U(r, -.5, .5, n)

    def step(s, u):
        g = a * (s[:, :n] - c)
        v = m * s[:, n:] + (1 - m) * g ** 2
        return np.concatenate([s[:, :n] - e * np.exp(u[:, :1]) * g / (np.sqrt(np.clip(v, 0, None)) + .1), v], 1)
    return dict(D=2 * n, N=2 * n, M=1, map=step, lo=np.array([-1.5, -1.5, 0, 0]), hi=np.array([1.5, 1.5, 1, 1.]))


@fam("F", "noise_level_hidden", "confirm")
def turbulence(r):
    n, t, a, z, B = 3, U(r, .5, 2), U(r, .4, 1, 3), U(r, .2, .5, 3), drive(r, 3, 2)
    C = U(r, .2, .8, n, n) * sg(r, n, n) * (1 - np.eye(n))
    return dict(D=4, N=3, M=2, rest=np.full(1, .2), f=lambda s, u, h: np.concatenate([-a * s[:, :3] + np.tanh(s[:, :3]) @ C.T + u @ B.T, ((np.abs(s[:, :3]).mean(1) - s[:, 3]) / t)[:, None]], 1),
                noise=lambda s: np.concatenate([z * np.abs(s[:, 3:]), 0 * s[:, 3:]], 1), lo=np.full(3, -1.3), hi=np.full(3, 1.3))
