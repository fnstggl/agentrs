"""Twelve kinds of mechanisms for the confirmation of E18, written after its freeze (FREEZE_E18.json). No learner, no training set and no development exam ever saw them. Importing this module registers them under the split "later"."""
from __future__ import annotations

import numpy as np

from . import labs as L

NEW = {}


def new(cls, ops):
    def deco(fn):
        assert fn.__name__ not in L.REG
        NEW[fn.__name__] = {"make": fn, "cls": cls, "ops": ops, "split": "later"}
        return fn
    return deco


U = lambda r, a, b, *n: r.uniform(a, b, n or None)
sg = lambda r, *n: r.choice([-1.0, 1.0], n or None)
cat = lambda *a: np.stack(a, 1)
box = lambda n, a=-1.2, b=1.2: dict(lo=np.full(n, a), hi=np.full(n, b))


# ---- smooth ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@new("A", "product_stops_its_maker")
def ferment(r):
    """Yeast eats sugar and is poisoned by the alcohol it makes."""
    g, k, m, y, b, w = U(r, 1.2, 2.4), U(r, .2, .6), U(r, .9, 1.6), U(r, .6, 1.1), U(r, .3, .7), U(r, .05, .2)

    def f(s, u, h):
        x, z, p = np.maximum(s, 0).T
        q = g * x * z / (k + z) * np.maximum(1 - p / m, 0)
        return cat(q - w * x, -y * q + b * np.maximum(u[:, 0], 0) * (1.6 - z), y * q - .5 * np.maximum(u[:, 1], 0) * p - w * p)
    return dict(D=3, N=3, M=2, f=f, lo=np.array([.1, .3, .02]), hi=np.array([.8, 1.6, 1.]))


@new("A", "inverse_square_of_the_gap")
def maglev(r):
    """A ball under a magnet: the pull goes with current squared over gap squared, a spring keeps it from sticking."""
    k, d, c, b, g = U(r, .25, .6), U(r, .5, 1.), U(r, 1.2, 2.2), U(r, .8, 1.4), U(r, .6, 1.4)
    return dict(D=3, N=3, M=1, f=lambda s, u, h: cat(s[:, 1], k * s[:, 2] ** 2 / (np.maximum(1.6 - s[:, 0], .3)) ** 2 - g * s[:, 0] - d * s[:, 1], c * (b * (1 + u[:, 0]) - s[:, 2])), lo=np.array([-1., -.8, .2]), hi=np.array([.9, .8, 1.8]))


@new("A", "comfortable_distance")
def carfollow(r):
    """Two cars follow a leader; each wants the speed that suits its gap."""
    a, v, w, b = U(r, .8, 1.8, 2), U(r, .7, 1.2), U(r, .3, .7), U(r, .4, .8)
    want = lambda g: v * (np.tanh((g - 1) / w) + np.tanh(1 / w)) / (1 + np.tanh(1 / w))

    def f(s, u, h):
        g1, g2, v1, v2 = s.T
        return cat(.5 * v + b * u[:, 0] - v1, v1 - v2, a[0] * (want(g1) - v1), a[1] * (want(g2) - v2))
    return dict(D=4, N=4, M=1, f=f, lo=np.array([.3, .3, .1, .1]), hi=np.array([1.9, 1.9, 1., 1.]))


@new("A", "attraction_far_repulsion_near")
def flock(r):
    """Two bodies that seek each other from afar and avoid each other when near."""
    a, l, d, b, k = U(r, 1.5, 3), U(r, .3, .55), U(r, .5, 1.), U(r, .8, 1.5, 2), U(r, .15, .4)

    def f(s, u, h):
        z = s[:, 0] - s[:, 2]
        q = a * z * (np.exp(-(z / l) ** 2) * 2 - np.exp(-(z / (3 * l)) ** 2))
        return cat(s[:, 1], q - d * s[:, 1] - k * s[:, 0] + b[0] * u[:, 0], s[:, 3], -q - d * s[:, 3] - k * s[:, 2] + b[1] * u[:, 1])
    return dict(D=4, N=4, M=2, f=f, **box(4, -1., 1.))


@new("A", "force_by_length_and_speed")
def muscle(r):
    """A muscle pulls best at middle length and less the faster it shortens; it is switched on slowly and fights a load."""
    p, w, v, k, d, t = U(r, 2, 3.4), U(r, .5, .9), U(r, .8, 1.6), U(r, .8, 1.6), U(r, .3, .7), U(r, .3, .8)

    def f(s, u, h):
        x, y, a = s.T
        return cat(y, -p * a * np.exp(-(x / w) ** 2) * (1 + np.tanh(y / v)) - k * (x - .6) - d * y, (np.clip(u[:, 0], 0, 1) + .05 - a) / t)
    return dict(D=3, N=3, M=1, f=f, lo=np.array([-1., -.8, .02]), hi=np.array([1.2, .8, .9]))


# ---- turning points -------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@new("E", "surface_that_changes_its_mirror")
def icealbedo(r):
    """Ice reflects light: cold makes ice, ice makes cold; the ice follows slowly."""
    q, a, e, t, b, w = U(r, 1.4, 2.2), U(r, .7, 1.1), U(r, .5, .9), U(r, .8, 2.), U(r, .5, .9), U(r, .08, .2)
    return dict(D=2, N=2, M=1, f=lambda s, u, h: cat(q * (1 - a * s[:, 1]) - q / 2 + b * u[:, 0] - e * s[:, 0] - .15 * s[:, 0] ** 3, (1 / (1 + np.exp(np.clip(s[:, 0] / w, -40, 40))) - s[:, 1]) / t), lo=np.array([-1.3, .02]), hi=np.array([1.3, .98]))


@new("E", "starts_high_stops_low")
def siphon(r):
    """A siphon begins to run when the tank is nearly full and stops only when it is nearly empty; whether it runs is hidden."""
    a, z, q, b, l = U(r, .9, 1.2), U(r, .2, .4), U(r, 1.2, 2.2), U(r, .7, 1.2), U(r, .4, .9)

    def after(o, s, x, p):
        s[:, 2] = np.where(s[:, 0] > a, 1.0, np.where(s[:, 0] < z, 0.0, s[:, 2]))
        return s
    return dict(D=3, N=2, M=1, rest=np.zeros(1), f=lambda s, u, h: cat(b * (.6 + .5 * u[:, 0]) - q * s[:, 2] * np.sqrt(np.maximum(s[:, 0], 0)), q * s[:, 2] * np.sqrt(np.maximum(s[:, 0], 0)) - l * s[:, 1], 0 * s[:, 2]), after=after,
                lo=np.array([.1, .05]), hi=np.array([1.1, 1.5]))


@new("E", "end_stop_of_the_actuator")
def windup(r):
    """A controller sums up its error while its valve is already at the stop; the sum is hidden."""
    k, i, c, d, a = U(r, 1, 2), U(r, .8, 1.8), U(r, .35, .7), U(r, .5, 1.), U(r, 1., 1.8)

    def f(s, u, h):
        e = u[:, 0] - s[:, 0]
        v = np.clip(k * e + i * s[:, 2], -c, c)
        return cat(a * s[:, 1] - d * s[:, 0], 2.5 * (v - s[:, 1]), e)
    return dict(D=3, N=2, M=1, rest=np.zeros(1), f=f, **box(2, -1., 1.))


# ---- hidden stores ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@new("C", "charge_that_comes_back")
def twowells(r):
    """A battery with a second, hidden store: after a heavy load the voltage recovers by itself."""
    c, k, b, h0, g = U(r, .35, .65), U(r, .3, .9), U(r, .6, 1.1), U(r, .5, 1.), U(r, .8, 1.6)

    def f(s, u, h):
        q = k * (s[:, 2] - s[:, 0])
        i = b * np.maximum(u[:, 0], 0) * s[:, 0] / (.2 + np.maximum(s[:, 0], 0))
        return cat((q - i + .3 * np.maximum(-u[:, 0], 0) * (1.4 - s[:, 0])) / c, g * (i - h0 * s[:, 1]), -q / (1 - c))
    return dict(D=3, N=2, M=1, rest=np.full(1, 1.), f=f, lo=np.array([.2, .02]), hi=np.array([1.4, 1.]))


@new("C", "tiring_rivals")
def rivalry(r):
    """Two nerve groups suppress each other; the winner tires, unseen, and loses."""
    w, k, t, a, b = U(r, 1.8, 3), U(r, 1.2, 2.2), U(r, 1.5, 3), U(r, 4, 7), U(r, .3, .6)
    S = lambda x: 1 / (1 + np.exp(-a * (x - .3)))
    return dict(D=4, N=2, M=2, rest=np.zeros(2), f=lambda s, u, h: cat(2 * (S(.8 + b * u[:, 0] - w * s[:, 1] - k * s[:, 2]) - s[:, 0]), 2 * (S(.8 + b * u[:, 1] - w * s[:, 0] - k * s[:, 3]) - s[:, 1]), (s[:, 0] - s[:, 2]) / t, (s[:, 1] - s[:, 3]) / t), lo=np.full(2, .02), hi=np.full(2, .98))


# ---- switching parts ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@new("F", "largest_takes_all")
def auction(r):
    """Three bidders share one stream; almost all of it goes to whoever stands highest."""
    a, d, q, b = U(r, 3, 6), U(r, .4, .8, 3), U(r, 1., 1.8), U(r, .5, 1., 2)

    def f(s, u, h):
        z = np.exp(a * (s - s.max(1, keepdims=True)))
        p = q * z / z.sum(1, keepdims=True)
        return cat(p[:, 0] - d[0] * s[:, 0] + b[0] * u[:, 0], p[:, 1] - d[1] * s[:, 1] + b[1] * u[:, 1], p[:, 2] - d[2] * s[:, 2])
    return dict(D=3, N=3, M=2, f=f, lo=np.full(3, 0.), hi=np.full(3, 1.6))


@new("F", "grip_that_lets_go")
def ratchet(r):
    """Slides easily one way and hardly at all the other; a spring drags a second body along."""
    m, e, k, b, d = U(r, .15, .4), U(r, 2.5, 5), U(r, .8, 1.8), U(r, 1.2, 2.2), U(r, .3, .8)
    z = sg(r)

    def f(s, u, h):
        F = b * u[:, 0] - k * (s[:, 0] - s[:, 1])
        return cat(F * np.where(z * F > 0, 1 / (m + d), 1 / e), k * (s[:, 0] - s[:, 1]) - d * s[:, 1] - .5 * s[:, 2], s[:, 1] - .8 * s[:, 2])
    return dict(D=3, N=3, M=1, f=f, **box(3))


L.REG.update(NEW)
