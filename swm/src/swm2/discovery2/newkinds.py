"""Kinds of mechanisms for the second confirmation (E14), written after its freeze. No learner, no training set and no development exam ever saw them. Importing this module registers them under the split "fresh"."""
from __future__ import annotations

import numpy as np

from . import labs as L

NEW = {}


def new(cls, ops):
    def deco(fn):
        assert fn.__name__ not in L.REG
        NEW[fn.__name__] = {"make": fn, "cls": cls, "ops": ops, "split": "fresh"}
        return fn
    return deco


U = lambda r, a, b, *n: r.uniform(a, b, n or None)
sg = lambda r, *n: r.choice([-1.0, 1.0], n or None)
cat = lambda *a: np.stack(a, 1)
box = lambda n, a=-1.2, b=1.2: dict(lo=np.full(n, a), hi=np.full(n, b))


# ---- smooth ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@new("A", "preference_follows_abundance")
def switchprey(r):
    """A predator that eats what is common: the share of each prey in the diet depends on the ratio of the two."""
    g, c, m, e, b, p = U(r, .6, 1.3, 2), U(r, .9, 1.8), U(r, .3, .7), U(r, .5, .9), U(r, .3, .7, 2), U(r, 1.5, 3)

    def f(s, u, h):
        x = np.maximum(s, 1e-3)
        q = x[:, 0] ** p / (x[:, 0] ** p + x[:, 1] ** p)
        return cat(x[:, 0] * (g[0] * (1 - x[:, 0]) - c * q * x[:, 2] + b[0] * u[:, 0]), x[:, 1] * (g[1] * (1 - x[:, 1]) - c * (1 - q) * x[:, 2] + b[1] * u[:, 1]), x[:, 2] * (e * c * (q * x[:, 0] + (1 - q) * x[:, 1]) - m))
    return dict(D=3, N=3, M=2, f=f, lo=np.full(3, .1), hi=np.full(3, 1.4))


@new("A", "quotient_of_thrust_and_mass")
def rocket(r):
    """Thrust uses up the mass it has to move."""
    k, d, b, g = U(r, .25, .6), U(r, .1, .4), U(r, .8, 1.6), U(r, .1, .4)
    return dict(D=3, N=3, M=2, f=lambda s, u, h: cat(s[:, 1], (b * u[:, 0] - d * s[:, 1] - g * s[:, 0]) / np.maximum(s[:, 2], .15), -k * np.abs(u[:, 0]) * (s[:, 2] > .15) + .5 * np.maximum(u[:, 1], 0) * (1.6 - s[:, 2])),
                lo=np.array([-1., -1., .3]), hi=np.array([1., 1., 1.6]))


@new("A", "stimulated_emission")
def laser(r):
    """Light grows only from light and from pumped atoms, both used up together."""
    k, g, a, p, b = U(r, .6, 1.2), U(r, 1, 2), U(r, .2, .5), U(r, .5, 1.1), U(r, .5, 1)
    return dict(D=3, N=3, M=1, f=lambda s, u, h: cat(s[:, 0] * (g * s[:, 1] - k) + .02, p + b * u[:, 0] - a * s[:, 1] - g * s[:, 1] * s[:, 0], .8 * (s[:, 0] - s[:, 2])), lo=np.full(3, .05), hi=np.full(3, 1.6))


@new("A", "rotating_frame")
def turntable(r):
    """A mass on a turntable whose speed is set by the actuator."""
    w, b, d, k = U(r, .3, .8), U(r, .5, 1.1), U(r, .3, .7), U(r, 1.2, 2.4)

    def f(s, u, h):
        o = w + b * u[:, 0]
        x, y, p, q = s.T
        return cat(p, q, 2 * o * q + (o ** 2 - k) * x - d * p, -2 * o * p + (o ** 2 - k) * y - d * q)
    return dict(D=4, N=4, M=1, f=f, **box(4, -1., 1.))


@new("A", "optimum_that_follows")
def acclimate(r):
    """Growth is best at a temperature that itself creeps towards what the organism is used to."""
    t, w, g, d, b, z = U(r, 1.5, 3.5), U(r, .35, .7), U(r, 1.2, 2), U(r, .4, .8), U(r, .9, 1.5), U(r, .5, 1)
    return dict(D=3, N=2, M=1, rest=np.zeros(1), f=lambda s, u, h: cat(z * (b * u[:, 0] - s[:, 0]), g * np.exp(-((s[:, 0] - s[:, 2]) / w) ** 2) - d * s[:, 1], (s[:, 0] - s[:, 2]) / t), lo=np.array([-1.2, .1]), hi=np.array([1.2, 2.]))


# ---- hidden past -----------------------------------------------------------------------------------------------------------------------------------------------------------------------
@new("C", "play_between_parts")
def backlash(r):
    """A gear with play: the driven part moves only when the gap is taken up."""
    w, a, b, k, d = U(r, .25, .5), U(r, .5, 1.1), U(r, 1, 1.8), U(r, 1.5, 3), U(r, .6, 1.2)

    def after(o, s, x, q):
        s[:, 2] = np.clip(s[:, 2], s[:, 0] - w, s[:, 0] + w)
        return s
    return dict(D=3, N=2, M=1, rest=np.zeros(1), f=lambda s, u, h: cat(-a * s[:, 0] + b * u[:, 0], k * (s[:, 2] - s[:, 1]) * d, 0 * s[:, 2]), after=after, **box(2, -1.1, 1.1))


@new("C", "structure_broken_by_motion")
def thixotropy(r):
    """A paste that stiffens at rest and thins when stirred."""
    b, t, k, c, g = U(r, 1.2, 2.2), U(r, 1.5, 4), U(r, 1.5, 4), U(r, 1.2, 2.5), U(r, .4, .9)
    return dict(D=3, N=2, M=1, rest=np.full(1, .8), f=lambda s, u, h: cat(b * u[:, 0] - (.25 + c * s[:, 2]) * s[:, 0] + g * (s[:, 1] - s[:, 0]), g * (s[:, 0] - s[:, 1]) - (.25 + c * s[:, 2]) * s[:, 1], (1 - s[:, 2]) / t - k * np.abs(s[:, 0]) * s[:, 2]), **box(2))


# ---- transport -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@new("D", "competition_for_a_carrier")
def carrier(r):
    """Two substances cross a membrane on the same carriers and get into each other's way."""
    v, k, e, b = U(r, 1.2, 2.4), U(r, .15, .5, 2), U(r, .1, .3, 2), U(r, .4, .8, 2)

    def f(s, u, h):
        x = np.maximum(s, 0)
        q = lambda a, c: v * (a / k[0]) / (1 + a / k[0] + c / k[1]), lambda a, c: v * (c / k[1]) / (1 + a / k[0] + c / k[1])
        j, l = q[0](x[:, 0], x[:, 1]) - q[0](x[:, 2], x[:, 3]), q[1](x[:, 0], x[:, 1]) - q[1](x[:, 2], x[:, 3])
        return cat(-j + b[0] * np.maximum(u[:, 0], 0) - e[0] * x[:, 0], -l + b[1] * np.maximum(u[:, 1], 0) - e[1] * x[:, 1], j - e[0] * x[:, 2], l - e[1] * x[:, 3])
    return dict(D=4, N=4, M=2, f=f, lo=np.full(4, .02), hi=np.full(4, 1.5))


@new("D", "rate_through_the_surface")
def droplet(r):
    """Drops evaporate through their surface into air that fills up."""
    k, c, v, b = U(r, .15, .35, 2), U(r, .8, 1.8, 2), U(r, .2, .5), U(r, .3, .8)

    def f(s, u, h):
        z = np.maximum(s, 1e-3)
        o = k * np.sqrt(z[:, :2]) * (1 - z[:, 2:3]) * (z[:, :2] > .01)
        return cat(-o[:, 0], -o[:, 1], c[0] * o[:, 0] + c[1] * o[:, 1] - (v + b * u[:, 0]) * z[:, 2])
    return dict(D=3, N=3, M=1, f=f, lo=np.array([.3, .3, .02]), hi=np.array([1.8, 1.8, .9]))


@new("D", "conducts_one_way_and_stores")
def rectifier(r):
    """A ladder of one-way valves and stores, pumped by an alternating drive."""
    g, d, b, l = U(r, 1.5, 3.5, 3), U(r, .05, .2), U(r, 1.2, 2.2), U(r, .1, .35)

    def f(s, u, h):
        q1, q2 = g[0] * np.maximum(s[:, 0] - s[:, 1] - d, 0), g[1] * np.maximum(s[:, 1] - s[:, 2] - d, 0)
        return cat(b * u[:, 0] - .8 * s[:, 0] - q1, q1 - q2 - l * s[:, 1], q2 - l * s[:, 2])
    return dict(D=3, N=3, M=1, f=f, **box(3))


# ---- events ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@new("E", "kick_at_every_turn")
def tideclock(r):
    """A hidden hand turns at a speed that can be changed; whenever it passes the top, the visible parts get a kick."""
    w, b, g, a = U(r, .25, .5), U(r, .15, .3), U(r, .6, 1.2, 2) * sg(r, 2), U(r, .4, .9, 3)

    def after(o, s, x, q):
        k = s[:, 3] >= 1
        s[:, 1], s[:, 2], s[:, 3] = s[:, 1] + g[0] * k, s[:, 2] + g[1] * k * (1 + s[:, 0]), s[:, 3] - k
        return s
    return dict(D=4, N=3, M=1, rest=np.zeros(1), f=lambda s, u, h: cat(1.5 * (u[:, 0] - s[:, 0]) * a[0], -a[1] * s[:, 1], -a[2] * s[:, 2], w + b * s[:, 0]), after=after, **box(3))


@new("E", "slides_when_steep")
def sandpile(r):
    """Four heaps in a row; where the step between neighbours gets too steep, a part of it slides at once."""
    c, z, b, d = U(r, .5, .9), U(r, .3, .45), U(r, .6, 1.1, 2), U(r, .03, .12)

    def after(o, s, x, q):
        g = s[:, :3] - s[:, 1:]
        m = np.where(np.abs(g) > c, z * g, 0.0) * .5
        s[:, :3] -= m
        s[:, 1:] += m
        return s
    return dict(D=4, N=4, M=2, f=lambda s, u, h: cat(b[0] * u[:, 0] - d * s[:, 0], -d * s[:, 1], -d * s[:, 2], b[1] * u[:, 1] - d * s[:, 3]), after=after, **box(4))


@new("E", "overload_moves_on")
def blackout(r):
    """Three lines share a load. A line that carries too much opens for good and its share goes to the others."""
    c, a, b = U(r, .5, .9, 3), U(r, 1, 2, 3), U(r, 1, 1.8)

    def f(s, u, h):
        on = s[:, 3:] < .5
        n = np.maximum(on.sum(1), 1)
        want = on * ((b * (1 + u[:, 0]))[:, None] / n[:, None])
        return np.concatenate([a * (want - s[:, :3]), 0 * s[:, 3:]], 1)

    def after(o, s, x, q):
        s[:, 3:] = np.where(s[:, :3] > c, 1.0, s[:, 3:])
        return s
    return dict(D=6, N=3, M=1, rest=np.zeros(3), f=f, after=after, lo=np.full(3, 0.), hi=np.full(3, .9))


# ---- chance -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@new("F", "shaken_over_a_barrier")
def shaken(r):
    """Two valleys and a hill between them; the actuator tilts the ground, the second one shakes it."""
    k, b, z, c = U(r, .8, 1.5), U(r, .5, 1), U(r, .15, .35), U(r, .6, 1.2)
    return dict(D=2, N=2, M=2, f=lambda s, u, h: cat(k * (s[:, 0] - s[:, 0] ** 3) + b * u[:, 0], c * (s[:, 0] - s[:, 1])), noise=lambda s: np.concatenate([0 * s[:, :1] + z, 0 * s[:, 1:]], 1), **box(2, -1.4, 1.4))


# ---- many parts --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@new("B", "acts_when_enough_agree")
def quorum(r):
    """Every member makes a signal; only when there is enough of it do all of them switch to another way of living."""
    n, t, w, a, g, e = 4, U(r, .25, .5), U(r, .05, .12), U(r, .5, 1.1, 4), U(r, .8, 1.5, 4), U(r, .5, 1)

    def f(s, u, h):
        z = 1 / (1 + np.exp(-np.clip((s[:, 3] - t) / w, -50, 50)))
        x = s[:, :3]
        return cat(*[g[i] * z - a[i] * x[:, i] + (e * u[:, i] if i < 2 else 0) for i in range(3)], .5 * np.maximum(x, 0).mean(1) - a[3] * s[:, 3] + .12)
    return dict(D=n, N=n, M=2, f=f, lo=np.full(n, .0), hi=np.full(n, 1.2))


# ---- computing ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@new("H", "middle_of_three")
def middle(r):
    """A voter: the output follows the middle one of three inputs, whichever that is."""
    a, b, k = U(r, .3, .8, 3), U(r, .9, 1.6, 2), U(r, 1.5, 3)
    return dict(D=4, N=4, M=2, f=lambda s, u, h: cat(-a[0] * s[:, 0] + b[0] * u[:, 0], -a[1] * s[:, 1] + b[1] * u[:, 1], -a[2] * s[:, 2], k * (np.median(s[:, :3], 1) - s[:, 3])), **box(4))


@new("H", "puts_in_order")
def sorter(r):
    """Three places that exchange contents until they are in order; the drive disturbs the order."""
    k, d, b = U(r, 1, 2.5, 2), U(r, .05, .25), U(r, .8, 1.5, 2)

    def f(s, u, h):
        p, q = k[0] * np.maximum(s[:, 0] - s[:, 1], 0), k[1] * np.maximum(s[:, 1] - s[:, 2], 0)
        return cat(-p - d * s[:, 0] + b[0] * u[:, 0], p - q - d * s[:, 1], q - d * s[:, 2] + b[1] * u[:, 1])
    return dict(D=3, N=3, M=2, f=f, **box(3))


@new("H", "climbs_by_the_sign")
def climber(r):
    """A seeker that walks uphill at constant speed towards a peak that is carried around by the drive."""
    v, w, a, b = U(r, .5, 1), U(r, .08, .2), U(r, .3, .8), U(r, .8, 1.5, 2)

    def f(s, u, h):
        g = s[:, 2:] - s[:, :2]
        o = v * g / np.sqrt((g ** 2).sum(1, keepdims=True) + w ** 2)
        return cat(o[:, 0], o[:, 1], -a * s[:, 2] + b[0] * u[:, 0], -a * s[:, 3] + b[1] * u[:, 1])
    return dict(D=4, N=4, M=2, f=f, **box(4))


L.REG.update(NEW)
