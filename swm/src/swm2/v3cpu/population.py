"""Operations drawn from a distribution, so that operations can be the units of a statement (V84: four or six chosen by hand cannot carry one). A drawn operation is a small random formula of two inputs. Thrown away is what
hardly needs both inputs, what is nearly a sum of straight lines, and what is a function of an operation used before (or the other way round), a relation that a correlation does not see: |length - 1.2| was one
(results/swm3/v3cpu/DESIGN_POPULATION.md)"""
import numpy as np

from ..investigation import sources as S
from . import lives as LI
from . import stream as ST

ONE = {"same": lambda v, c: v, "sine": lambda v, c: np.sin(c * v), "size": lambda v, c: np.abs(v - .5 * c), "square": lambda v, c: v * v, "squash": lambda v, c: np.tanh(c * v), "above": lambda v, c: np.maximum(v - .3 * c, 0),
       "hill": lambda v, c: np.exp(-abs(c) * v * v / 2), "step": lambda v, c: np.sign(v - .3 * c), "round": lambda v, c: np.round(v * .8), "root": lambda v, c: np.sign(v) * np.sqrt(np.abs(v))}
TWO = {"plus": lambda u, v: u + v, "times": lambda u, v: u * v, "larger": np.maximum, "smaller": np.minimum, "over": lambda u, v: u / (1 + v * v), "far": lambda u, v: np.sqrt(u * u + v * v),
       "choose": lambda u, v: np.where(np.abs(u) > np.abs(v), u, v), "same side": lambda u, v: np.abs(u) * np.sign(v)}


def formula(r):
    """A random formula -> (text, function)"""
    c = lambda: float(np.round(r.uniform(.6, 2.2) * r.choice([-1, 1]), 2))
    one, two = lambda: str(r.choice(list(ONE))), lambda: str(r.choice(list(TWO)))
    leaf = lambda v: (v, one(), c()) if r.random() < .5 else (v, "same", 1.)
    parts = [(two(), leaf("a"), leaf("b"), one(), c())]
    if r.random() < .5:                                                                      # a second term, joined by another operation
        parts.append((two(), leaf("a"), leaf("b"), one(), c()))
    join = two()

    def f(a, b):
        t = []
        for g, u, v, h, e in parts:
            q = TWO[g](*(ONE[o](x, k) for x, (_, o, k) in ((a, u), (b, v))))
            t.append(ONE[h](q, e))
        return np.nan_to_num(TWO[join](*t) if len(t) > 1 else t[0])
    word = lambda q: q[0] if q[1] == "same" else f"{q[1]}{q[2]:g}({q[0]})"
    text = [f"{h}{e:g}({g}({word(u)}, {word(v)}))" for g, u, v, h, e in parts]
    return f"{join}({', '.join(text)})" if len(text) > 1 else text[0], f


def _normal(n=20000):
    return np.random.default_rng(7).normal(size=(2, n))


def explained(v, *by, bins=40):
    """Share of the variance of v that any function of one quantity (or a grid of two) explains"""
    n = len(v)
    code = np.zeros(n, int)
    for u in by:
        code = code * bins + np.minimum(np.argsort(np.argsort(u, kind="stable"), kind="stable") * bins // n, bins - 1)
    m = np.bincount(code, v, bins ** len(by)) / np.maximum(np.bincount(code, minlength=bins ** len(by)), 1)
    return float(np.var(m[code]) / (np.var(v) + 1e-12))


def facts(f, old=()):
    """What a drawn operation is like: how much of it one input alone and straight lines explain, and the nearest of the operations used before, in either direction and either order of the inputs"""
    a, b = _normal()
    v = f(a, b)
    if not np.isfinite(v).all() or np.std(v) < 1e-3 or len(np.unique(np.round(v, 6))) < 3:
        return None
    v = np.clip((v - v.mean()) / v.std(), -6, 6)
    if np.std(v) < .7:                                                                       # a few spikes and nothing else
        return None
    A = np.c_[a, b, np.ones_like(a)]
    q = {"one input": round(max(explained(v, a), explained(v, b)), 3), "lines": round(1 - float(np.var(v - A @ np.linalg.lstsq(A, v, rcond=None)[0]) / np.var(v)), 3)}
    near = {n: max(max(explained(v, w), explained(w, v)) for w in (np.asarray(g(a, b), float), np.asarray(g(b, a), float))) for n, g in dict(old).items()}
    q["nearest"] = max(near, key=near.get) if near else None
    q["near"] = round(max(near.values(), default=0), 3)
    return q


def draw(salt, count, one=.8, lines=.7, near=.7):
    """``count`` operations -> {name: function}, {name: facts}, how many were thrown away for what. Later ones must also differ from earlier ones"""
    r, F, told, out = S.rng("v3 population", salt), {}, {}, dict(flat=0, one=0, lines=0, near=0)
    old = {**LI.UNKNOWN, **ST.FRESH}
    while len(F) < count:
        text, f = formula(r)
        q = facts(f, {**old, **F})
        why = "flat" if q is None else "one" if q["one input"] > one else "lines" if q["lines"] > lines else "near" if q["near"] > near else None
        if why:
            out[why] += 1
            continue
        n = f"{salt}{len(F):02d}"
        F[n], told[n] = f, {"formula": text, **q}
    return F, told, out
