"""A world I did not build: the formulas of physics listed by Udrescu and Tegmark (AI Feynman, 2020), written down from the public list, as hidden laws. A problem: the inputs of one formula in units of their own, among columns that do not matter,
in any order; the answer cut into classes by its rank, with some noise. Which formula, which columns, how many matter: not told. ``PART`` is the volume and chapter the formula comes from, for splits by source"""
import itertools

import numpy as np
from scipy.stats import norm, rankdata

from ..investigation import sources as S

pi, s, c, e, q = np.pi, np.sin, np.cos, np.exp, np.sqrt
F = {
    "I.6.2": (2, lambda a, b: e(-(b / a) ** 2 / 2) / a), "I.6.2b": (3, lambda a, b, d: e(-((b - d) / a) ** 2 / 2) / a), "I.8.14": (4, lambda a, b, x, y: q((b - a) ** 2 + (y - x) ** 2)),
    "I.9.18": (9, lambda g, m, n, a, b, u, v, x, y: g * m * n / ((b - a) ** 2 + (v - u) ** 2 + (y - x) ** 2 + 1e-2)), "I.10.7": (3, lambda m, v, w: m / q(1 - (v / (w + 5)) ** 2)), "I.11.19": (6, lambda a, b, u, v, x, y: a * b + u * v + x * y),
    "I.12.1": (2, lambda a, b: a * b), "I.12.2": (4, lambda a, b, d, r: a * b / (d * r ** 2)), "I.12.4": (3, lambda a, d, r: a / (d * r ** 2)), "I.12.11": (5, lambda a, E, B, v, t: a * (E + B * v * s(t))), "I.13.4": (4, lambda m, u, v, w: m * (u ** 2 + v ** 2 + w ** 2)),
    "I.13.12": (5, lambda g, m, n, r, t: g * m * n * (1 / r - 1 / t)), "I.14.3": (3, lambda m, g, z: m * g * z), "I.14.4": (2, lambda k, x: k * x ** 2), "I.15.3x": (4, lambda x, u, w, t: (x - u * t) / q(1 - (u / (w + 5)) ** 2)),
    "I.15.3t": (4, lambda x, w, u, t: (t - u * x / (w + 5) ** 2) / q(1 - (u / (w + 5)) ** 2)), "I.15.1": (3, lambda m, v, w: m * v / q(1 - (v / (w + 5)) ** 2)), "I.16.6": (3, lambda w, u, v: (u + v) / (1 + u * v / w ** 2)),
    "I.18.4": (4, lambda m, n, r, t: (m * r + n * t) / (m + n)), "I.18.12": (3, lambda r, f, t: r * f * s(t)), "I.18.14": (4, lambda m, r, v, t: m * r * v * s(t)), "I.24.6": (4, lambda m, w, u, x: m * (w ** 2 + u ** 2) * x ** 2), "I.25.13": (2, lambda a, b: a / b),
    "I.26.2": (2, lambda n, t: np.arcsin(n / 5 * s(t))), "I.27.6": (3, lambda a, b, n: 1 / (1 / a + n / b)), "I.29.16": (4, lambda x, y, a, b: q(np.maximum(0, x ** 2 + y ** 2 - 2 * x * y * c(a - b)))), "I.30.3": (3, lambda i, n, t: i * s(n * t / 2) ** 2 / (s(t / 2) ** 2 + 1e-3)),
    "I.32.5": (4, lambda a, b, d, w: a ** 2 * b ** 2 / (d * w ** 3)), "I.32.17": (6, lambda d, w, E, r, o, u: d * w * E ** 2 * r ** 2 * o ** 4 / ((o ** 2 - (u + 5) ** 2) ** 2 + 1e-3)), "I.34.8": (4, lambda a, v, B, p: a * v * B / p),
    "I.34.10": (3, lambda w, v, o: o / (1 - v / (w + 5))), "I.34.14": (3, lambda w, v, o: o * (1 + v / (w + 5)) / q(1 - (v / (w + 5)) ** 2)), "I.37.4": (3, lambda a, b, d: a + b + 2 * q(a * b) * c(d)), "I.38.12": (4, lambda d, h, m, a: d * h ** 2 / (m * a ** 2)),
    "I.39.11": (3, lambda g, p, V: p * V / g), "I.39.22": (4, lambda n, T, V, k: n * k * T / V), "I.40.1": (6, lambda n, m, x, T, g, k: n * e(-m * g * x / (k * T))), "I.41.16": (5, lambda o, T, h, k, w: h * o ** 3 / (w ** 2 * (e(h * o / (k * T)) - 1))),
    "I.44.4": (5, lambda n, k, T, a, b: n * k * T * np.log(b / a)), "I.47.23": (3, lambda g, p, r: q(g * p / r)), "I.50.26": (4, lambda x, o, t, a: x * (c(o * t) + a * c(o * t) ** 2)),
    "II.2.42": (5, lambda k, a, b, A, d: k * (b - a) * A / d), "II.4.23": (3, lambda a, d, r: a / (d * r)), "II.6.11": (4, lambda d, p, t, r: p * c(t) / (d * r ** 2)), "II.6.15a": (6, lambda d, p, r, x, y, z: p * z * q(x ** 2 + y ** 2) / (d * r ** 5)),
    "II.6.15b": (4, lambda d, p, t, r: p * c(t) * s(t) / (d * r ** 3)), "II.8.7": (3, lambda a, d, r: a ** 2 / (d * r)), "II.10.9": (3, lambda a, d, x: a / (d * (1 + x))), "II.11.3": (5, lambda a, E, m, o, w: a * E / (m * ((o + 5) ** 2 - w ** 2))),
    "II.11.17": (6, lambda n, k, T, t, p, E: n * (1 + p * E * c(t) / (k * T))), "II.11.20": (5, lambda n, p, E, k, T: n * p ** 2 * E / (k * T)), "II.11.27": (4, lambda n, a, d, E: (n * a / 25) / (1 - n * a / 75) * d * E), "II.15.4": (3, lambda m, B, t: -m * B * c(t)),
    "II.21.32": (5, lambda a, d, r, v, w: a / (d * r * (1 - v / (w + 5)))), "II.24.17": (3, lambda o, w, d: q(np.maximum(0, (o + 4) ** 2 / w ** 2 - pi ** 2 / (d + 3) ** 2))), "II.27.16": (3, lambda d, w, E: d * w * E ** 2), "II.34.2": (3, lambda a, v, r: a * v * r),
    "II.34.11": (4, lambda g, a, B, m: g * a * B / m), "II.35.18": (5, lambda n, k, T, m, B: n / (e(m * B / (k * T)) + e(-m * B / (k * T)))), "II.35.21": (5, lambda n, m, B, k, T: n * m * np.tanh(m * B / (k * T))),
    "II.36.38": (8, lambda m, H, k, T, a, d, w, M: m * H / (k * T) + m * a * M / (d * w ** 2 * k * T)), "II.37.1": (3, lambda m, B, x: m * (1 + x) * B), "II.38.3": (4, lambda Y, A, d, x: Y * A * x / d), "II.38.14": (2, lambda Y, a: Y / (1 + a)),
    "III.4.33": (4, lambda h, o, k, T: h * o / (e(h * o / (k * T)) - 1)), "III.8.54": (3, lambda E, t, h: s(E * t / h) ** 2), "III.9.52": (6, lambda p, E, t, h, o, u: p * E * t / h * np.sinc((o - u) * t / 2 / pi) ** 2), "III.10.19": (4, lambda m, x, y, z: m * q(x ** 2 + y ** 2 + z ** 2)),
    "III.13.18": (4, lambda E, d, k, h: E * d ** 2 * k / h), "III.14.14": (5, lambda i, a, V, k, T: i * (e(np.minimum(30, a * V / (k * T))) - 1)), "III.15.12": (3, lambda U, k, d: U * (1 - c(k * d))), "III.15.14": (3, lambda h, E, d: h ** 2 / (E * d ** 2)),
    "III.17.37": (3, lambda b, a, t: b * (1 + a * c(t))), "III.19.51": (5, lambda m, a, h, n, d: -m * a ** 4 / (d ** 2 * h ** 2 * n ** 2)),
}
PART = {n: n.rsplit(".", 1)[0] for n in F}


def alien(m, key, width=24):
    """A smooth function of m inputs that no book holds: random ridges over the same range"""
    r = S.rng("v3 alien", m, *key)
    A, a, B = r.normal(0, 1.8 / m ** .5, (m, width)), r.normal(0, 1, width), r.normal(0, 1, width)
    return lambda *x: np.tanh((np.stack(x, -1) - 3) @ A + a) @ B


def standard(name, U):
    """The formula on inputs in units of the rows seen (mean and deviation of the range 1 to 5): U [.., inputs]"""
    m, f = F[name]
    return f(*np.moveaxis((3 + 2 / 3 ** .5 * np.asarray(U, float)).clip(1, 5)[..., :m], -1, 0))


def alike(a, b, rows=400, seed=5, starts=24):
    """Do two formulas order rows alike under some order of the inputs? The largest rank likeness found (all orders up to five inputs, ascent by exchanges above)"""
    m = F[a][0]
    if m != F[b][0]:
        return 0.
    g = np.random.default_rng(seed)
    W = g.uniform(-1.732, 1.732, (rows, m))
    z = lambda v: (lambda q: (q - q.mean()) / q.std())(rankdata(v).astype(float))
    va, seen = z(standard(a, W)), {}

    def of(p):
        if p not in seen:
            seen[p] = abs(float((va * z(standard(b, W[:, list(p)]))).mean()))
        return seen[p]
    if m <= 5:
        return max(of(p) for p in itertools.permutations(range(m)))
    for _ in range(starts):
        p = tuple(g.permutation(m).tolist())
        while True:
            near = [tuple(p[j] if i == u else p[u] if i == j else p[i] for i in range(m)) for u in range(m) for j in range(u)]
            q = max(near, key=of)
            if of(q) <= of(p):
                break
            p = q
    return max(seen.values())


def families(same=.99):
    """Formula -> the first formula of the list with the same ordering of rows, up to the order of the inputs and reversal (likeness above ``same``, chains joined). For the judge only (review R000098): a learner is never told"""
    top, at = {n: n for n in F}, {n: i for i, n in enumerate(F)}
    for a, b in itertools.combinations(F, 2):
        if top[a] != top[b] and F[a][0] == F[b][0] and alike(a, b) > same:
            new, old = sorted((top[a], top[b]), key=at.get)
            top = {n: new if q == old else q for n, q in top.items()}
    return top


def problem(name, key, rows=1536, noises=(0., .1, .3), law=None, cuts="even", ranges="same"):
    """-> X [rows, d] in units of their own, y, k, the hidden value (judge only), columns that matter in the formula's order. ``law`` (inputs, function): instead of a formula. ``cuts`` "even": classes of equal size;
    "varied": sizes drawn anew for every problem, none under a twelfth. ``ranges`` "same": every input between 1 and 5 as in the public list; "moved": every input of every problem on a range of its own inside it"""
    r = S.rng("v3 formulas", name, *key)
    m, f = law or F[name]
    d = m + int(r.integers(2, 6))
    lo, hi = (r.uniform(1, 2.5, d), r.uniform(3.5, 5, d)) if ranges == "moved" else (1, 5)
    X = r.uniform(lo, hi, (rows + 4096, d))
    at = r.permutation(d)[:m]
    v = f(*X[:, at].T)
    o = np.sort(v[rows:])
    t = norm.ppf(np.clip((np.searchsorted(o, v) + .5) / (len(o) + 1), 1e-4, 1 - 1e-4))
    noise, k = float(r.choice(noises)), int(r.integers(2, 6))
    z = t + noise * r.normal(0, 1, len(t))
    name_of, share = r.permutation(k), np.full(k, 1 / k)
    if cuts == "varied":
        share = 1 / 12 + (1 - k / 12) * r.dirichlet(np.full(k, 1.5))
    y = name_of[np.searchsorted(np.quantile(z[rows:], np.cumsum(share)[:-1]), z)]
    unit, zero = np.exp(r.normal(0, 1.5, d)), r.normal(0, 3, d)
    return ((X + zero) * unit)[:rows], y[:rows], k, t[:rows], at
