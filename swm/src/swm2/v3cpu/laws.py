"""Laws from sources no learner of mine has met (chemistry, biology, engineering, statistics, economics, geometry, astronomy), written down from textbooks at 16:58 UTC 2026-12-30, before any result of ``growth.py`` was read and without trying any learner on them.
They are asked like those of ``formulas.py`` (inputs 1 to 5, foreign columns, classes by rank). ``kin`` says which of them order rows like a formula of the physics list or like one another: these are left out, a new name is not a new law.
Constants keep the inputs where a law has a value (a shift by 5 or 9, a rate divided by 20); nothing else was adjusted"""
import numpy as np

from . import formulas as FM

s, c, e, q, ln = np.sin, np.cos, np.exp, np.sqrt, np.log
L = {
    "chemistry/arrhenius": (3, lambda A, E, T: A * e(-E / T)), "chemistry/nernst": (4, lambda E, T, n, Q: E - T / n * ln(Q)), "chemistry/michaelis": (3, lambda V, S, K: V * S / (K + S)),
    "chemistry/competitive inhibition": (5, lambda V, S, K, I, J: V * S / (K * (1 + I / J) + S)), "chemistry/van der waals": (4, lambda T, V, a, b: 8 * T / (V + 5 - b) - 5 * a / (V + 5) ** 2), "chemistry/buffer": (3, lambda p, A, H: p + np.log10(A / H)),
    "chemistry/vapour pressure": (3, lambda H, T, U: e(-H * (1 / T - 1 / U))), "chemistry/two gases on a surface": (4, lambda K, p, M, r: K * p / (1 + K * p + M * r)), "chemistry/activity": (4, lambda A, z, I, B: -A * z ** 2 * q(I) / (1 + B * q(I))),
    "chemistry/second order": (3, lambda a, k, t: 1 / (1 / a + k * t)), "chemistry/eyring": (3, lambda T, S, H: T * e(S - H / T)), "chemistry/freundlich": (3, lambda k, p, n: k * p ** (1 / n)),
    "biology/hill": (3, lambda S, K, n: S ** n / (K ** n + S ** n)), "biology/logistic": (4, lambda K, N, r, t: (K + 5) / (1 + (K + 5 - N) / N * e(-r * t / 5))), "biology/metabolic rate": (3, lambda b, m, T: b * m ** .75 * e(-3 / T)), "biology/prey": (4, lambda x, a, b, y: x * (a - b * y)),
    "biology/holling two": (3, lambda a, N, h: a * N / (1 + a * h * N)), "biology/holling three": (3, lambda a, N, h: a * N ** 2 / (1 + a * h * N ** 2)), "biology/membrane": (6, lambda a, b, x, y, u, v: ln((a * x + b * y) / (a * u + b * v))), "biology/heterozygotes": (2, lambda a, b: a * b / (a + b) ** 2),
    "biology/infections": (4, lambda b, S, I, R: b * S * I / (S + I + R)), "biology/vessel": (4, lambda P, r, n, l: P * r ** 4 / (n * l)), "biology/breeder": (3, lambda A, E, S: A / (A + E) * S), "biology/island species": (4, lambda I, E, P, S: P * I / (I + E) - S),
    "engineering/manning": (3, lambda n, R, S: R ** (2 / 3) * q(S) / n), "engineering/pipe loss": (5, lambda f, l, v, g, D: f * l * v ** 2 / (g * D)), "engineering/beam": (4, lambda F, l, E, I: F * l ** 3 / (E * I)), "engineering/buckling": (4, lambda E, I, K, l: E * I / (K * l) ** 2),
    "engineering/outflow": (5, lambda A, g, h, p, d: A * q(2 * g * h + 2 * p / d)), "engineering/bernoulli": (5, lambda p, d, v, g, h: p + d * v ** 2 / 2 + d * g * h), "engineering/three resistors": (3, lambda a, b, d: a + b * d / (b + d)), "engineering/divider": (3, lambda V, a, b: V * b / (a + b)),
    "engineering/charging": (4, lambda V, t, R, C: V * (1 - e(-3 * t / (R * C)))), "engineering/resonance": (5, lambda F, k, m, w, g: F / q((k - m * w ** 2) ** 2 + (g * w) ** 2)), "engineering/channel": (3, lambda B, S, N: B * ln(1 + S / N)), "engineering/falling": (5, lambda m, g, d, A, C: q(m * g / (d * A * C))),
    "engineering/log mean": (2, lambda a, b: (a - b) / ln(a / b + 1e-9)), "engineering/antoine": (4, lambda A, B, C, T: A - B / (C + T)), "engineering/bending": (3, lambda M, b, h: M / (b * h ** 2)),
    "geometry/heron": (3, lambda a, b, d: q(np.maximum(0, ((a + b + d) / 2 + 2) * ((b + d - a) / 2 + 2) * ((a + d - b) / 2 + 2) * ((a + b - d) / 2 + 2)))), "geometry/frustum": (3, lambda h, R, r: h * (R ** 2 + R * r + r ** 2)), "geometry/cap": (2, lambda h, R: h ** 2 * (3 * R - h)),
    "geometry/point and line": (5, lambda a, b, d, x, y: abs(a * x + b * y - 3 * d) / q(a ** 2 + b ** 2)), "geometry/box diagonal": (3, lambda a, b, d: q(a ** 2 + b ** 2 + d ** 2)), "geometry/cylinder": (2, lambda r, h: r * (r + h)), "geometry/cone": (2, lambda r, h: r * (r + q(r ** 2 + h ** 2))),
    "statistics/two means": (6, lambda a, b, u, v, n, m: (a - b) / q(u ** 2 / n + v ** 2 / m)), "statistics/bayes": (4, lambda p, l, r, m: p * l / (p * l + r * m)), "statistics/divergence": (4, lambda a, b, m, n: ln(b / a) + (a ** 2 + (m - n) ** 2) / (2 * b ** 2)), "statistics/weibull": (3, lambda x, l, k: (x / l) ** k),
    "statistics/beta spread": (2, lambda a, b: a * b / ((a + b) ** 2 * (a + b + 1))), "statistics/shrinkage": (4, lambda x, m, n, k: (n * x + k * m) / (n + k)), "statistics/standard error": (4, lambda p, u, n, m: q(p ** 2 / n + u ** 2 / m)),
    "economics/cobb douglas": (3, lambda A, K, W: A * K ** .3 * W ** .7), "economics/ces": (3, lambda A, K, W: A * (.4 * q(K) + .6 * q(W)) ** 2), "economics/annuity": (3, lambda C, r, n: C * (1 - (1 + r / 20) ** (-3 * n)) / r), "economics/option": (5, lambda S, K, r, v, T: (ln(S / K) + (r / 20 + v ** 2 / 50) * T) / (v / 5 * q(T))),
    "economics/interest": (3, lambda P, r, t: P * (1 + r / 20) ** (3 * t)), "economics/two goods": (4, lambda M, a, b, p: a / (a + b) * M / p), "economics/growth model": (4, lambda x, n, g, d: x / (n + g + d)),
    "astronomy/rocket": (3, lambda v, m, d: v * ln(1 + m / d)), "astronomy/orbit speed": (3, lambda M, r, a: q(M * (2 / r - 1 / (a + 5)))), "astronomy/kepler": (3, lambda a, M, m: q(a ** 3 / (M + m))), "astronomy/roche": (3, lambda R, M, m: R * (M / m) ** (1 / 3)), "astronomy/expansion": (4, lambda d, k, a, l: d / a ** 3 - k / (5 * a ** 2) + l / 5),
    "astronomy/magnitude": (3, lambda M, d, A: M + 5 * np.log10(d) + A), "astronomy/slow clock": (3, lambda t, M, r: t * q(1 - 2 * M / (r + 10))), "astronomy/tide": (4, lambda M, m, R, d: M * m * R / d ** 3), "astronomy/equilibrium heat": (4, lambda l, a, d, u: (l * (1 - a / 6) / (d ** 2 * u)) ** .25),
}


def kin(same=.99):
    """Name -> the first formula or law with the same ordering of rows (itself if none). Judge's side only"""
    keep = dict(FM.F)
    try:
        FM.F.update(L)
        top = {n: n for n in L}
        for n in L:
            for a in [*keep, *[b for b in L if list(L).index(b) < list(L).index(n)]]:
                if FM.F[a][0] == L[n][0] and FM.alike(a, n) > same:
                    top[n] = top.get(a, a)
                    break
        return top
    finally:
        FM.F.clear()
        FM.F.update(keep)


def fresh():
    """The laws whose ordering is met nowhere else"""
    K = kin()
    return [n for n in L if K[n] == n]
