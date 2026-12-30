"""A theory's own systematic error in closed form (results/swm3/v3cpu/DESIGN_CORRECTION.md, "mend"): kernel ridge on the theory's number plus a smooth function of the theory's columns. Every class gets the middle of its share on the line, classes in the order of the theory's mean number; that is all the ridge learns from.
What it says for a labelled row is said without that row's label, so the exact reader (``readers.Heard``) can weigh mended and plain theories by the chance of the same labels. First written by an independent verifier as a rival to the sampler of ``correction.py`` (VERIFY_else1.md); here all settings are averaged by their marginal likelihood and not only the best one"""
import numpy as np
import torch
from scipy.stats import norm

from . import readers as RE

SIZES, LENGTHS, NOISE = (0., .15, .3, .6, 1.2), (1., 2., 4.), (.1, .2, .35, .6, 1.)


def middles(v, y, k):
    """-> what every labelled row stands for on the line: the middle of its class's share, classes in the order of the theory"""
    mean = np.array([v[y == c].mean() if (y == c).any() else 9. for c in range(k)])
    order = np.argsort(mean)
    n = np.array([(y == c).sum() for c in order]) + .3
    z = np.empty(k)
    z[order] = norm.ppf((np.cumsum(n) - n / 2) / n.sum())
    return z[y]


def mend(v, a, U, A, columns, y, k, free=False):
    """v, a: the theory's numbers at labelled and asked rows -> the mended ones in units of the labelled rows, the share of settings with an error. ``free``: the smooth function alone, the theory gives only its columns and the order of the classes"""
    c, t, n = sorted(columns), middles(v, y, k), len(y)
    far = lambda p, q: ((p[:, None, c] - q[None][:, :, c]) ** 2).sum(-1)
    own = 0. if free else 4.
    uu, au, L, N = far(U, U), far(A, U), own * np.outer(v, v) + 4., own * np.outer(a, v) + 4.
    said, sizes = [], SIZES[1:] if free else SIZES
    for s in sizes:
        for l in LENGTHS if s else LENGTHS[:1]:
            e, Q = np.linalg.eigh(L + s * s * np.exp(-uu / (2 * l * l)))
            qt, G = Q.T @ t, N + s * s * np.exp(-au / (2 * l * l))
            for z in NOISE:
                d = e + z * z
                al, inv = Q @ (qt / d), (Q ** 2 / d).sum(1)
                said.append((-.5 * (qt ** 2 / d).sum() - .5 * np.log(d).sum() - np.log(len(sizes) * len(NOISE) * (len(LENGTHS) if s else 1)), s > 0, t - al / inv, G @ al))
    w = np.array([q[0] for q in said])
    w = np.exp(w - w.max())
    w /= w.sum()
    own, out = w @ np.stack([q[2] for q in said]), w @ np.stack([q[3] for q in said])
    m, u = own.mean(), own.std() + 1e-9
    return (own - m) / u, (out - m) / u, float(w @ np.array([q[1] for q in said], float))


def forecasts(V, W, C, logp, U, A, y, k):
    """Theories as from ``correction.theories`` -> {"theory", "mended", "either" (each theory plain or mended, by the chance of the labels), "half" (theory and mended), "free", "average" and "geometric" (theory and free function, never summed)}: chances at the asked rows; weights of "either" """
    y, f = np.asarray(y), lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float64)
    R, Z = ([mend(np.asarray(v, float), np.asarray(a, float), np.asarray(U, float), np.asarray(A, float), c, y, k, free) for v, a, c in zip(V, W, C)] for free in (False, True))
    H, p = RE.Heard(y, k), np.asarray(logp, float)
    S = {"theory": (np.asarray(V, float), np.asarray(W, float)), "mended": (np.stack([r[0] for r in R]), np.stack([r[1] for r in R])), "free": (np.stack([r[0] for r in Z]), np.stack([r[1] for r in Z]))}
    E = {q: H.evidence(f(v)).numpy().astype(float) + p for q, (v, _) in S.items()}
    P = {q: np.stack([H.tell(f(v), f(a))[0].numpy().astype(float) for v, a in zip(*S[q])]) for q in S}
    soft = lambda e: np.exp(e - np.logaddexp.reduce(e))
    out = {q: np.tensordot(soft(E[q]), P[q], 1) for q in S}
    w = soft(np.concatenate([E["theory"], E["mended"]]))
    out["either"], out["half"] = np.tensordot(w, np.concatenate([P["theory"], P["mended"]]), 1), (out["theory"] + out["mended"]) / 2
    g = np.sqrt(np.maximum(out["theory"], 1e-9) * np.maximum(out["free"], 1e-9))
    out["average"], out["geometric"] = (out["theory"] + out["free"]) / 2, g / g.sum(1, keepdims=True)
    return out, w
