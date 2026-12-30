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


def soft(e):
    return np.exp(e - np.logaddexp.reduce(e))


def told(V, W, C, logp, U, A, y, k, kinds=("theory", "mended", "free")):
    """Theories as from ``correction.theories`` -> {kind: (log chance of the labels with the price [theories], chances at the asked rows [theories, rows, k])}"""
    y, f = np.asarray(y), lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float64)
    V, W, U, A = (np.asarray(v, float) for v in (V, W, U, A))
    H, p, out = RE.Heard(y, k), np.asarray(logp, float), {}
    for q in kinds:
        v, a = (V, W) if q == "theory" else (np.stack(r) for r in list(zip(*[mend(v, a, U, A, c, y, k, q == "free") for v, a, c in zip(V, W, C)]))[:2])
        out[q] = H.evidence(f(v)).numpy().astype(float) + p, np.stack([H.tell(f(x), f(z))[0].numpy().astype(float) for x, z in zip(v, a)])
    return out


def forecasts(V, W, C, logp, U, A, y, k):
    """-> {"theory", "mended", "either" (each theory plain or mended, by the chance of the labels), "half" (theory and mended), "free", "average" and "geometric" (theory and free function, never summed)}: chances at the asked rows; weights of "either" """
    S = told(V, W, C, logp, U, A, y, k)
    out = {q: np.tensordot(soft(e), P, 1) for q, (e, P) in S.items()}
    w = soft(np.concatenate([S["theory"][0], S["mended"][0]]))
    out["either"], out["half"] = np.tensordot(w, np.concatenate([S["theory"][1], S["mended"][1]]), 1), (out["theory"] + out["mended"]) / 2
    g = np.sqrt(np.maximum(out["theory"], 1e-9) * np.maximum(out["free"], 1e-9))
    out["average"], out["geometric"] = (out["theory"] + out["free"]) / 2, g / g.sum(1, keepdims=True)
    return out, w


def committee(*a):
    """Plain and mended theories, half of the weight each -> weights [2 theories], chances [2 theories, rows, k]; their mean is "half" """
    S = told(*a, kinds=("theory", "mended"))
    return np.concatenate([soft(e) / 2 for e, _ in S.values()]), np.concatenate([P for _, P in S.values()])
