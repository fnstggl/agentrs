"""Raw rows -> coordinates of the learner. A transform is fitted once from the rows given to ``fit`` and is part of the learner's state. ``carry`` moves trained weights and optimizer moments
into the coordinates of another transform, so that refitting the scales is not mistaken for learning (contract, CPU step 1)."""
import numpy as np

CLIP = 5.0


def fit(X):
    """X [n, d] raw, nan = missing -> mu, sd; columns without any variation have sd 0 and are read as 0. The same numbers as ``episodes.pack`` with these n rows."""
    X = np.asarray(X, float)
    have = np.isfinite(X)
    mu = np.where(have, X, 0).sum(0) / np.maximum(have.sum(0), 1)
    sd = np.where(have, X, mu).std(0)
    return mu, np.where(sd < 1e-9 * np.maximum(1, np.abs(mu)), 0.0, sd)


def apply(X, mu, sd, D, clip=CLIP):
    X = np.asarray(X, float)
    x = np.where(np.isfinite(X), X, mu)
    out = np.zeros((len(X), D), np.float32)
    out[:, :X.shape[1]] = np.where(sd == 0, 0, np.clip((x - mu) / np.where(sd == 0, 1, sd), -clip, clip))
    return out


def given(d):
    """Rows that come in finished coordinates: a transform that does nothing"""
    return np.zeros(d), np.ones(d)


def carry(P, m, v, old, new):
    """First layer [K, D, h], [K, 1, h] with both moments from coordinates ``old`` = (mu, sd) to ``new``: the network stays the same function of raw rows (apart from clipping). A column that had no
    scale before gets weight 0: the learner never saw it vary."""
    (mu, sd), (mu2, sd2), d = old, new, len(old[0])
    D = P[0].shape[1]
    seen = sd > 0
    r = np.where(seen, sd2 / np.where(seen, sd, 1), 0.0)                                      # x_old = r x_new + s
    s = np.where(seen, (mu2 - mu) / np.where(seen, sd, 1), 0.0)
    r, s = np.pad(r, (0, D - d))[None, :, None], np.pad(s, (0, D - d))[None, :, None]
    out, om, ov = [a.copy() for a in P], [a.copy() for a in m], [a.copy() for a in v]
    out[0], out[1] = P[0] * r, P[1] + (P[0] * s).sum(1, keepdims=True)
    inv = np.where(np.abs(r) > 1e-12, 1 / np.where(np.abs(r) > 1e-12, r, 1), 0.0)             # gradients change the other way: d/dW_new = (d/dW_old - s d/db) / r ... with W_new = r W_old
    om[0] = (m[0] - s * m[1]) * inv
    ov[0] = (v[0] + s ** 2 * v[1]) * inv ** 2                                                 # the covariance of the two gradients is not stored: an approximation
    f = lambda L: [a.astype(np.float32) for a in L]
    return f(out), f(om), f(ov)
