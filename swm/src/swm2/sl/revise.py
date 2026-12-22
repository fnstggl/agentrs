"""Revision of one open choice in a stored operation: what should the next task's value be, given verified history?

An operation such as `(apply x s_cc8 ?P0 (a_recolor ?C0))` keeps, per slot, the list of (task features, verified value) of
earlier tasks. When a new task is ambiguous, the order in which values are tried decides the answer. Five fixed update
rules turn the history into a distribution over values; they correspond to reinforcing, forgetting, replacing, reading
by similarity and splitting the hypothesis by a visible condition. `Mixture` weighs them by how well each predicted
earlier values in the same history. With `theta=None` it is a fixed, untrained rule; `fit` learns the weighing from other
histories (the update function U_theta).
"""
from __future__ import annotations

import numpy as np

EXPERTS = ("cumulative", "decay", "last", "similar", "split")
EPS = 0.05                                                  # probability kept for values never seen in this slot


def _dist(weights: dict, n_values: int) -> tuple:
    """(value -> probability, probability of any single unseen value)."""
    z = sum(weights.values())
    if z <= 0:
        return {}, 1.0 / n_values
    rest = EPS / n_values
    return {v: (1 - EPS) * w / z + rest for v, w in weights.items()}, rest


def _count(vals, w=None) -> dict:
    out: dict = {}
    for i, v in enumerate(vals):
        out[v] = out.get(v, 0.0) + (1.0 if w is None else float(w[i]))
    return out


def best_split(F: np.ndarray, vals: list, min_side: int = 2):
    """(feature, threshold) whose two sides are purest in value, by leave-one-out majority hits; None if no gain."""
    n = len(vals)
    ids = {v: k for k, v in enumerate(dict.fromkeys(vals))}
    y = np.array([ids[v] for v in vals])
    k = len(ids)
    if n < 2 * min_side or k < 2:
        return None

    def loo(c, hits_of):
        """Expected leave-one-out hits of the majority rule for counts c (rows)."""
        return hits_of(c)

    def hits(c):
        m = c.max(-1)
        return np.where((c == m[..., None]).sum(-1) > 1, m - 1, np.where(m >= 2, m, 0)).astype(float)
    base = float(hits(np.bincount(y, minlength=k)[None])[0])
    best = None
    for j in range(F.shape[1]):
        o = np.argsort(F[:, j], kind="stable")
        x = F[o, j]
        cut = np.nonzero(np.diff(x) > 1e-9)[0]
        cut = cut[(cut + 1 >= min_side) & (n - cut - 1 >= min_side)]
        if not len(cut):
            continue
        one = np.eye(k)[y[o]].cumsum(0)
        s = hits(one[cut]) + hits(one[-1][None] - one[cut])
        i = int(np.argmax(s))
        margin = float(x[cut[i] + 1] - x[cut[i]]) / (float(x[-1] - x[0]) + 1e-9)
        key = (float(s[i]), margin)
        if best is None or key > best[0]:
            best = (key, j, float((x[cut[i]] + x[cut[i] + 1]) / 2))
    if best is None or best[0][0] < base + 1:
        return None
    return best[1], best[2]


def experts(F: list, vals: list, f: np.ndarray, scale: np.ndarray, n_values: int) -> list:
    """The five predictive distributions for a task with features f after history (F, vals)."""
    n = len(vals)
    if n == 0:
        return [({}, 1.0 / n_values)] * len(EXPERTS)
    A = np.asarray(F)
    age = np.arange(n)[::-1]
    d = (((A - f) * scale) ** 2).mean(1)
    sp = best_split(A, vals)
    side = np.ones(n, bool) if sp is None else (A[:, sp[0]] > sp[1]) == (f[sp[0]] > sp[1])
    return [_dist(_count(vals), n_values), _dist(_count(vals, 0.5 ** age), n_values), _dist({vals[-1]: 1.0}, n_values),
            _dist(_count(vals, np.exp(-d / 0.25)), n_values), _dist(_count([v for v, s in zip(vals, side) if s]), n_values)]


def prob(dist: tuple, v) -> float:
    return dist[0].get(v, dist[1])


def prefix_scale(F: list) -> np.ndarray:
    A = np.asarray(F)
    if len(A) < 2:
        return np.ones(A.shape[1] if A.ndim == 2 else 1)
    sd = A.std(0)
    return np.where(sd > 1e-3, 1 / np.maximum(sd, 1e-3), 0.0)


def history_scores(F: list, vals: list, n_values: int) -> np.ndarray:
    """[t, expert] log probability each rule gave to value t from values 0..t-1 (prequential, prefix scaling)."""
    out = []
    for t in range(1, len(vals)):
        ds = experts(F[:t], vals[:t], np.asarray(F[t]), prefix_scale(F[:t]), n_values)
        out.append([np.log(prob(d, vals[t])) for d in ds])
    return np.array(out).reshape(-1, len(EXPERTS))


def gate_features(S: np.ndarray) -> np.ndarray:
    """[expert, feature]: what is known about each rule from this history alone."""
    n = len(S)
    if n == 0:
        S = np.zeros((1, len(EXPERTS)))
    tot = S.sum(0)
    m, r3, r1 = S.mean(0), S[-3:].mean(0), S[-1]
    wd = (0.8 ** np.arange(len(S))[::-1])
    r = (S * wd[:, None]).sum(0) / wd.sum()
    k = np.log1p(n)
    cols = [tot, m, r3, r1, r * k, m * k]
    X = np.stack([c - c.mean() for c in cols], 1) / np.array([10, 2, 2, 2, 4, 4])
    I = np.eye(len(EXPERTS))
    return np.concatenate([X, I, I * k / 3], 1)


class Mixture:
    """Predictive mixture of the update rules; weights = softmax(gate_features @ theta)."""

    def __init__(self, theta: np.ndarray | None = None):
        self.theta = theta

    def weights(self, S: np.ndarray) -> np.ndarray:
        if self.theta is None:                              # untrained: Bayesian averaging with a uniform prior
            z = S.sum(0) if len(S) else np.zeros(len(EXPERTS))
        else:
            z = gate_features(S) @ self.theta
        z = np.exp(z - z.max())
        return z / z.sum()

    def predict(self, dists: list, S: np.ndarray) -> tuple:
        w = self.weights(S)
        vals = set().union(*(d[0] for d in dists))
        return {v: float(sum(a * prob(d, v) for a, d in zip(w, dists))) for v in vals}, float(sum(a * d[1] for a, d in zip(w, dists)))

    def fit(self, rows: list, l2: float = 0.02, steps: int = 400, lr: float = 0.05) -> "Mixture":
        """rows: [(S before the task, probability each rule gave to the value that was then verified)].
        Maximises the mixture's log probability of the next verified value (Adam, full batch)."""
        X = np.stack([gate_features(S) for S, _ in rows])                       # [row, expert, feature]
        P = np.array([p for _, p in rows])
        th = np.zeros(X.shape[2])
        th[0] = 10.0                                                            # start at the untrained rule
        t0, m, v = th.copy(), np.zeros_like(th), np.zeros_like(th)
        for i in range(1, steps + 1):
            z = X @ th
            w = np.exp(z - z.max(1, keepdims=True))
            w /= w.sum(1, keepdims=True)
            q = (w * P).sum(1)
            post = w * P / q[:, None]
            g = -((post - w)[:, :, None] * X).sum(1).mean(0) + l2 * (th - t0) / 10
            m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
            th = th - lr * (m / (1 - 0.9 ** i)) / (np.sqrt(v / (1 - 0.999 ** i)) + 1e-8)
        self.theta = th
        return self


def order(dist: tuple, values: list) -> list:
    """Candidate values, most probable first; unseen values keep the given (innate) order."""
    return sorted(values, key=lambda v: (-prob(dist, v), values.index(v)))
