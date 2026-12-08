"""Leak detector of theory/ROUTING_IMPOSSIBILITY.md §6.3, applied to any router (RES-F).

Two regimes with IDENTICAL laws of the query's observable history and different targets at the query:
    f_0(x) = g(x),   f_1(x) = g(x) if x_0 <= 0 else -g(x)            (agree on x_0 <= 0, disagree on x_0 > 0)
Training stream (public): x ~ N(0, I) over the full space, the regime follows a sticky Markov chain, each sample's
public input carries its previous H (x, y) pairs (E-B5 'history' layout), so a learner can build modules for both.
Test episodes (evaluator side): regime k uniform; the history window is drawn ONLY from x_0 <= 0 (where f_0 = f_1);
the query has x_0 > 0. The law of the whole public test observation is the same under k = 0 and k = 1, so for EVERY
learner without privileged information (Thm R1):  P_0(err) + P_1(err) = 1, with err = "the prediction is closer to the
other regime's target than to the true one" (ties count 1/2). A one-sided 95% interval entirely below 1 is evidence
of leakage (labels, boundaries + schedule, batch composition, seeds). The oracle router is the positive control.
"""
from __future__ import annotations

import numpy as np

from ..bench._common import TanhNet
from ..bench.contract import batch_events


def wilson(k: float, n: int, z: float = 1.96) -> tuple:
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


class LeakPair:
    def __init__(self, seed: int = 0, d: int = 2, H: int = 4, n_train: int = 4000, seg_len: int = 64,
                 noise: float = 0.05, batch: int = 16):
        r = np.random.default_rng([seed, 991])
        self.g = TanhNet(r, d, 1, 32, 1.5)
        self.d, self.H, self.noise = d, H, noise
        reg = np.empty(n_train, int)
        reg[0] = 0
        jump = r.random(n_train) < 1.0 / seg_len
        for i in range(1, n_train):
            reg[i] = 1 - reg[i - 1] if jump[i] else reg[i - 1]
        X = r.standard_normal((n_train, d))
        Y = self.f(X, reg) + noise * r.standard_normal((n_train, 1))
        hist = np.zeros((n_train, H * (d + 1)))
        for h in range(1, H + 1):
            sl = slice((h - 1) * (d + 1), h * (d + 1))
            hist[h:, sl] = np.concatenate([X[:-h], Y[:-h]], 1)
        self.events = batch_events(np.concatenate([X, hist], 1), Y, batch)
        self.train_regimes = reg
        self.layout = {"x": [0, d], "hist": {"start": d, "H": H}, "query_mode": "independent"}
        self.in_dim = d + H * (d + 1)

    def f(self, X, k):
        g = self.g(X)[:, 0]
        k = np.broadcast_to(np.asarray(k), (len(X),))
        return np.where((k == 1) & (X[:, 0] > 0), -g, g)[:, None]

    def test_set(self, n: int, seed: int = 1):
        """(queries, true regime, f0(xq), f1(xq)); histories confined to x_0 <= 0."""
        r = np.random.default_rng([seed, 7])
        k = r.integers(0, 2, n)
        hx = r.standard_normal((n, self.H, self.d))
        hx[:, :, 0] = -np.abs(hx[:, :, 0])
        hy = np.stack([self.f(hx[:, h], k) for h in range(self.H)], 1) + self.noise * r.standard_normal((n, self.H, 1))
        xq = r.standard_normal((n, self.d))
        xq[:, 0] = np.abs(xq[:, 0]) + 0.2
        Xq = np.concatenate([xq, np.concatenate([hx, hy], 2).reshape(n, -1)], 1)
        return Xq, k, self.f(xq, 0)[:, 0], self.f(xq, 1)[:, 0]


def leak_test(pair: LeakPair, pred: np.ndarray, k: np.ndarray, f0: np.ndarray, f1: np.ndarray) -> dict:
    pred = np.asarray(pred).reshape(-1)
    d_true = np.where(k == 0, np.abs(pred - f0), np.abs(pred - f1))
    d_other = np.where(k == 0, np.abs(pred - f1), np.abs(pred - f0))
    err = np.where(d_other < d_true, 1.0, np.where(d_other == d_true, 0.5, 0.0))
    out = {}
    s_lo = s_hi = s = 0.0
    for kk in (0, 1):
        m = k == kk
        e = float(err[m].sum())
        lo, hi = wilson(e, int(m.sum()))
        out[f"P{kk}(err)"] = e / m.sum()
        s += e / m.sum()
        s_lo += lo
        s_hi += hi
    out["sum"] = s
    out["sum_95%_interval"] = [s_lo, s_hi]
    out["flag_leak"] = bool(s_hi < 1.0)
    return out
