"""Paired statistics over world seeds: mean difference with a percentile bootstrap 95% CI, and an exact two-sided
sign test (ties dropped)."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def paired(a: Sequence[float], b: Sequence[float], n_boot: int = 10_000, seed: int = 0) -> dict:
    """Statistics of d = a - b over pairs where both are finite."""
    d = np.asarray([x - y for x, y in zip(a, b) if x is not None and y is not None
                    and math.isfinite(x) and math.isfinite(y)], dtype=float)
    n = int(d.size)
    if n == 0:
        return {"n": 0, "mean": None, "ci": [None, None], "median": None, "wins": 0, "losses": 0, "ties": 0,
                "sign_p": None}
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, n, size=(n_boot, n))].mean(axis=1) if n > 1 else np.repeat(d.mean(), 2)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    return {"n": n, "mean": float(d.mean()), "ci": [float(lo), float(hi)], "median": float(np.median(d)),
            "wins": wins, "losses": losses, "ties": n - wins - losses, "sign_p": sign_test(wins, losses)}


def sign_test(pos: int, neg: int) -> float | None:
    m = pos + neg
    if m == 0:
        return None
    k = min(pos, neg)
    p = sum(math.comb(m, i) for i in range(0, k + 1)) / 2 ** m
    return float(min(1.0, 2 * p))


def mean_ci(x: Sequence[float], n_boot: int = 10_000, seed: int = 0) -> dict:
    v = np.asarray([y for y in x if y is not None and math.isfinite(y)], dtype=float)
    if v.size == 0:
        return {"n": 0, "mean": None, "ci": [None, None]}
    rng = np.random.default_rng(seed)
    boots = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1) if v.size > 1 else np.repeat(v.mean(), 2)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n": int(v.size), "mean": float(v.mean()), "ci": [float(lo), float(hi)]}


__all__ = ["paired", "sign_test", "mean_ci"]
