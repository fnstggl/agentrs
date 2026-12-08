"""REPRO-2 shared helpers: 95% t-interval (independent of clr.metrics), forgetting from an R matrix."""
import numpy as np
from scipy import stats


def ci95(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return (float("nan"),) * 3
    m = float(v.mean())
    if len(v) < 2:
        return m, float("nan"), float("nan")
    h = float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return m, m - h, m + h


def fmt(vals, p=3):
    m, lo, hi = ci95(vals)
    if not np.isfinite(lo):
        return f"{m:.{p}f} (n={len([x for x in vals if x is not None])})"
    return f"{m:.{p}f} [{lo:.{p}f}, {hi:.{p}f}]"
