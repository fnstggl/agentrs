"""Statistics for the discovery programme (directive Part III section 12, Part IV 26.7; protocol section 9).

The unit of independent replication is the LEARNER SEED (and, nested in it, the evaluation world or world set).
Events, ticks and agent-episodes from one trained learner are never treated as independent trials: every function
here takes per-unit aggregates (one number per seed, or per seed x world), and `require_units` refuses fewer than the
declared minimum of independent seeds for an interval.

* binomial tail / CDF, Clopper-Pearson and Wilson intervals (calibration error rates);
* `hierarchical_replicates` (re-export of evalx.l1a2's: worlds resampled with one draw shared by every arm, seeds
  resampled per arm; SplitMix64 counter streams, fully specified) and `holm`;
* `two_level_indices`: seeds, then world sets within each drawn seed (cluster bootstrap for survival statistics);
* `kaplan_meier`: discrete-time product-limit estimator on the checkpoint grid with right censoring, Greenwood
  variance;
* `poisson_change_points`: binary segmentation of event counts with exposures (rate increases; BIC-style penalty).
"""
from __future__ import annotations

import math

import numpy as np

from ..evalx.l1a2 import hierarchical_replicates, holm, resample_indices  # noqa: F401  (re-exported)


class InsufficientUnits(ValueError):
    pass


def require_units(n_units: int, minimum: int = 2, what: str = "learner seeds") -> None:
    if int(n_units) < int(minimum):
        raise InsufficientUnits(f"{n_units} independent {what}; at least {minimum} are needed for an interval "
                                "(events within one learner are not independent trials)")


# ------------------------------------------------------------------------------------------------ binomial
def _log_pmf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if k == n else -math.inf
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * math.log(p)
            + (n - k) * math.log1p(-p))


def _logsumexp(xs) -> float:
    xs = [x for x in xs if x > -math.inf]
    if not xs:
        return -math.inf
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k), X ~ Binomial(n, p)."""
    k, n = int(k), int(n)
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return min(1.0, math.exp(_logsumexp([_log_pmf(i, n, p) for i in range(k, n + 1)])))


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k)."""
    k, n = int(k), int(n)
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return min(1.0, math.exp(_logsumexp([_log_pmf(i, n, p) for i in range(0, k + 1)])))


def _bisect(f, lo=0.0, hi=1.0, it=80) -> float:
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        if f(mid):
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) interval for a binomial proportion k / n."""
    k, n = int(k), int(n)
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else _bisect(lambda p: binom_sf(k, n, p) >= alpha / 2)
    hi = 1.0 if k == n else _bisect(lambda p: binom_cdf(k, n, p) <= alpha / 2)
    return (float(lo), float(hi))


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rate_with_ci(k: int, n: int, alpha: float = 0.05) -> dict:
    lo, hi = clopper_pearson(k, n, alpha)
    return {"k": int(k), "n": int(n), "rate": (k / n) if n else None, "ci95": [lo, hi],
            "method": "Clopper-Pearson exact"}


# ------------------------------------------------------------------------------------------------ bootstrap
def two_level_indices(stream: str, n_resamples: int, units: list) -> list:
    """units: list over seeds of the number of world sets of that seed. Returns n_resamples lists of (seed, set)
    pairs: seeds drawn with replacement, then that seed's world sets drawn with replacement (two-level cluster
    bootstrap)."""
    S = len(units)
    top = resample_indices(f"{stream}/seeds", n_resamples, S)
    out = []
    for r in range(n_resamples):
        draw = []
        for j, s in enumerate(top[r]):
            m = int(units[s])
            inner = resample_indices(f"{stream}/sets/{r}/{j}", 1, m)[0] if m > 1 else [0]
            draw.extend((int(s), int(w)) for w in inner)
        out.append(draw)
    return out


def bootstrap_ci(reps: np.ndarray, level: float = 0.95) -> list:
    a = (1 - level) / 2 * 100
    lo, hi = np.percentile(np.asarray(reps, np.float64), [a, 100 - a])
    return [float(lo), float(hi)]


# ------------------------------------------------------------------------------------------------ survival
def kaplan_meier(times, events, grid=None) -> dict:
    """Discrete-time Kaplan-Meier on a checkpoint grid.

    times[i]: the checkpoint budget (transitions) at which unit i's event was first observed, or its last observed
    budget if censored; events[i]: 1 = event (first verified discovery at that checkpoint), 0 = right-censored (no
    event by its last checkpoint). Ties: events at t are counted before censorings at t (standard). Returns the grid
    (sorted distinct times or the given grid), the at-risk and event counts, S(t) (probability of NO event by t),
    F(t) = 1 - S(t) and Greenwood standard errors."""
    t = np.asarray(times, np.float64)
    e = np.asarray(events, np.int64)
    if t.shape != e.shape:
        raise ValueError("times and events differ in shape")
    g = np.unique(t[e == 1]) if grid is None else np.asarray(sorted(set(float(x) for x in grid)), np.float64)
    S, var_sum, rows = 1.0, 0.0, []
    for gt in g:
        at_risk = int(np.sum(t >= gt))
        d = int(np.sum((t == gt) & (e == 1)))
        if at_risk > 0 and d > 0:
            S *= (1.0 - d / at_risk)
            if at_risk > d:
                var_sum += d / (at_risk * (at_risk - d))
        se = S * math.sqrt(var_sum) if S > 0 else 0.0
        rows.append({"t": float(gt), "at_risk": at_risk, "events": d, "S": S, "F": 1.0 - S, "se_greenwood": se})
    return {"grid": [r["t"] for r in rows], "rows": rows, "n_units": int(len(t)), "n_events": int(e.sum()),
            "n_censored": int((e == 0).sum())}


def km_at(km: dict, budget: float) -> float:
    """F(budget) = estimated probability of the event by `budget` (step function, right-continuous)."""
    F = 0.0
    for r in km["rows"]:
        if r["t"] <= budget:
            F = r["F"]
    return F


def km_median(km: dict) -> float | None:
    for r in km["rows"]:
        if r["S"] <= 0.5:
            return r["t"]
    return None


# ------------------------------------------------------------------------------------------------ change points
def _pois_ll(k: float, e: float) -> float:
    if e <= 0:
        return 0.0
    lam = k / e
    return (k * math.log(lam) - lam * e) if k > 0 else 0.0


def poisson_change_points(counts, exposure, min_seg: int = 2, penalty: float | None = None,
                          increases_only: bool = True) -> list:
    """Binary segmentation of event counts c_i with exposures e_i (piecewise-constant Poisson rates). A split is kept
    when the log-likelihood gain exceeds `penalty` (default 1.5 log(n), BIC-like); with `increases_only` only splits
    where the right segment's rate exceeds the left's are kept. Returns sorted split indices (the first index of the
    later segment)."""
    c = np.asarray(counts, np.float64)
    ex = np.asarray(exposure, np.float64)
    n = len(c)
    pen = 1.5 * math.log(max(n, 2)) if penalty is None else float(penalty)
    out = []

    def seg(lo, hi):
        if hi - lo < 2 * min_seg:
            return
        base = _pois_ll(c[lo:hi].sum(), ex[lo:hi].sum())
        best, arg = 0.0, None
        for s in range(lo + min_seg, hi - min_seg + 1):
            kl, el, kr, er = c[lo:s].sum(), ex[lo:s].sum(), c[s:hi].sum(), ex[s:hi].sum()
            if increases_only and not (er > 0 and el > 0 and kr / er > kl / el):
                continue
            gain = _pois_ll(kl, el) + _pois_ll(kr, er) - base
            if gain > best:
                best, arg = gain, s
        if arg is not None and best > pen:
            out.append(arg)
            seg(lo, arg)
            seg(arg, hi)

    seg(0, n)
    return sorted(out)
