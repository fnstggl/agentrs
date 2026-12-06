"""Statistics for preregistered comparisons (INTERFACE_CONTRACTS section 7). Deterministic (seeded resampling),
numpy only.

Provenance: ported from Crucible 5 ``crucible/src/crucible/research/stats.py`` (``mean_ci``, ``proportion_ci``,
``_z``, ``holm``, ``paired_diff``'s sign-flip permutation; assessed REUSE AS-IS in
docs/research/C5_REUSE_ASSESSMENT.md section 2.6) with the one policy fix that assessment asks for: non-finite
values are never dropped silently (``on_nonfinite="fail"`` raises, ``"drop"`` drops and reports the count).
``paired_bootstrap`` and ``holm_dict`` reproduce the preregistered L1 procedure of
``crucible6/scripts/l1_common.py`` exactly (same resampling, same +1 one-sided p, same Holm step-down rule), so
evalx and the L1 analysis give identical numbers for identical inputs and seeds (pinned by a golden test).

Conventions: uncertainty is over evaluation units (worlds, runs), never over time steps; comparisons are paired on
identical worlds; intervals are percentile bootstrap intervals; fewer than ``MIN_N`` units are flagged ``low_n``.
"""
from __future__ import annotations

from math import erf, sqrt
from typing import Iterable, Mapping, Sequence

import numpy as np

MIN_N = 5
BOOTSTRAP_RESAMPLES = 10_000
ALPHA = 0.05


class NonFiniteError(ValueError):
    """A sample contains NaN/inf and the policy is "fail" (a crashed run must not vanish from a comparison)."""


def _clean(x, on_nonfinite: str = "fail") -> tuple[np.ndarray, int]:
    a = np.asarray(list(x) if not isinstance(x, np.ndarray) else x, dtype=np.float64).ravel()
    bad = ~np.isfinite(a)
    if bad.any():
        if on_nonfinite == "fail":
            raise NonFiniteError(f"{int(bad.sum())} non-finite value(s) in the sample")
        if on_nonfinite != "drop":
            raise ValueError(f"on_nonfinite must be 'fail' or 'drop', got {on_nonfinite!r}")
        a = a[~bad]
    return a, int(bad.sum())


# ---------------------------------------------------------------------------- one sample
def mean_ci(x: Iterable[float], level: float = 0.95, n_boot: int = 4000, seed: int = 0,
            on_nonfinite: str = "fail") -> dict:
    """Mean with a percentile bootstrap interval (C5 ``mean_ci``)."""
    a, dropped = _clean(x, on_nonfinite)
    if len(a) == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None, "low_n": True, "dropped": dropped}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    m = a[idx].mean(axis=1)
    q = (1 - level) / 2
    return {"n": int(len(a)), "mean": float(a.mean()), "lo": float(np.quantile(m, q)),
            "hi": float(np.quantile(m, 1 - q)), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "low_n": len(a) < MIN_N, "dropped": dropped}


def _z(level: float) -> float:
    """Inverse normal CDF at (1 + level) / 2 by bisection (no scipy)."""
    target = (1 + level) / 2
    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if 0.5 * (1 + erf(mid / sqrt(2))) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def proportion_ci(successes: int, n: int, level: float = 0.95) -> dict:
    """Wilson score interval for a success probability, exact at the edges (C5 ``proportion_ci``)."""
    if n <= 0:
        return {"n": 0, "k": int(successes), "p": None, "lo": None, "hi": None, "low_n": True}
    if not 0 <= successes <= n:
        raise ValueError(f"successes={successes} outside [0, n={n}]")
    z = _z(level)
    p = successes / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    lo = 0.0 if successes <= 0 else float(max(0.0, centre - half))
    hi = 1.0 if successes >= n else float(min(1.0, centre + half))
    return {"n": int(n), "k": int(successes), "p": float(p), "lo": lo, "hi": hi, "low_n": n < MIN_N}


# ---------------------------------------------------------------------------- paired comparisons
def paired_bootstrap(diff_per_unit: Sequence[float], n_resamples: int = BOOTSTRAP_RESAMPLES, seed: int = 0,
                     level: float = 0.95, on_nonfinite: str = "fail") -> dict:
    """Paired bootstrap of mean(a - b) over evaluation units (the preregistered L1 test).

    Resamples units with replacement ``n_resamples`` times (``numpy.random.default_rng(seed).integers`` with shape
    (n_resamples, n)), returns the observed mean, the percentile CI at ``level`` and the one-sided bootstrap p-value
    for H0: mean <= 0, ``p = (1 + #{resampled means <= 0}) / (n_resamples + 1)``."""
    d, dropped = _clean(diff_per_unit, on_nonfinite)
    if len(d) == 0:
        raise ValueError("paired_bootstrap needs at least one unit")
    g = np.random.default_rng(seed)
    idx = g.integers(0, len(d), size=(n_resamples, len(d)))
    means = d[idx].mean(axis=1)
    q = round(50.0 * (1.0 - level), 12)          # exactly 2.5 at level 0.95 (as the L1 procedure)
    lo, hi = np.percentile(means, [q, 100 - q])
    p = (1 + np.sum(means <= 0)) / (n_resamples + 1)
    out = {"mean": float(d.mean()), "ci": [float(lo), float(hi)], "level": level, "p_one_sided": float(p),
           "n_units": int(len(d)), "n_resamples": int(n_resamples), "seed": int(seed), "low_n": len(d) < MIN_N,
           "dropped": dropped}
    if level == 0.95:
        out["ci95"] = out["ci"]
    return out


def one_sided_bootstrap_p(diff_per_unit: Sequence[float], n_resamples: int = BOOTSTRAP_RESAMPLES,
                          seed: int = 0) -> float:
    """One-sided bootstrap p-value for H0: mean(diff) <= 0 (same resamples as ``paired_bootstrap``)."""
    return paired_bootstrap(diff_per_unit, n_resamples, seed)["p_one_sided"]


def sign_flip_p(diff_per_unit: Sequence[float], n_perm: int = 10_000, seed: int = 1, alternative: str = "greater",
                on_nonfinite: str = "fail") -> float:
    """Sign-flip permutation p-value of the mean difference (exact enumeration for n <= 16; C5 ``paired_diff``).
    ``alternative``: "greater" (H1: mean > 0) or "two-sided"."""
    d, _ = _clean(diff_per_unit, on_nonfinite)
    if len(d) == 0:
        raise ValueError("sign_flip_p needs at least one unit")
    obs = d.mean()
    if len(d) <= 16:
        signs = np.array([[1.0 if (k >> i) & 1 else -1.0 for i in range(len(d))] for k in range(2 ** len(d))])
        stats = (signs * d).mean(axis=1)
        if alternative == "two-sided":
            return float((np.abs(stats) >= abs(obs) - 1e-15).mean())
        return float((stats >= obs - 1e-15).mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    stats = (signs * d).mean(axis=1)
    hits = (np.abs(stats) >= abs(obs) - 1e-15) if alternative == "two-sided" else (stats >= obs - 1e-15)
    return float((hits.sum() + 1) / (n_perm + 1))


def unpaired_bootstrap(a: Iterable[float], b: Iterable[float], n_resamples: int = BOOTSTRAP_RESAMPLES, seed: int = 0,
                       level: float = 0.95, on_nonfinite: str = "fail") -> dict:
    """Difference of means of two independent samples with a percentile bootstrap CI and the one-sided p for
    H0: mean(a) - mean(b) <= 0 (C5 ``unpaired_diff`` plus the one-sided p). Use only when pairing is impossible."""
    a, da_ = _clean(a, on_nonfinite)
    b, db_ = _clean(b, on_nonfinite)
    if len(a) == 0 or len(b) == 0:
        raise ValueError("unpaired_bootstrap needs two non-empty samples")
    rng = np.random.default_rng(seed)
    ma = a[rng.integers(0, len(a), size=(n_resamples, len(a)))].mean(axis=1)
    mb = b[rng.integers(0, len(b), size=(n_resamples, len(b)))].mean(axis=1)
    diff = ma - mb
    q = round(50.0 * (1.0 - level), 12)          # exactly 2.5 at level 0.95 (as the L1 procedure)
    lo, hi = np.percentile(diff, [q, 100 - q])
    return {"mean_diff": float(a.mean() - b.mean()), "ci": [float(lo), float(hi)], "level": level,
            "p_one_sided": float((1 + np.sum(diff <= 0)) / (n_resamples + 1)), "n_a": int(len(a)), "n_b": int(len(b)),
            "low_n": min(len(a), len(b)) < MIN_N, "dropped": da_ + db_}


def hierarchical_bootstrap(diff, n_resamples: int = BOOTSTRAP_RESAMPLES, seed: int = 0, delta: float = 0.0,
                           level: float = 0.95) -> dict:
    """Paired hierarchical bootstrap of a crossed design: ``diff[S, W]`` = (condition - control) per learner seed s
    and evaluation world w (both conditions on the same seeds and worlds). Each resample draws seeds and worlds with
    replacement (crossed: the same world indices for every drawn seed) and takes the mean. Returns the observed
    mean, the percentile CI and the one-sided p for H0: mean <= delta, ``(1 + #{means <= delta}) / (R + 1)``.
    Non-finite cells raise (a failed run is never dropped silently)."""
    D = np.asarray(diff, dtype=np.float64)
    if D.ndim != 2 or D.size == 0:
        raise ValueError("diff must be a non-empty [seeds, worlds] array")
    if not np.all(np.isfinite(D)):
        raise NonFiniteError("non-finite cell in the hierarchical design")
    S, W = D.shape
    g = np.random.default_rng(seed)
    means = np.empty(int(n_resamples))
    for r in range(int(n_resamples)):
        si = g.integers(0, S, S)
        wi = g.integers(0, W, W)
        means[r] = D[np.ix_(si, wi)].mean()
    q = round(50.0 * (1.0 - level), 12)
    lo, hi = np.percentile(means, [q, 100 - q])
    return {"mean": float(D.mean()), "ci": [float(lo), float(hi)], "level": level, "delta": float(delta),
            "p_one_sided": float((1 + np.sum(means <= delta)) / (n_resamples + 1)), "n_seeds": int(S),
            "n_worlds": int(W), "n_resamples": int(n_resamples), "seed": int(seed), "low_n": S < MIN_N}


# ---------------------------------------------------------------------------- multiple comparisons
def holm(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order (C5 ``holm``)."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.size and (not np.all(np.isfinite(p)) or p.min() < 0 or p.max() > 1):
        raise ValueError("p-values must be finite and in [0, 1]")
    order = np.argsort(p, kind="stable")
    adj = np.empty_like(p)
    run = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return [float(v) for v in adj]


def holm_dict(pvals: Mapping[str, float], alpha: float = ALPHA) -> dict:
    """Holm-Bonferroni for a named family: {name: (adjusted p, rejected at alpha)} (the L1 protocol's form; once one
    hypothesis is retained every later one in the step-down order is retained)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running, stop = {}, 0.0, False
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * float(p)))
        running = adj
        rej = (not stop) and adj < alpha
        stop = stop or not rej
        out[k] = (adj, rej)
    return out


__all__ = ["MIN_N", "BOOTSTRAP_RESAMPLES", "ALPHA", "NonFiniteError", "mean_ci", "proportion_ci", "paired_bootstrap",
           "one_sided_bootstrap_p", "sign_flip_p", "unpaired_bootstrap", "hierarchical_bootstrap", "holm", "holm_dict"]
