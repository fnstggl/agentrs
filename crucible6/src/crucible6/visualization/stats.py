"""Statistics for Observatory figures (directive 26.7): hierarchical seed x world intervals and right-censored
time-to-event curves. Deterministic: every resampling stream is named (evalx.l1a2's SplitMix64 streams), so the same
records always give the same intervals.

* hierarchical_ci(scores [S, W]): the seed x world bootstrap of evalx.l1a2.hierarchical_replicates (the registered
  L1-C / L4-T procedure, reused unchanged): resample worlds, and independently seeds; never pools observations.
* seed_ci(per_seed): when only per-seed values exist (no per-world records), a bootstrap over seeds alone, labelled
  as such.
* kaplan_meier(times, observed): product-limit estimate of P(event by t) with right-censoring and Greenwood bands.
"""
from __future__ import annotations

import math

import numpy as np

from ..evalx.l1a2 import hierarchical_replicates, resample_indices

N_RESAMPLES = 2000
CI_LEVEL = 0.95


def hierarchical_ci(scores, stream: str, n_resamples: int = N_RESAMPLES) -> dict:
    """scores: [S, W] per-(learner seed, world) values (same world order across seeds). Returns
    {mean, lo, hi, n_seeds, n_worlds, method}. With S == 1 the interval covers world variation only (stated)."""
    x = np.asarray(scores, np.float64)
    if x.ndim != 2 or x.size == 0:
        raise ValueError("scores must be a non-empty [S, W] array")
    reps = hierarchical_replicates({"a": x}, n_resamples, stream)["a"]
    lo, hi = np.percentile(reps, [2.5, 97.5])
    method = "hierarchical bootstrap (seeds x worlds)" if x.shape[0] > 1 else "bootstrap over worlds (1 seed)"
    return {"mean": float(x.mean()), "lo": float(lo), "hi": float(hi), "n_seeds": int(x.shape[0]),
            "n_worlds": int(x.shape[1]), "method": f"{method}, {n_resamples} resamples, 95% percentile"}


def seed_ci(per_seed, stream: str, n_resamples: int = N_RESAMPLES) -> dict:
    v = np.asarray([x for x in per_seed if x is not None and math.isfinite(x)], np.float64)
    if v.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n_seeds": 0, "method": "no data"}
    if v.size == 1:
        return {"mean": float(v[0]), "lo": None, "hi": None, "n_seeds": 1,
                "method": "1 seed: no interval (a single learner is not a sample of learners)"}
    idx = resample_indices(stream, n_resamples, v.size)
    reps = v[idx].mean(axis=1)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {"mean": float(v.mean()), "lo": float(lo), "hi": float(hi), "n_seeds": int(v.size),
            "method": f"bootstrap over learner seeds ({n_resamples} resamples, 95% percentile); no per-world records"}


def kaplan_meier(times, observed) -> dict:
    """times: experience at the event (observed) or at censoring; observed: bool. Returns the step function of
    F(t) = P(event by t) = 1 - S(t) at the distinct event times, with Greenwood 95% bands (log-log), and the
    censoring times. Ties: events before censorings at the same t (the usual convention)."""
    t = np.asarray(times, np.float64)
    d = np.asarray(observed, bool)
    n = t.size
    if n == 0:
        return {"t": [], "F": [], "lo": [], "hi": [], "n": 0, "events": 0, "censored_at": []}
    order = np.lexsort((~d, t))
    t, d = t[order], d[order]
    at_risk = n
    S = 1.0
    gw = 0.0
    out_t, out_F, out_lo, out_hi = [0.0], [0.0], [0.0], [0.0]
    i = 0
    while i < n:
        j = i
        while j < n and t[j] == t[i]:
            j += 1
        ev = int(d[i:j].sum())
        if ev:
            S *= 1.0 - ev / at_risk
            if at_risk > ev:
                gw += ev / (at_risk * (at_risk - ev))
            if 0.0 < S < 1.0 and gw > 0:
                se = math.sqrt(gw) / abs(math.log(S))
                lo_s = S ** math.exp(1.96 * se)
                hi_s = S ** math.exp(-1.96 * se)
            else:
                lo_s = hi_s = S
            out_t.append(float(t[i]))
            out_F.append(1.0 - S)
            out_lo.append(1.0 - hi_s)
            out_hi.append(1.0 - lo_s)
        at_risk -= j - i
        i = j
    return {"t": out_t, "F": out_F, "lo": out_lo, "hi": out_hi, "n": int(n), "events": int(d.sum()),
            "censored_at": [float(x) for x in t[~d]]}
