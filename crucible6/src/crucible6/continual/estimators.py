"""Estimators of the continual protocol (docs/CONTINUAL_PROTOCOL.md sections 3-6, 9). Pure numpy; no learner code.

* `crit_b(cand, controls, stream)`: the behavioural competence criterion on per-world rates (world bootstrap);
* `acquisition(grid, met, ...)`: one unit's acquisition outcome on its within-phase checkpoint grid (zero-shot,
  acquired in an interval, or right-censored);
* `km(times, events)`, `rmst(km, tau)`: Kaplan-Meier on the checkpoint grid and the restricted mean;
* `transfer(ref_units, cond_units, tau, r0)`: the floored restricted-mean forward-transfer ratio (bounded, always
  finite), its difference, lifetime and compute variants, zero-shot / censored shares and the KM-median ratio;
* `crossed_bootstrap(...)`: replicates (world sets) shared across conditions, learner seeds per condition;
* `retention_state(...)`, `change_class(...)`: G07 cell states and the backward-transfer / forgetting / variance
  classification.
"""
from __future__ import annotations

import math

import numpy as np

from ..benchmarks.statistical_analysis import (InsufficientUnits, clopper_pearson, kaplan_meier, km_median,
                                               resample_indices)

CRIT_B = {"theta": 0.25, "margin": 0.05, "min_positive_world_fraction": 0.5, "bootstrap_resamples": 2000,
          "controls": ("random", "wait_only"), "stream_prefix": "crucible6/continual/critb"}
CHANGE = {"bootstrap_resamples": 2000, "margin": 0.05, "stream_prefix": "crucible6/continual/change"}
TRANSFER = {"bootstrap_resamples": 2000, "stream_prefix": "crucible6/continual/transfer", "min_replicates": 2,
            "min_seeds": 2}
STATES = ("unmeasured", "unacquired", "acquired", "forgotten")
CHANGE_CLASSES = ("positive_backward_transfer", "partial_forgetting", "catastrophic_forgetting", "within_variance",
                  "not_applicable")


# ------------------------------------------------------------------------------------------------ CRIT-B
def _world_boot(x: np.ndarray, n: int, stream: str) -> np.ndarray:
    """Bootstrap replicates of mean(x) over worlds (x: [W]); SplitMix64 counter stream (fully specified)."""
    W = len(x)
    idx = resample_indices(stream, n, W)
    return x[idx].mean(axis=1)


def crit_b(cand, controls: dict, stream: str, proto: dict = CRIT_B) -> dict:
    """CRIT-B (protocol 3.2). cand: per-world rates [W]; controls: name -> per-world rates [W] (same world order).
    Worlds NaN in any arm are dropped from every arm. MET iff, against EACH control: mean excess >= theta, world
    bootstrap CI95 lower bound of the excess > margin, and the candidate is ahead in >= the declared fraction of
    worlds. UNMEASURED when no world is left."""
    c = np.asarray(cand, np.float64)
    tabs = {k: np.asarray(v, np.float64) for k, v in controls.items()}
    keep = np.isfinite(c)
    for v in tabs.values():
        if v.shape != c.shape:
            raise ValueError("candidate and control rates must have the same worlds")
        keep &= np.isfinite(v)
    W = int(keep.sum())
    out = {"criterion": "CRIT-B", "theta": proto["theta"], "margin": proto["margin"], "n_worlds": W,
           "dropped_worlds": int((~keep).sum()), "competence": float(c[keep].mean()) if W else None, "tests": {}}
    if W == 0:
        out.update(status="UNMEASURED", met=None, excess=None)
        return out
    c = c[keep]
    n = int(proto["bootstrap_resamples"])
    for name, v in tabs.items():
        d = c - v[keep]
        reps = _world_boot(d, n, f"{stream}/{name}")
        lo, hi = np.percentile(reps, [2.5, 97.5])
        wpf = float(np.mean(d > 0))
        t = {"control_mean": float(v[keep].mean()), "excess": float(d.mean()), "ci95": [float(lo), float(hi)],
             "world_positive_fraction": wpf, "pass_theta": bool(d.mean() >= proto["theta"]),
             "pass_ci": bool(lo > proto["margin"]),
             "pass_worlds": bool(wpf >= proto["min_positive_world_fraction"])}
        t["pass"] = t["pass_theta"] and t["pass_ci"] and t["pass_worlds"]
        out["tests"][name] = t
    out["met"] = bool(all(t["pass"] for t in out["tests"].values()))
    out["status"] = "MET" if out["met"] else "NOT_MET"
    out["excess"] = float(min(t["excess"] for t in out["tests"].values()))
    out["excess_ci95_hi_min"] = float(min(t["ci95"][1] for t in out["tests"].values()))
    return out


# ------------------------------------------------------------------------------------------------ acquisition
def acquisition(grid, met, budget: int, completed: bool = True, prior: int = 0, cpu=None, flops=None) -> dict:
    """One unit's acquisition outcome (protocol 4). grid: incremental transition counts of the phase's checkpoints
    (strictly increasing, starting at 0); met: per checkpoint True / False / None (None = unmeasured). cpu / flops:
    optional per-checkpoint cumulative LIFETIME training CPU-seconds / FLOPs (None entries allowed).

    Returns {"status": zero_shot | acquired | censored, "event": 0/1, "time": event checkpoint count (0 for
    zero-shot) or censoring count, "interval": [after, by] (None if censored), "lower": the interval's lower end,
    "lifetime_interval", "prior", "budget", "completed", "censored_reason", "cpu_at_event", "flops_at_event"}."""
    g = [int(x) for x in grid]
    if not g or g[0] != 0:
        raise ValueError("the grid starts with the phase-start checkpoint (0 incremental transitions)")
    if any(b <= a for a, b in zip(g, g[1:])):
        raise ValueError("checkpoint counts must be strictly increasing")
    if len(met) != len(g):
        raise ValueError("one met value per checkpoint")
    prior = int(prior)
    last_not_met = None
    for i, (t, m) in enumerate(zip(g, met)):
        if m is None:
            continue
        if m:
            lower = 0 if i == 0 else (last_not_met if last_not_met is not None else 0)
            status = "zero_shot" if i == 0 else "acquired"
            out = {"status": status, "event": 1, "time": t, "interval": [lower, t], "lower": lower,
                   "lifetime_interval": [prior + lower, prior + t], "prior": prior, "budget": int(budget),
                   "completed": bool(completed), "censored_reason": None, "checkpoint_index": i}
            out["cpu_at_event"] = None if cpu is None else cpu[i]
            out["flops_at_event"] = None if flops is None else flops[i]
            return out
        last_not_met = t
    measured = [t for t, m in zip(g, met) if m is not None]
    t_c = measured[-1] if measured else 0
    return {"status": "censored", "event": 0, "time": int(t_c), "interval": None, "lower": int(t_c),
            "lifetime_interval": None, "prior": prior, "budget": int(budget), "completed": bool(completed),
            "censored_reason": ("criterion not met within the phase budget" if completed and t_c >= g[-1]
                                else "phase stopped before its budget" if not completed
                                else "last checkpoint(s) unmeasured"),
            "checkpoint_index": None, "cpu_at_event": None if cpu is None else cpu[-1],
            "flops_at_event": None if flops is None else flops[-1]}


# ------------------------------------------------------------------------------------------------ survival
def km(times, events) -> dict:
    """Discrete-time Kaplan-Meier on the observed event times (statistical_analysis.kaplan_meier)."""
    return kaplan_meier(list(times), list(events))


def rmst(k: dict, tau: float) -> float:
    """Restricted mean of the time to event up to tau: integral over [0, tau] of the right-continuous KM S(t)."""
    area, s_prev, t_prev = 0.0, 1.0, 0.0
    for r in k["rows"]:
        t = float(r["t"])
        if t > tau:
            break
        area += s_prev * (t - t_prev)
        s_prev, t_prev = r["S"], t
    area += s_prev * (float(tau) - t_prev)
    return float(area)


def _times(units: list, key: str = "time", floor: float = 0.0, use_lower: bool = False):
    t, e = [], []
    for u in units:
        if u["event"]:
            x = float(u["lower"] if use_lower else u[key])
            t.append(max(x, float(floor)))
        else:
            t.append(float(u[key]))
        e.append(int(u["event"]))
    return t, e


def restricted_cost(units: list, tau: float, floor: float = 0.0, use_lower: bool = False) -> float | None:
    """RMST(tau) of the units' acquisition times (events at the interval's upper end, or lower with use_lower;
    zero-shot events charged `floor`). Times are clamped to tau: the checkpoint serving the budget target lies at the
    first chunk boundary at or above B, and is the observation AT the budget."""
    if not units:
        return None
    t, e = _times(units, floor=floor, use_lower=use_lower)
    return rmst(km([min(x, float(tau)) for x in t], e), tau)


def _median(units: list) -> float | None:
    if not units:
        return None
    t, e = _times(units)
    return km_median(km(t, e))


def _share(units, pred) -> dict:
    k = sum(1 for u in units if pred(u))
    n = len(units)
    lo, hi = clopper_pearson(k, n) if n else (0.0, 1.0)
    return {"k": k, "n": n, "rate": (k / n) if n else None, "ci95_clopper_pearson": [lo, hi]}


def _mean_or_none(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def transfer(ref: list, cond: list, tau: float, r0: float) -> dict:
    """Forward transfer of `cond` relative to `ref` (the fresh condition) on the same capability / position
    (protocol 5). Units are `acquisition` outputs. FT = RMST'_ref / RMST'_cond with zero-shot charged r0 (bounded in
    [r0 / tau, tau / r0]); NOT ESTIMABLE when no unit of either condition has an event."""
    out = {"estimator": "ratio of floored restricted means: RMST'(tau) on max(T, r0), Kaplan-Meier on the checkpoint "
                        "grid, events at the interval's upper end",
           "tau": float(tau), "r0": float(r0), "bounds": [float(r0) / float(tau), float(tau) / float(r0)],
           "n_ref": len(ref), "n_cond": len(cond)}
    if not ref or not cond:
        out.update(estimable=False, estimate=None, reason="no units in one of the conditions")
        return out
    events = sum(u["event"] for u in ref) + sum(u["event"] for u in cond)
    rf, rc = restricted_cost(ref, tau, r0), restricted_cost(cond, tau, r0)
    out["rmst_ref"], out["rmst_cond"] = rf, rc
    out["rmst_ref_raw"], out["rmst_cond_raw"] = restricted_cost(ref, tau), restricted_cost(cond, tau)
    out["difference"] = out["rmst_ref_raw"] - out["rmst_cond_raw"]
    rf_lo, rc_lo = restricted_cost(ref, tau, r0, use_lower=True), restricted_cost(cond, tau, r0, use_lower=True)
    out["interval_censoring_bracket"] = [rf_lo / rc, rf / rc_lo]
    out["zero_shot_share_cond"] = _share(cond, lambda u: u["status"] == "zero_shot")
    out["censored_share_cond"] = _share(cond, lambda u: u["status"] == "censored")
    out["zero_shot_share_ref"] = _share(ref, lambda u: u["status"] == "zero_shot")
    out["censored_share_ref"] = _share(ref, lambda u: u["status"] == "censored")
    if events == 0:
        out.update(estimable=False, estimate=None,
                   reason="every unit of both conditions is censored (FT would be 1 by construction: no information)")
        return out
    ft = rf / rc
    out["estimable"] = True
    out["estimate"] = float(ft)
    out["at_ceiling"] = bool(math.isclose(ft, tau / r0))
    out["at_floor"] = bool(math.isclose(ft, r0 / tau))
    prior = _mean_or_none([u.get("prior", 0) for u in cond]) or 0.0
    out["mean_prior_cond"] = prior
    out["lifetime"] = float(rf / (prior + rc))
    mr, mc = _median(ref), _median(cond)
    out["median_ref"], out["median_cond"] = mr, mc
    out["median_ratio"] = (float(max(mr, r0) / max(mc, r0)) if (mr is not None and mc is not None) else None)
    out["median_note"] = None if out["median_ratio"] is not None else "a median not reached (secondary statistic)"
    for key in ("cpu", "flops"):
        a = [u.get(f"{key}_at_event") for u in ref]
        b = [u.get(f"{key}_at_event") for u in cond]
        if all(v is not None for v in a + b) and a and b and np.mean(b) > 0:
            out[f"{key}_ratio_mean_at_event"] = float(np.mean(a) / np.mean(b))
        else:
            out[f"{key}_ratio_mean_at_event"] = None
    return out


# ------------------------------------------------------------------------------------------------ bootstrap
def crossed_bootstrap(units: dict, statistic, stream: str, n: int = TRANSFER["bootstrap_resamples"],
                      min_replicates: int = TRANSFER["min_replicates"], min_seeds: int = TRANSFER["min_seeds"]) -> dict:
    """units: condition -> list of (seed, replicate, payload). statistic(condition -> [payload]) -> float | None.
    Each resample draws the replicates (world-set clusters) with ONE draw shared by every condition and, per
    condition, its seeds; the resampled units of a condition are the drawn seeds x the drawn replicates (missing
    pairs skipped). Returns {"estimate", "ci95", "n_resamples_used", "n_replicates", "n_seeds"} or an
    `interval_note` when the design has too few clusters."""
    reps = sorted({r for v in units.values() for _, r, _ in v})
    seeds = {c: sorted({s for s, _, _ in v}) for c, v in units.items()}
    full = {c: [p for _, _, p in v] for c, v in units.items()}
    est = statistic(full)
    out = {"estimate": est, "ci95": None, "n_replicates": len(reps), "n_seeds": {c: len(v) for c, v in seeds.items()},
           "method": "crossed two-way cluster bootstrap: replicates shared across conditions, seeds per condition",
           "n_resamples": int(n)}
    try:
        if len(reps) < min_replicates:
            raise InsufficientUnits(f"{len(reps)} replicate(s) (world-set clusters); at least {min_replicates} are "
                                    "needed for an interval")
        for c, v in seeds.items():
            if len(v) < min_seeds:
                raise InsufficientUnits(f"condition {c}: {len(v)} learner seed(s); at least {min_seeds} are needed")
    except InsufficientUnits as e:
        out["interval_note"] = str(e)
        return out
    if est is None:
        out["interval_note"] = "statistic not estimable on the full data"
        return out
    by = {c: {(s, r): p for s, r, p in v} for c, v in units.items()}
    ridx = resample_indices(f"{stream}/replicates", n, len(reps))
    sidx = {c: resample_indices(f"{stream}/seeds/{c}", n, len(seeds[c])) for c in units}
    vals = []
    for b in range(n):
        draw_r = [reps[i] for i in ridx[b]]
        sample = {}
        for c in units:
            draw_s = [seeds[c][i] for i in sidx[c][b]]
            sample[c] = [by[c][(s, r)] for r in draw_r for s in draw_s if (s, r) in by[c]]
        v = statistic(sample)
        if v is not None and np.isfinite(v):
            vals.append(float(v))
    out["n_resamples_used"] = len(vals)
    if len(vals) >= max(20, n // 2):
        lo, hi = np.percentile(vals, [2.5, 97.5])
        out["ci95"] = [float(lo), float(hi)]
    else:
        out["interval_note"] = f"statistic estimable in only {len(vals)} of {n} resamples"
    return out


# ------------------------------------------------------------------------------------------------ retention
def retention_state(measured: bool, acquired_before: bool, is_acquisition_checkpoint: bool,
                    criterion_met_now: bool | None) -> str:
    """G07 cell state (protocol 6.2)."""
    if is_acquisition_checkpoint:
        return "acquired"
    if not measured or (acquired_before and criterion_met_now is None):
        return "unmeasured"
    if not acquired_before:
        return "unacquired"
    return "acquired" if criterion_met_now else "forgotten"


def change_class(now, at_acq, excess_ci95_hi_now: float | None, stream: str, proto: dict = CHANGE) -> dict:
    """Backward transfer vs forgetting vs variance (protocol 6.3): Delta = mean_w(now_w - at_acq_w) on the retention
    set (paired by world), world-bootstrap CI95."""
    a, b = np.asarray(now, np.float64), np.asarray(at_acq, np.float64)
    keep = np.isfinite(a) & np.isfinite(b)
    if keep.sum() == 0:
        return {"class": "not_applicable", "delta": None, "ci95": None, "n_worlds": 0}
    d = a[keep] - b[keep]
    reps = _world_boot(d, int(proto["bootstrap_resamples"]), stream)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    if lo > 0:
        cls = "positive_backward_transfer"
    elif hi < 0:
        back_to_chance = excess_ci95_hi_now is not None and excess_ci95_hi_now < proto["margin"]
        cls = "catastrophic_forgetting" if back_to_chance else "partial_forgetting"
    else:
        cls = "within_variance"
    return {"class": cls, "delta": float(d.mean()), "ci95": [float(lo), float(hi)], "n_worlds": int(keep.sum())}


def relative_retention(excess_now: float | None, excess_at_acq: float | None) -> float | None:
    if excess_now is None or excess_at_acq is None or excess_at_acq <= 0:
        return None
    return float(excess_now / excess_at_acq)
