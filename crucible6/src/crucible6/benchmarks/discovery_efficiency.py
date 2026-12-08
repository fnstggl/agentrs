"""Discovery-efficiency benchmarks (directive Part III section 12, Part IV G01 / G02; protocol section 9).

Input: one UNIT per (learner seed, evaluation world set), each a sequence of frozen checkpoints in training order:

    {"learner": str, "seed": int, "world_set": str, "budget": int (planned transitions),
     "completed": bool (the run reached its budget; False = stopped early),
     "checkpoints": [{"id": str, "transitions": int (real agent-environment transitions, section 11),
                      "cpu_s": float | None, "verified": {"D1": [law keys], ..., "D5": [...]}}]}

``verified[level]`` lists the mechanism LAW keys the independent verifier confirmed for this seed at that checkpoint
(one verification per checkpoint; nothing is interpolated between checkpoints).

Reported (`summarise`):
* time to first verified D1 / D2 / D3 / D4: the CHECKPOINT INTERVAL (after, by] of the first verified checkpoint;
  units without one are RIGHT-CENSORED at their last checkpoint (never dropped, never averaged as successes);
  discrete-time Kaplan-Meier on the checkpoint grid (statistical_analysis.kaplan_meier) with the median when reached;
* P(discovery within budget b) = KM F(b), with a two-level cluster bootstrap CI (seeds, then world sets);
* verified discoveries per million transitions and per compute-hour, deduplicated by law across levels (G01: a
  mechanism verified at D1 then D3 counts once);
* the area under the cumulative unique-discovery curve over log10(transitions) between `lo` and the budget,
  normalised by the log range (the mean height of the step curve; 0 if nothing is ever verified);
* counts of units, seeds, censored units; "NOT MEASURED" where an input is absent.
"""
from __future__ import annotations

import math

import numpy as np

from .statistical_analysis import (InsufficientUnits, bootstrap_ci, kaplan_meier, km_at, km_median,
                                   require_units, two_level_indices)

LEVELS = ("D1", "D2", "D3", "D4", "D5")
NOT_MEASURED = "NOT MEASURED"


def _check_unit(u: dict) -> None:
    ts = [int(c["transitions"]) for c in u["checkpoints"]]
    if not ts:
        raise ValueError(f"unit {u.get('learner')}/{u.get('seed')}/{u.get('world_set')} has no checkpoints")
    if any(b <= a for a, b in zip(ts, ts[1:])):
        raise ValueError("checkpoints must be in strictly increasing transition order")


def first_verified(u: dict, level: str) -> dict:
    """{"event": 1, "time": by, "interval": [after, by], "checkpoint": id} or {"event": 0, "time": last} (censored)."""
    _check_unit(u)
    prev = 0
    for c in u["checkpoints"]:
        if c.get("verified", {}).get(level):
            return {"event": 1, "time": int(c["transitions"]), "interval": [int(prev), int(c["transitions"])],
                    "checkpoint": c["id"]}
        prev = int(c["transitions"])
    return {"event": 0, "time": int(u["checkpoints"][-1]["transitions"]), "interval": None, "checkpoint": None,
            "censored_reason": "budget exhausted" if u.get("completed") else "run stopped before its budget"}


def cumulative_curve(u: dict) -> list:
    """[(transitions, unique law keys verified by then, over every level)] at each checkpoint."""
    _check_unit(u)
    seen, out = set(), []
    for c in u["checkpoints"]:
        for lv in LEVELS:
            seen |= set(c.get("verified", {}).get(lv, []))
        out.append((int(c["transitions"]), len(seen)))
    return out


def auc_log(u: dict, lo: float = 1e3, hi: float | None = None) -> float:
    """Mean height of the cumulative unique-discovery step curve over log10 transitions in [lo, hi]."""
    hi = float(hi or u.get("budget") or u["checkpoints"][-1]["transitions"])
    if hi <= lo:
        raise ValueError("hi must exceed lo")
    curve = cumulative_curve(u)
    a, b = math.log10(lo), math.log10(hi)
    area = 0.0
    for i, (t, n) in enumerate(curve):
        t_next = curve[i + 1][0] if i + 1 < len(curve) else hi
        x0, x1 = max(math.log10(max(t, 1)), a), min(math.log10(max(t_next, 1)), b)
        if x1 > x0:
            area += n * (x1 - x0)
    return area / (b - a)


def unique_total(u: dict) -> int:
    return cumulative_curve(u)[-1][1]


def per_million(u: dict) -> float:
    return unique_total(u) / (u["checkpoints"][-1]["transitions"] / 1e6)


def per_compute_hour(u: dict):
    cpu = u["checkpoints"][-1].get("cpu_s")
    if cpu is None:
        return None
    return unique_total(u) / (cpu / 3600.0) if cpu > 0 else None


def _by_seed(units: list) -> list:
    seeds = {}
    for u in units:
        seeds.setdefault((u["learner"], u["seed"]), []).append(u)
    return list(seeds.values())


def summarise(units: list, budgets=(1e5, 1e6, 1e7, 1e8), lo: float = 1e3, n_boot: int = 2000,
              stream: str = "crucible6/discovery/efficiency/v1", min_seeds: int = 2) -> dict:
    if not units:
        return {"status": NOT_MEASURED}
    for u in units:
        _check_unit(u)
    groups = _by_seed(units)
    S = len(groups)
    out = {"n_units": len(units), "n_seeds": S, "learners": sorted({u["learner"] for u in units}), "levels": {}}
    try:
        require_units(S, min_seeds)
        draws = two_level_indices(stream, n_boot, [len(g) for g in groups])
    except InsufficientUnits as e:
        draws = None
        out["interval_note"] = str(e)
    for lv in LEVELS:
        fv = [first_verified(u, lv) for u in units]
        km = kaplan_meier([f["time"] for f in fv], [f["event"] for f in fv])
        row = {"n_events": int(sum(f["event"] for f in fv)), "n_censored": int(sum(1 - f["event"] for f in fv)),
               "first_intervals": [f["interval"] for f in fv if f["event"]], "km": km, "median": km_median(km),
               "p_within_budget": {}}
        for b in budgets:
            p = km_at(km, b)
            ci = None
            if draws is not None:
                reps = []
                for d in draws:
                    us = [groups[s][w] for s, w in d]
                    f2 = [first_verified(u, lv) for u in us]
                    reps.append(km_at(kaplan_meier([f["time"] for f in f2], [f["event"] for f in f2]), b))
                ci = bootstrap_ci(np.asarray(reps))
            max_obs = max(int(u["checkpoints"][-1]["transitions"]) for u in units)
            row["p_within_budget"][str(int(b))] = {"p": p, "ci95": ci,
                                                   "beyond_observed": bool(b > max_obs)}
        out["levels"][lv] = row
    vals = {"per_million": [per_million(u) for u in units], "auc_log": [auc_log(u, lo) for u in units],
            "unique_total": [unique_total(u) for u in units]}
    pch = [per_compute_hour(u) for u in units]
    vals["per_compute_hour"] = pch if all(v is not None for v in pch) else None
    out["rates"] = {}
    pos = {id(u): i for i, u in enumerate(units)}
    for k, v in vals.items():
        if v is None:
            out["rates"][k] = NOT_MEASURED
            continue
        v = np.asarray(v, np.float64)
        seed_means = np.asarray([np.mean([v[pos[id(u)]] for u in g]) for g in groups])
        ci = None
        if draws is not None:
            reps = [np.mean([v[pos[id(groups[s][w])]] for s, w in d]) for d in draws]
            ci = bootstrap_ci(np.asarray(reps))
        out["rates"][k] = {"mean_over_seeds": float(seed_means.mean()), "ci95": ci,
                           "unit": "per (learner seed x world set), averaged within seed first"}
    return out
