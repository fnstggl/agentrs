"""Forgetting / transfer / plasticity metrics computed from a RunResult.

Notation: R[k, i] = score on task i after training through task eval_rows[k]. diag[i] = score on task i right
after its own training (last point of its within-task curve, i.e. before any end_task hook), pre[i] = score on task i
just before its training started (first curve point = zero-shot after tasks < i).

References for the definitions (verified by the literature teams, see kb/): ACC/BWT/FWT as in Lopez-Paz & Ranzato
2017 (GEM); forgetting as max-previous minus final (Chaudhry et al. 2018). Worst-case and quantiles are reported
because averages hide catastrophic loss of rare skills (directive §15).
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from .core import RunResult


def diag_scores(r: RunResult) -> np.ndarray:
    return np.array([c[-1] for c in r.curves])


def pre_scores(r: RunResult) -> np.ndarray:
    return np.array([c[0] for c in r.curves])


def final_row(r: RunResult) -> np.ndarray:
    return r.R[-1]


def max_previous(r: RunResult) -> np.ndarray:
    """Best score each task ever had at evaluation points after it was trained (incl. its own diag)."""
    T = r.R.shape[1]
    best = diag_scores(r).copy()
    for k, t in enumerate(r.eval_rows[:-1]):
        for i in range(min(t + 1, T)):
            best[i] = max(best[i], r.R[k, i])
    return best


def summarize(r: RunResult, joint: Optional[np.ndarray] = None, fresh: Optional[RunResult] = None,
              chance: Optional[np.ndarray] = None) -> dict:
    T = r.R.shape[1]
    fin = final_row(r)
    dg = diag_scores(r)
    pre = pre_scores(r)
    best = max_previous(r)
    # per-task forgetting F_i = max(0, best_i - final_i) (DIRECTIVE Part 5 section 11 C). `best` excludes the final row,
    # so best - fin is NEGATIVE when a task improved after its previous best; before 2026-12-08 (EVAL-HARDEN, see
    # src/clr/evalx/CHANGELOG.md v1.3) these negative values entered forgetting_mean / p95 unclipped and
    # underestimated forgetting (by up to 0.022 on results/EVALX-VALIDATION). The old value is kept as
    # forgetting_mean_signed for traceability.
    forg_signed = best - fin
    forg = np.maximum(0.0, forg_signed)
    old = slice(0, T - 1)                               # tasks trained before the last one
    out = {
        "learner": r.learner, "stream": r.stream, "setting": r.setting, "T": T,
        "acc_final": float(np.mean(fin)),
        "acc_final_min": float(np.min(fin)),
        "learning_acc": float(np.mean(dg)),             # just-trained performance (plasticity proxy)
        "bwt": float(np.mean(fin[old] - dg[old])) if T > 1 else 0.0,
        "forgetting_mean": float(np.mean(forg[old])) if T > 1 else 0.0,
        "forgetting_mean_signed": float(np.mean(forg_signed[old])) if T > 1 else 0.0,
        "forgetting_max": float(np.max(forg[old])) if T > 1 else 0.0,
        "forgetting_p95": float(np.quantile(forg[old], 0.95)) if T > 1 else 0.0,
        "degradation_mean_vs_diag": float(np.mean(np.maximum(0.0, dg[old] - fin[old]))) if T > 1 else 0.0,
        "degradation_max_vs_diag": float(np.max(np.maximum(0.0, dg[old] - fin[old]))) if T > 1 else 0.0,
        "retention_vs_best_mean": float(np.mean(_safe_ratio(fin[old], best[old]))) if T > 1 else 1.0,
        "zero_shot_mean": float(np.mean(pre[1:])) if T > 1 else float("nan"),
        "wall_s": r.wall_s,
        "resources_final": r.resources[-1] if r.resources else {},
    }
    if chance is not None and T > 1:
        out["fwt_vs_chance"] = float(np.mean(pre[1:] - chance[1:]))
    if fresh is not None:
        f_pre = pre_scores(fresh)
        f_dg = diag_scores(fresh)
        if T > 1:
            out["fwt_vs_fresh_zero_shot"] = float(np.mean(pre[1:] - f_pre[1:]))
        out["adaptation_ratio_vs_fresh"] = float(np.mean(dg) / max(np.mean(f_dg), 1e-12))
        out["auc_ratio_vs_fresh"] = float(np.mean([_auc(c) for c in r.curves]) /
                                          max(np.mean([_auc(c) for c in fresh.curves]), 1e-12))
        out["plasticity_late_vs_fresh"] = _late_plasticity(r, fresh)
    if joint is not None:
        out["gap_to_joint_mean"] = float(np.mean(joint - fin))
        out["gap_to_joint_max"] = float(np.max(joint - fin))
    return out


def _safe_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.where(np.abs(b) > 1e-9, a / np.where(np.abs(b) > 1e-9, b, 1.0), 1.0)


def _auc(curve: Sequence[float]) -> float:
    c = np.asarray(curve, dtype=float)
    return float(np.trapezoid(c, dx=1.0 / max(len(c) - 1, 1)))


def _late_plasticity(r: RunResult, fresh: RunResult, frac: float = 0.2) -> float:
    """Just-trained score on the last `frac` of tasks relative to a fresh learner on the same tasks."""
    T = len(r.curves)
    k = max(1, int(T * frac))
    a = diag_scores(r)[-k:]
    b = diag_scores(fresh)[-k:]
    return float(np.mean(a) / max(np.mean(b), 1e-12))


def mean_ci(values: Sequence[float], level: float = 0.95) -> tuple[float, float, float]:
    """Mean and two-sided t-interval half-width (returns mean, lo, hi)."""
    v = np.asarray([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    m = float(v.mean())
    if len(v) < 2:
        return m, m, m
    from scipy import stats
    h = float(stats.t.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)))
    return m, m - h, m + h
