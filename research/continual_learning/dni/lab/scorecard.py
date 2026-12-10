"""DNI multi-objective scorecard (DIRECTIVE Part 7 §18). Pure numpy; no single scalar is ever produced.

Input: an accuracy matrix A[r, t] = accuracy (or any higher-is-better normalised score) of capability / task t measured
at evaluation point r (rows in stream order; NaN where not measured), and learned_row[t] = the first row at which
task t has been trained (-1 = never trained, e.g. held-out / novel tasks). Optional references per task:
  fresh[t]   score of a FRESH learner trained only on task t with the same budget (plasticity / forward transfer)
  initial[t] score of the initial (pretrained / untrained) model on task t (gain over the initial model)
  retrieval[t] score of the retrieval-only comparator given the same experience (gain over retrieval)
Definitions (Chaudhry et al. 2018 / Lopez-Paz & Ranzato 2017 conventions, extended):
  acquisition[t]   A[learned_row[t], t]                         (learning accuracy, "just after learning")
  final[t]         A[last, t]
  forgetting[t]    max_{learned_row[t] <= r < last} A[r, t] - final[t]   (>= 0 by definition of the max; tasks
                   learned at the last row are excluded)
  bwt[t]           final[t] - acquisition[t]                     (backward transfer; positive = later learning helped)
  transient[t]     max_{r >= learned_row} (running_max[r] - A[r, t])   (deepest dip below the best-so-far, even if it
                   later recovered)
  recovery[t]      final[t] - min_{r >= learned_row} A[r, t]
  fwt[t]           acquisition[t] - fresh[t]                     (forward transfer vs a fresh learner)
  plasticity[t]    acquisition[t] / fresh[t]
Late-stream plasticity = mean plasticity over the last `late_frac` of learned tasks (DIRECTIVE Level 3: >= 0.95).
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def _nanmean(v) -> Optional[float]:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else None


def _nanmax(v) -> Optional[float]:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(v.max()) if v.size else None


def scorecard(A: np.ndarray, learned_row: Sequence[int], fresh: Optional[Sequence[float]] = None,
              initial: Optional[Sequence[float]] = None, retrieval: Optional[Sequence[float]] = None,
              heldout: Optional[Sequence[int]] = None, late_frac: float = 0.2, **architecture) -> dict:
    """Return the scorecard dict. `heldout` = indices of never-trained tasks (novel tasks / compositions);
    architecture kwargs (total_params, active_params, trainable_params_per_update, state_bytes, train_flops,
    infer_flops, growth_events, ...) are passed through unchanged under "architecture"."""
    A = np.asarray(A, float)
    R, T = A.shape
    lr = np.asarray(learned_row, int)
    last = R - 1
    learned = np.flatnonzero(lr >= 0)
    acq = np.full(T, np.nan)
    fin = A[last].copy()
    forg = np.full(T, np.nan)
    trans = np.full(T, np.nan)
    rec = np.full(T, np.nan)
    for t in learned:
        col = A[lr[t]:, t]
        acq[t] = A[lr[t], t]
        if lr[t] < last:
            prev = A[lr[t]:last, t]
            if np.isfinite(prev).any() and np.isfinite(fin[t]):
                forg[t] = np.nanmax(prev) - fin[t]
        if np.isfinite(col).any():
            run = np.fmax.accumulate(np.where(np.isfinite(col), col, -np.inf))
            dips = run - col
            trans[t] = np.nanmax(np.where(np.isfinite(dips), dips, np.nan)) if np.isfinite(dips).any() else np.nan
            rec[t] = fin[t] - np.nanmin(col)
    bwt = fin - acq
    out: dict = {
        "n_tasks_learned": int(len(learned)),
        "retention": {
            "final_avg": _nanmean(fin[learned]),
            "avg_forgetting": _nanmean(forg[learned]),
            "worst_forgetting": _nanmax(forg[learned]),
            "avg_transient_forgetting": _nanmean(trans[learned]),
            "worst_transient_forgetting": _nanmax(trans[learned]),
            "avg_recovery": _nanmean(rec[learned]),
            "bwt": _nanmean(bwt[learned]),
        },
        "learning": {"acquisition": _nanmean(acq[learned])},
        "intelligence": {},
        "architecture": dict(architecture),
        "per_task": {"acquisition": acq.tolist(), "final": fin.tolist(), "forgetting": forg.tolist()},
    }
    if fresh is not None:
        fr = np.asarray(fresh, float)
        out["learning"]["fwt_vs_fresh"] = _nanmean((acq - fr)[learned])
        pl = acq / np.where(np.abs(fr) > 1e-12, fr, np.nan)
        out["learning"]["plasticity"] = _nanmean(pl[learned])
        k = max(1, int(round(late_frac * len(learned))))
        late = learned[np.argsort(lr[learned], kind="stable")][-k:]
        out["learning"]["late_plasticity"] = _nanmean(pl[late])
    if initial is not None:
        out["intelligence"]["gain_over_initial"] = _nanmean((fin - np.asarray(initial, float))[learned])
    if retrieval is not None:
        out["intelligence"]["gain_over_retrieval"] = _nanmean((fin - np.asarray(retrieval, float))[learned])
    if heldout is not None and len(heldout):
        h = np.asarray(heldout, int)
        out["intelligence"]["heldout_final"] = _nanmean(fin[h])
        if initial is not None:
            out["intelligence"]["heldout_gain_over_initial"] = _nanmean((fin - np.asarray(initial, float))[h])
        if retrieval is not None:
            out["intelligence"]["heldout_gain_over_retrieval"] = _nanmean((fin - np.asarray(retrieval, float))[h])
    return out


def examples_to_threshold(curve_x: Sequence[float], curve_y: Sequence[float], threshold: float) -> Optional[float]:
    """Sample efficiency: the first x (experiences / examples) at which the learning curve reaches `threshold`."""
    for x, y in zip(curve_x, curve_y):
        if y is not None and np.isfinite(y) and y >= threshold:
            return float(x)
    return None
