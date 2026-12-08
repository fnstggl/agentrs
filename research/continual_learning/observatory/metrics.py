"""Metrics the observatory computes from raw retention matrices (PROTOCOL v1 §5 C/D definitions).

Forgetting of capability i at evaluated row k (training index t = row_time[k]):
    F[k, i] = max(0, max_{k' <= k, row_time[k'] >= learned_at[i]} R[k', i]  -  R[k, i])
where the running maximum also includes ``diag[i]`` (score right after learning i) when the source records it,
because legacy runs evaluate the full matrix only every few tasks. Revised cells are excluded (PROTOCOL §5 F).
A cell is a *regression* when F > tol (declared per experiment; default 0.02 = DIRECTIVE Part 5 §29 Level-3
worst-task threshold on normalised higher-is-better scores). All statistics are over learned, evaluated,
non-revised cells only; forgetting statistics use "old" cells only (learned strictly before the row's training
index), as clr.metrics and the PROTOCOL v1 evaluator do; the mean score uses every learned cell.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

# cell status codes
NYL, NE, RET, REG, REV = 0, 1, 2, 3, 4
STATUS_NAMES = {NYL: "not yet learned", NE: "not evaluated", RET: "retained", REG: "regression",
                REV: "intentional revision"}

P95_MIN_TASKS = 20      # p95 reported only with at least this many learned tasks in the row
COHORT_FRAC = 0.1       # oldest cohort = first ceil(COHORT_FRAC * T) tasks by learned_at


def cell_status(run, tol: float):
    """Return (status[k,i] int8, F[k,i] float with NaN where undefined, best[k,i]). Vectorised; equivalent to the
    per-cell loop in tests/test_observatory.py::test_cell_status_reference."""
    R = np.asarray(run.R, float)
    K, T = R.shape
    rev = np.asarray(run.revised, bool) if run.revised is not None else np.zeros((K, T), bool)
    nyl = np.asarray(run.row_time)[:, None] < np.asarray(run.learned_at)[None, :]
    finite = np.isfinite(R)
    valid = ~nyl & ~rev & finite
    d0 = np.full(T, -np.inf)
    if run.diag is not None:
        dg = np.asarray([np.nan if x is None else x for x in run.diag], float)[:T]
        d0[:len(dg)] = np.where(np.isfinite(dg), dg, -np.inf)
    stack = np.vstack([d0[None, :], np.where(valid, R, -np.inf)])
    best = np.maximum.accumulate(stack, axis=0)[1:]
    F = np.where(valid, np.maximum(0.0, best - np.where(valid, R, 0.0)), np.nan)
    best = np.where(valid, best, np.nan)
    st = np.full((K, T), NE, dtype=np.int8)
    st[nyl] = NYL
    st[~nyl & rev] = REV
    st[valid & (F > tol)] = REG
    st[valid & ~(F > tol)] = RET
    return st, F, best


def row_stats(run, tol: float) -> dict:
    """Per evaluated row: n learned+evaluated cells, mean/max/p95 forgetting, mean score, oldest-cohort score."""
    st, F, _ = cell_status(run, tol)
    R = np.asarray(run.R, float)
    K, T = R.shape
    ncoh = max(1, int(math.ceil(COHORT_FRAC * T)))
    order = np.argsort(run.learned_at, kind="stable")
    cohort = order[:ncoh]
    tdisp = run.extras.get("t_display") if hasattr(run, "extras") else None
    out = {"t": list(tdisp) if tdisp else [int(t) + 1 for t in run.row_time], "n": [], "F_mean": [], "F_max": [], "F_p95": [], "acc": [],
           "cohort_acc": [], "cohort_F": [], "n_reg": []}
    for k in range(K):
        m = (st[k] == RET) | (st[k] == REG)                       # learned, evaluated, not revised
        old = m & (np.asarray(run.learned_at) < run.row_time[k])     # learned strictly before this row ("old")
        n, n_old = int(m.sum()), int(old.sum())
        out["n"].append(n)
        out["n_reg"].append(int((st[k][old] == REG).sum()))
        out["acc"].append(float(R[k, m].mean()) if n else None)
        if n_old == 0:
            for key in ("F_mean", "F_max", "F_p95"):
                out[key].append(None)
        else:
            f = F[k, old]
            out["F_mean"].append(float(f.mean()))
            out["F_max"].append(float(f.max()))
            out["F_p95"].append(float(np.quantile(f, 0.95)) if n_old >= P95_MIN_TASKS else None)
        cm = m[cohort]
        if cm.all() and len(cohort) > 0:
            out["cohort_acc"].append(float(R[k, cohort].mean()))
            out["cohort_F"].append(float(F[k, cohort].mean()))
        else:
            out["cohort_acc"].append(None)
            out["cohort_F"].append(None)
    out["cohort_size"] = ncoh
    return out


def final_summary(run, tol: float) -> dict:
    rs = row_stats(run, tol)
    last = len(rs["t"]) - 1
    worst_transient = max([v for v in rs["F_max"] if v is not None], default=None)
    return {"acc_final": rs["acc"][last], "F_mean_final": rs["F_mean"][last], "F_max_final": rs["F_max"][last],
            "F_p95_final": rs["F_p95"][last], "F_max_transient": worst_transient, "n_reg_final": rs["n_reg"][last],
            "n_final": rs["n"][last]}


def learning_acc(run) -> Optional[float]:
    """Mean just-trained score (plasticity proxy): mean of diag when recorded."""
    if run.diag is None:
        return None
    d = np.asarray([np.nan if x is None else x for x in run.diag], float)
    d = d[np.isfinite(d)]
    return float(d.mean()) if len(d) else None


def late_learning_acc(run, frac: float = 0.2) -> Optional[float]:
    if run.diag is None:
        return None
    d = np.asarray([np.nan if x is None else x for x in run.diag], float)
    k = max(1, int(len(d) * frac))
    tail = d[-k:]
    tail = tail[np.isfinite(tail)]
    return float(tail.mean()) if len(tail) else None


def curve_auc(curve: Sequence[float]) -> Optional[float]:
    c = np.asarray([np.nan if x is None else x for x in curve], float)
    if len(c) < 2 or not np.all(np.isfinite(c)):
        return None
    return float(np.trapezoid(c, dx=1.0 / (len(c) - 1)))


def mean_ci(values: Sequence[Optional[float]], level: float = 0.95):
    """Mean and two-sided Student-t interval over seeds. Returns (mean, lo, hi, n); lo/hi None when n < 2."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    n = len(v)
    if n == 0:
        return None, None, None, 0
    m = float(v.mean())
    if n < 2:
        return m, None, None, 1
    from scipy import stats
    h = float(stats.t.ppf(0.5 + level / 2, n - 1) * v.std(ddof=1) / math.sqrt(n))
    return m, m - h, m + h, n


def pareto_front(xs, ys, x_better: str, y_better: str) -> list:
    """Indices of non-dominated points. x_better/y_better in {"high","low"}."""
    pts = [(i, x, y) for i, (x, y) in enumerate(zip(xs, ys)) if x is not None and y is not None]
    sx = 1 if x_better == "high" else -1
    sy = 1 if y_better == "high" else -1
    front = []
    for i, x, y in pts:
        dominated = False
        for j, x2, y2 in pts:
            if j == i:
                continue
            if sx * x2 >= sx * x and sy * y2 >= sy * y and (sx * x2 > sx * x or sy * y2 > sy * y):
                dominated = True
                break
        if not dominated:
            front.append(i)
    return sorted(front, key=lambda i: xs[i])


GROWTH_MIN_POINTS = 4
GROWTH_MIN_SEEDS = 2
GROWTH_MIN_R2 = 0.9
GROWTH_LINEAR_BAND = (0.9, 1.1)


def growth_class(per_seed: list) -> dict:
    """Classify growth of y with experiences x, per DIRECTIVE §31 ("fit only when statistically justified").

    per_seed: list of (x, y) sequences (one per seed). Rule (declared, see README):
    - every seed constant in y -> "constant";
    - increments dy = y - y[0] vs dx = x - x[0] must be > 0 at every later point (monotone growth), else
      "inconclusive (non-monotone)";
    - per seed, OLS of log dy on log dx over >= GROWTH_MIN_POINTS points; fit R^2 >= GROWTH_MIN_R2 in every seed,
      else "inconclusive (not a power law)";
    - >= GROWTH_MIN_SEEDS seeds: 95% t-interval of the exponent; inside GROWTH_LINEAR_BAND -> "linear";
      upper bound < band low -> "sublinear"; lower bound > band high -> "superlinear"; otherwise "inconclusive".
    """
    if not per_seed:
        return {"class": "no data", "slope": None, "lo": None, "hi": None, "n_seeds": 0}
    consts = [len(set(float(v) for v in y)) == 1 for _, y in per_seed]
    if all(consts):
        return {"class": "constant", "slope": 0.0, "lo": None, "hi": None, "n_seeds": len(per_seed)}
    slopes, r2s = [], []
    for x, y in per_seed:
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        dx, dy = x[1:] - x[0], y[1:] - y[0]
        if len(dx) < GROWTH_MIN_POINTS:
            return {"class": "inconclusive (too few points)", "slope": None, "lo": None, "hi": None,
                    "n_seeds": len(per_seed)}
        if np.any(dy <= 0) or np.any(dx <= 0):
            return {"class": "inconclusive (non-monotone)", "slope": None, "lo": None, "hi": None,
                    "n_seeds": len(per_seed)}
        lx, ly = np.log(dx), np.log(dy)
        A = np.vstack([lx, np.ones_like(lx)]).T
        coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
        pred = A @ coef
        ss_res = float(((ly - pred) ** 2).sum())
        ss_tot = float(((ly - ly.mean()) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
        slopes.append(float(coef[0]))
        r2s.append(r2)
    if min(r2s) < GROWTH_MIN_R2:
        return {"class": "inconclusive (not a power law)", "slope": float(np.mean(slopes)), "lo": None, "hi": None,
                "n_seeds": len(per_seed), "r2_min": min(r2s)}
    m, lo, hi, n = mean_ci(slopes)
    if n < GROWTH_MIN_SEEDS:
        return {"class": "inconclusive (one seed)", "slope": m, "lo": None, "hi": None, "n_seeds": n,
                "r2_min": min(r2s)}
    a, b = GROWTH_LINEAR_BAND
    if lo >= a and hi <= b:
        c = "linear"
    elif hi < a:
        c = "sublinear"
    elif lo > b:
        c = "superlinear"
    else:
        c = "inconclusive"
    return {"class": c, "slope": m, "lo": lo, "hi": hi, "n_seeds": n, "r2_min": min(r2s)}
