"""Prediction errors. One definition is used everywhere (agent-side feedback, schema verification and grounding,
experimenter metrics); only the SCALE differs:

* agent-side: the scale of a target is its standard deviation over the data the agent has (public, computable);
* experimenter: its standard deviation over the whole main episode plus the held-out probe trajectory of that world
  (identical for every arm, because every arm sees the same data).

Normalised absolute error of one prediction of target k: |pred - actual| / scale_k, clipped at ``CLIP`` (one wild
prediction cannot dominate). A missing / non-finite prediction is replaced by persistence (the last observed value).
Targets with zero scale are left out. The error of a tick is the mean over targets.
"""
from __future__ import annotations

import math
from typing import Sequence

CLIP = 5.0


def value(rec: dict, name: str) -> float:
    if name in rec["readings"]:
        return float(rec["readings"][name])
    return float(rec[name])


def scales(records: Sequence[dict], targets: Sequence[str]) -> dict[str, float]:
    out = {}
    for k in targets:
        xs = [value(r, k) for r in records]
        if len(xs) < 2:
            out[k] = 0.0
            continue
        m = sum(xs) / len(xs)
        out[k] = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    return out


def persistence(history: Sequence[dict], t: int, targets: Sequence[str]) -> dict[str, float]:
    """Prediction of tick t from ticks < t: the last observed value."""
    if t <= 0:
        return {k: 0.0 for k in targets}
    return {k: value(history[t - 1], k) for k in targets}


def tick_error(pred: dict | None, actual: dict, fallback: dict, sc: dict[str, float]) -> float | None:
    """Mean normalised absolute error over targets with a positive scale (None if there is none)."""
    errs = []
    for k, s in sc.items():
        if not s or s <= 1e-12:
            continue
        p = None if pred is None else pred.get(k)
        if p is None or not isinstance(p, (int, float)) or not math.isfinite(p):
            p = fallback[k]
        a = value(actual, k)
        errs.append(min(CLIP, abs(float(p) - a) / s))
    return sum(errs) / len(errs) if errs else None


def target_errors(preds: Sequence[dict | None], hist: Sequence[dict], ticks: Sequence[int],
                  sc: dict[str, float]) -> dict[str, float]:
    """Per target: mean normalised absolute error over ``ticks`` (preds[i] predicts hist[ticks[i]])."""
    tg = list(sc)
    out = {}
    for k in tg:
        if not sc[k] or sc[k] <= 1e-12:
            continue
        es = []
        for p, t in zip(preds, ticks):
            fb = persistence(hist, t, tg)
            v = None if p is None else p.get(k)
            if v is None or not math.isfinite(v):
                v = fb[k]
            es.append(min(CLIP, abs(float(v) - value(hist[t], k)) / sc[k]))
        out[k] = sum(es) / len(es) if es else float("nan")
    return out


def series_errors(preds: Sequence[dict | None], hist: Sequence[dict], ticks: Sequence[int],
                  sc: dict[str, float]) -> list[float | None]:
    tg = list(sc)
    return [tick_error(p, hist[t], persistence(hist, t, tg), sc) for p, t in zip(preds, ticks)]


def persistence_errors(hist: Sequence[dict], ticks: Sequence[int], sc: dict[str, float]) -> list[float | None]:
    tg = list(sc)
    return [tick_error(persistence(hist, t, tg), hist[t], persistence(hist, t, tg), sc) for t in ticks]


def mean(xs: Sequence[float | None]) -> float | None:
    v = [x for x in xs if x is not None and math.isfinite(x)]
    return sum(v) / len(v) if v else None


def ratio(model: float | None, base: float | None) -> float | None:
    if model is None or base is None:
        return None
    if base <= 1e-12:
        return 1.0 if model <= 1e-12 else CLIP
    return model / base


def preds_of(op_result: list[dict]) -> list[dict | None]:
    """Sandbox op results -> predictions (None where the call failed: persistence is used for it)."""
    return [r.get("p") if "p" in r else None for r in op_result]


def heldout_ratio(op_result: list[dict], hist: Sequence[dict], ticks: Sequence[int],
                  sc: dict[str, float]) -> tuple[float | None, float | None, float | None]:
    """(model error, persistence error, ratio) of one held-out prediction op."""
    m = mean(series_errors(preds_of(op_result), hist, ticks, sc))
    b = mean(persistence_errors(hist, ticks, sc))
    return m, b, ratio(m, b)


__all__ = ["CLIP", "scales", "persistence", "tick_error", "target_errors", "series_errors", "persistence_errors",
           "mean", "ratio", "preds_of", "heldout_ratio", "value"]
