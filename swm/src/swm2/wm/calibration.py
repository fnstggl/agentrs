"""Calibration utilities for prequential scored predictions (ARCHITECTURE_V2 criterion B).

All functions are LLM-free and deterministic.

Expected Calibration Error (ECE):
    Predictions are grouped into ``n_bins`` equal-width confidence buckets.  For each non-empty
    bucket the signed gap ``|accuracy - mean_confidence|`` is weighted by the fraction of samples
    in that bucket and summed to give the ECE.

Usage::

    from swm2.wm.scoring import PrequentialScorer
    from swm2.wm.calibration import calibration_error, calibration_report

    scorer = PrequentialScorer()
    # ... seal / score predictions ...
    ece = calibration_error(scorer.scored)
    report = calibration_report(scorer.scored)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .scoring import ScoredPrediction


@dataclass
class CalibrationBin:
    """One confidence bucket for ECE computation.

    ``low`` and ``high`` are the left-closed, right-open boundaries [low, high).
    ``n`` is the number of predictions in this bin.
    ``accuracy`` is the fraction of predictions in this bin that were correct.
    ``avg_confidence`` is the mean predicted confidence for predictions in this bin.
    """

    low: float
    high: float
    n: int = 0
    n_correct: int = 0
    sum_confidence: float = 0.0

    @property
    def accuracy(self) -> float | None:
        return self.n_correct / self.n if self.n else None

    @property
    def avg_confidence(self) -> float | None:
        return self.sum_confidence / self.n if self.n else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "range": [self.low, self.high],
            "n": self.n,
            "accuracy": self.accuracy,
            "avg_confidence": self.avg_confidence,
        }


def _make_bins(n_bins: int) -> list[CalibrationBin]:
    width = 1.0 / n_bins
    return [CalibrationBin(low=i * width, high=(i + 1) * width) for i in range(n_bins)]


def _assign(bins: list[CalibrationBin], confidence: float) -> CalibrationBin:
    """Return the bin that ``confidence`` falls into (last bin is fully closed on the right)."""
    idx = min(len(bins) - 1, int(confidence * len(bins)))
    return bins[idx]


def calibration_error(scored: list[ScoredPrediction], n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over ``scored`` predictions.

    ``ECE = sum_b (n_b / N) * |accuracy_b - avg_confidence_b|``

    Returns 0.0 when ``scored`` is empty.
    """
    if not scored:
        return 0.0

    bins = _make_bins(n_bins)
    for sp in scored:
        b = _assign(bins, sp.confidence)
        b.n += 1
        b.n_correct += int(sp.correct)
        b.sum_confidence += sp.confidence

    n_total = len(scored)
    ece = 0.0
    for b in bins:
        if b.n:
            ece += (b.n / n_total) * abs(b.accuracy - b.avg_confidence)  # type: ignore[operator]
    return ece


def calibration_report(scored: list[ScoredPrediction], n_bins: int = 10) -> dict[str, Any]:
    """Full calibration report over ``scored`` predictions.

    Top-level keys:
    * ``n``             -- total number of scored predictions
    * ``accuracy``      -- fraction correct
    * ``logloss``       -- mean log-loss in bits
    * ``brier``         -- mean Brier score
    * ``ece``           -- Expected Calibration Error (n_bins bins)
    * ``bins``          -- list of per-bin dicts (range, n, accuracy, avg_confidence)
    * ``by_target``     -- per-target breakdown with the same keys minus ``bins``
    """
    if not scored:
        return {"n": 0, "accuracy": None, "logloss": None, "brier": None, "ece": 0.0,
                "bins": [], "by_target": {}}

    n = len(scored)
    accuracy = sum(1 for s in scored if s.correct) / n
    logloss = sum(s.log_loss for s in scored) / n
    brier = sum(s.brier for s in scored) / n
    ece = calibration_error(scored, n_bins)

    bins = _make_bins(n_bins)
    for sp in scored:
        b = _assign(bins, sp.confidence)
        b.n += 1
        b.n_correct += int(sp.correct)
        b.sum_confidence += sp.confidence

    # Per-target breakdown
    by_target: dict[str, list[ScoredPrediction]] = {}
    for sp in scored:
        by_target.setdefault(sp.target, []).append(sp)

    target_reports: dict[str, Any] = {}
    for target, items in sorted(by_target.items()):
        nt = len(items)
        target_reports[target] = {
            "n": nt,
            "accuracy": sum(1 for s in items if s.correct) / nt,
            "logloss": sum(s.log_loss for s in items) / nt,
            "brier": sum(s.brier for s in items) / nt,
            "ece": calibration_error(items, n_bins),
        }

    return {
        "n": n,
        "accuracy": accuracy,
        "logloss": logloss,
        "brier": brier,
        "ece": ece,
        "bins": [b.to_dict() for b in bins],
        "by_target": target_reports,
    }
