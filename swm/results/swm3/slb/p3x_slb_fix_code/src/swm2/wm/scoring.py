"""Prequential prediction scoring (ARCHITECTURE_V2 criterion B).

All functions are LLM-free and deterministic.

Prequential protocol:
1. ``seal()``  -- record a prediction BEFORE the action is taken (timestamp = wall time before action).
2. ``score()`` -- supply the observed outcome AFTER the action; compute log-loss and Brier score.
3. ``metrics()`` -- aggregate accuracy, mean log-loss, mean Brier, and per-target breakdowns.

Retrospective scoring is impossible: ``score()`` refuses to score a transition that was never sealed, and
``seal()`` refuses to overwrite an already-sealed record for the same (transition_id, target) pair.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Any

# Minimum probability assigned to any outcome so that log-loss stays finite.
_P_CLIP = 1e-6
_P_MAX_CLIP = 1.0 - 1e-6


def _log_loss(confidence: float, correct: bool) -> float:
    """Binary log-loss in bits: -log2(p) if correct, -log2(1-p) if wrong.  Confidence is clipped to [eps, 1-eps]."""
    p = max(_P_CLIP, min(_P_MAX_CLIP, confidence))
    return -math.log2(p) if correct else -math.log2(1.0 - p)


def _brier(confidence: float, correct: bool) -> float:
    """Brier score for a binary event: (confidence - indicator)^2."""
    return (confidence - (1.0 if correct else 0.0)) ** 2


@dataclass
class PredictionRecord:
    """One sealed prediction made BEFORE the outcome was observed.

    ``transition_id`` + ``target`` uniquely identify the slot that ``score()`` will fill.
    ``timestamp`` is ``time.time()`` captured immediately before the action is taken.
    ``abstained`` is True when the model declined to commit (confidence < abstain_below); the
    ``predicted_value`` is still the tentative best guess, stored for audit purposes.
    """

    transition_id: str
    target: str
    predicted_value: Any
    confidence: float  # [0, 1]; the model's probability for predicted_value
    abstained: bool
    timestamp: float  # wall time captured BEFORE the action (time.time())


@dataclass
class ScoredPrediction(PredictionRecord):
    """A ``PredictionRecord`` enriched with the actual outcome after observation."""

    actual_value: Any = None
    correct: bool = False
    log_loss: float = 0.0   # -log2(p) if correct, -log2(1-p) if wrong (clipped)
    brier: float = 0.0      # (confidence - correct)^2
    observed_at: float = field(default_factory=time.time)


class PrequentialScorer:
    """Running prequential scorer.

    Collects sealed predictions (via ``seal``), scores them once the outcome arrives (via ``score``),
    and accumulates aggregate metrics.  It never allows retrospective scoring: ``score()`` silently
    returns ``None`` for any (transition_id, target) pair that was not previously sealed.
    """

    def __init__(self) -> None:
        # Sealed but not yet scored: (transition_id, target) -> PredictionRecord
        self._pending: dict[tuple[str, str], PredictionRecord] = {}
        # All scored predictions in arrival order
        self._scored: list[ScoredPrediction] = []

    # ---------------------------------------------------------------------- public API

    def seal(self, record: PredictionRecord) -> None:
        """Register a prediction made BEFORE observing the outcome.

        Raises ``ValueError`` if the same (transition_id, target) slot is sealed twice (double-seal
        is a protocol violation -- the model must not revise its prediction after the action).
        """
        key = (record.transition_id, record.target)
        if key in self._pending:
            raise ValueError(
                f"PrequentialScorer: double-seal for transition={record.transition_id!r} "
                f"target={record.target!r}.  Predictions must not be revised after sealing."
            )
        self._pending[key] = record

    def score(self, transition_id: str, target: str, actual_value: Any) -> ScoredPrediction | None:
        """Score a sealed prediction after observing the outcome.

        Returns ``None`` (and does NOT add to scored list) when no sealed record exists for
        (transition_id, target), enforcing the prequential contract: only predictions that were
        committed before observation can be scored.
        """
        key = (transition_id, target)
        rec = self._pending.pop(key, None)
        if rec is None:
            return None

        # Value comparison: use JSON-round-trip equality (same as records.same())
        try:
            correct = json.dumps(rec.predicted_value, sort_keys=True, default=str) == \
                      json.dumps(actual_value, sort_keys=True, default=str)
        except Exception:
            correct = rec.predicted_value == actual_value

        sp = ScoredPrediction(
            transition_id=rec.transition_id,
            target=rec.target,
            predicted_value=rec.predicted_value,
            confidence=rec.confidence,
            abstained=rec.abstained,
            timestamp=rec.timestamp,
            actual_value=actual_value,
            correct=correct,
            log_loss=_log_loss(rec.confidence, correct),
            brier=_brier(rec.confidence, correct),
            observed_at=time.time(),
        )
        self._scored.append(sp)
        return sp

    def metrics(self) -> dict[str, Any]:
        """Aggregate metrics over all scored predictions.

        Returns a dict with top-level ``accuracy``, ``mean_log_loss``, ``mean_brier``, ``n``, and
        per-target breakdowns under ``by_target``.
        """
        if not self._scored:
            return {"n": 0, "accuracy": None, "mean_log_loss": None, "mean_brier": None,
                    "n_pending": len(self._pending), "by_target": {}}

        n = len(self._scored)
        accuracy = sum(1 for s in self._scored if s.correct) / n
        mean_log_loss = sum(s.log_loss for s in self._scored) / n
        mean_brier = sum(s.brier for s in self._scored) / n

        # Per-target breakdown
        by_target: dict[str, dict[str, Any]] = {}
        for sp in self._scored:
            bucket = by_target.setdefault(sp.target, {"n": 0, "correct": 0, "log_loss": 0.0, "brier": 0.0})
            bucket["n"] += 1
            bucket["correct"] += int(sp.correct)
            bucket["log_loss"] += sp.log_loss
            bucket["brier"] += sp.brier
        for t, b in by_target.items():
            nt = b["n"]
            by_target[t] = {
                "n": nt,
                "accuracy": b["correct"] / nt,
                "mean_log_loss": b["log_loss"] / nt,
                "mean_brier": b["brier"] / nt,
            }

        return {
            "n": n,
            "accuracy": accuracy,
            "mean_log_loss": mean_log_loss,
            "mean_brier": mean_brier,
            "n_pending": len(self._pending),
            "by_target": by_target,
        }

    def to_jsonl(self) -> list[str]:
        """Serialise every scored prediction as a list of JSONL strings (one per prediction)."""
        lines = []
        for sp in self._scored:
            lines.append(json.dumps({
                "transition_id": sp.transition_id,
                "target": sp.target,
                "predicted_value": sp.predicted_value,
                "confidence": sp.confidence,
                "abstained": sp.abstained,
                "timestamp": sp.timestamp,
                "actual_value": sp.actual_value,
                "correct": sp.correct,
                "log_loss": sp.log_loss,
                "brier": sp.brier,
                "observed_at": sp.observed_at,
            }, default=str))
        return lines

    # ---------------------------------------------------------------------- read-only access

    @property
    def scored(self) -> list[ScoredPrediction]:
        """All scored predictions (read-only view; do not mutate)."""
        return self._scored

    @property
    def n_pending(self) -> int:
        """Number of sealed predictions that have not yet been scored."""
        return len(self._pending)
