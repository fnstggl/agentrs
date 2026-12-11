"""Tests for prequential scoring (scoring.py) and calibration (calibration.py).

All tests are deterministic, LLM-free, and require no external services.

Coverage:
- PredictionRecord / ScoredPrediction dataclasses
- PrequentialScorer.seal / score / metrics / to_jsonl
- Correct seal-then-score pairing by (transition_id, target)
- Correct log-loss and Brier values
- Double-seal raises ValueError
- Unsealed predictions cannot be retrospectively scored (score returns None)
- calibration_error on known data
- calibration_report structure and correctness
"""
from __future__ import annotations

import json
import math
import time

import pytest

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[4] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from swm2.wm.scoring import PredictionRecord, ScoredPrediction, PrequentialScorer
from swm2.wm.calibration import CalibrationBin, calibration_error, calibration_report


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _record(transition_id: str, target: str, predicted_value, confidence: float,
            abstained: bool = False) -> PredictionRecord:
    return PredictionRecord(
        transition_id=transition_id,
        target=target,
        predicted_value=predicted_value,
        confidence=confidence,
        abstained=abstained,
        timestamp=time.time(),
    )


# ===========================================================================
# PrequentialScorer: basic seal / score
# ===========================================================================

class TestSealAndScore:
    def test_seal_score_returns_scored_prediction(self):
        scorer = PrequentialScorer()
        rec = _record("T1", "status", "ok", 0.9)
        scorer.seal(rec)
        sp = scorer.score("T1", "status", "ok")
        assert sp is not None
        assert isinstance(sp, ScoredPrediction)

    def test_matched_by_transition_id_and_target(self):
        """score() must match on BOTH transition_id AND target, not just one."""
        scorer = PrequentialScorer()
        scorer.seal(_record("T1", "status", "ok", 0.9))
        scorer.seal(_record("T1", "shape", "list", 0.8))
        scorer.seal(_record("T2", "status", "err:not_found", 0.7))

        sp = scorer.score("T1", "shape", "list")
        assert sp is not None
        assert sp.transition_id == "T1"
        assert sp.target == "shape"

        # T1/status and T2/status still pending
        assert scorer.n_pending == 2

    def test_correct_prediction(self):
        scorer = PrequentialScorer()
        scorer.seal(_record("T1", "status", "ok", 0.9))
        sp = scorer.score("T1", "status", "ok")
        assert sp.correct is True

    def test_incorrect_prediction(self):
        scorer = PrequentialScorer()
        scorer.seal(_record("T1", "status", "ok", 0.9))
        sp = scorer.score("T1", "status", "err:timeout")
        assert sp.correct is False

    def test_scored_prediction_removed_from_pending(self):
        scorer = PrequentialScorer()
        scorer.seal(_record("T1", "status", "ok", 0.8))
        scorer.score("T1", "status", "ok")
        assert scorer.n_pending == 0

    def test_scored_list_grows(self):
        scorer = PrequentialScorer()
        for i in range(3):
            scorer.seal(_record(f"T{i}", "status", "ok", 0.9))
            scorer.score(f"T{i}", "status", "ok")
        assert len(scorer.scored) == 3


# ===========================================================================
# PrequentialScorer: log-loss and Brier
# ===========================================================================

class TestScoreValues:
    def test_logloss_correct(self):
        """When correct: log_loss = -log2(confidence)."""
        scorer = PrequentialScorer()
        scorer.seal(_record("T1", "status", "ok", 0.8))
        sp = scorer.score("T1", "status", "ok")
        expected = -math.log2(0.8)
        assert abs(sp.log_loss - expected) < 1e-9

    def test_logloss_incorrect(self):
        """When wrong: log_loss = -log2(1 - confidence)."""
        scorer = PrequentialScorer()
        scorer.seal(_record("T1", "status", "ok", 0.8))
        sp = scorer.score("T1", "status", "err:fail")
        expected = -math.log2(1.0 - 0.8)
        assert abs(sp.log_loss - expected) < 1e-9

    def test_brier_correct(self):
        scorer = PrequentialScorer()
        scorer.seal(_record("T1", "status", "ok", 0.75))
        sp = scorer.score("T1", "status", "ok")
        expected = (0.75 - 1.0) ** 2
        assert abs(sp.brier - expected) < 1e-9

    def test_brier_incorrect(self):
        scorer = PrequentialScorer()
        scorer.seal(_record("T1", "status", "ok", 0.75))
        sp = scorer.score("T1", "status", "err:fail")
        expected = (0.75 - 0.0) ** 2
        assert abs(sp.brier - expected) < 1e-9

    def test_logloss_clipped_at_extremes(self):
        """Confidence of 1.0 on a wrong answer must not be -inf."""
        scorer = PrequentialScorer()
        scorer.seal(_record("T1", "status", "ok", 1.0))
        sp = scorer.score("T1", "status", "err:fail")
        assert math.isfinite(sp.log_loss)
        assert sp.log_loss > 0

    def test_logloss_clipped_confidence_zero(self):
        """Confidence of 0.0 on a correct answer must not be -inf."""
        scorer = PrequentialScorer()
        scorer.seal(_record("T1", "status", "ok", 0.0))
        sp = scorer.score("T1", "status", "ok")
        assert math.isfinite(sp.log_loss)
        assert sp.log_loss > 0


# ===========================================================================
# PrequentialScorer: protocol enforcement
# ===========================================================================

class TestProtocolEnforcement:
    def test_double_seal_raises(self):
        """Sealing the same (transition_id, target) twice is a protocol violation."""
        scorer = PrequentialScorer()
        scorer.seal(_record("T1", "status", "ok", 0.9))
        with pytest.raises(ValueError, match="double-seal"):
            scorer.seal(_record("T1", "status", "err:fail", 0.5))

    def test_unsealed_score_returns_none(self):
        """Scoring a prediction that was never sealed returns None (no retrospective scoring)."""
        scorer = PrequentialScorer()
        result = scorer.score("NEVER_SEALED", "status", "ok")
        assert result is None

    def test_unsealed_score_does_not_add_to_scored(self):
        scorer = PrequentialScorer()
        scorer.score("GHOST", "status", "ok")
        assert len(scorer.scored) == 0

    def test_different_target_not_matched(self):
        """score() with a different target than sealed returns None."""
        scorer = PrequentialScorer()
        scorer.seal(_record("T1", "status", "ok", 0.9))
        result = scorer.score("T1", "shape", "ok")  # wrong target
        assert result is None
        assert scorer.n_pending == 1  # original still pending

    def test_different_transition_not_matched(self):
        """score() with a different transition_id returns None."""
        scorer = PrequentialScorer()
        scorer.seal(_record("T1", "status", "ok", 0.9))
        result = scorer.score("T2", "status", "ok")  # wrong id
        assert result is None
        assert scorer.n_pending == 1


# ===========================================================================
# PrequentialScorer: metrics
# ===========================================================================

class TestMetrics:
    def _make_scorer(self, predictions: list[tuple[float, bool]]) -> PrequentialScorer:
        """Build a scorer from (confidence, correct) pairs."""
        scorer = PrequentialScorer()
        for i, (conf, correct) in enumerate(predictions):
            actual = "ok" if correct else "err"
            scorer.seal(_record(f"T{i}", "status", "ok", conf))
            scorer.score(f"T{i}", "status", actual if correct else "err")
        return scorer

    def test_empty_metrics(self):
        scorer = PrequentialScorer()
        m = scorer.metrics()
        assert m["n"] == 0
        assert m["accuracy"] is None

    def test_accuracy(self):
        # 3 correct, 1 wrong
        scorer = self._make_scorer([(0.9, True), (0.9, True), (0.9, True), (0.9, False)])
        m = scorer.metrics()
        assert m["n"] == 4
        assert abs(m["accuracy"] - 0.75) < 1e-9

    def test_mean_logloss(self):
        scorer = self._make_scorer([(0.8, True), (0.8, False)])
        m = scorer.metrics()
        expected = (-math.log2(0.8) + -math.log2(0.2)) / 2
        assert abs(m["mean_log_loss"] - expected) < 1e-9

    def test_by_target_breakdown(self):
        scorer = PrequentialScorer()
        for i in range(3):
            scorer.seal(_record(f"T{i}", "status", "ok", 0.9))
            scorer.score(f"T{i}", "status", "ok")
        for i in range(2):
            scorer.seal(_record(f"S{i}", "shape", "list", 0.7))
            scorer.score(f"S{i}", "shape", "list")
        m = scorer.metrics()
        assert "status" in m["by_target"]
        assert "shape" in m["by_target"]
        assert m["by_target"]["status"]["n"] == 3
        assert m["by_target"]["shape"]["n"] == 2

    def test_n_pending_in_metrics(self):
        scorer = PrequentialScorer()
        scorer.seal(_record("T1", "status", "ok", 0.9))
        # don't score it
        m = scorer.metrics()
        assert m["n_pending"] == 1


# ===========================================================================
# PrequentialScorer: to_jsonl
# ===========================================================================

class TestToJsonl:
    def test_jsonl_one_line_per_scored(self):
        scorer = PrequentialScorer()
        for i in range(5):
            scorer.seal(_record(f"T{i}", "status", "ok", 0.85))
            scorer.score(f"T{i}", "status", "ok")
        lines = scorer.to_jsonl()
        assert len(lines) == 5
        for line in lines:
            obj = json.loads(line)
            assert "transition_id" in obj
            assert "log_loss" in obj
            assert "brier" in obj

    def test_jsonl_field_values(self):
        scorer = PrequentialScorer()
        scorer.seal(_record("T1", "status", "ok", 0.9))
        scorer.score("T1", "status", "ok")
        obj = json.loads(scorer.to_jsonl()[0])
        assert obj["transition_id"] == "T1"
        assert obj["target"] == "status"
        assert obj["correct"] is True
        assert abs(obj["log_loss"] - (-math.log2(0.9))) < 1e-9


# ===========================================================================
# CalibrationBin
# ===========================================================================

class TestCalibrationBin:
    def test_accuracy_none_when_empty(self):
        b = CalibrationBin(low=0.0, high=0.1)
        assert b.accuracy is None
        assert b.avg_confidence is None

    def test_accuracy_computed(self):
        b = CalibrationBin(low=0.8, high=0.9, n=4, n_correct=3, sum_confidence=3.4)
        assert abs(b.accuracy - 0.75) < 1e-9
        assert abs(b.avg_confidence - 0.85) < 1e-9

    def test_to_dict(self):
        b = CalibrationBin(low=0.5, high=0.6, n=10, n_correct=6, sum_confidence=5.5)
        d = b.to_dict()
        assert d["n"] == 10
        assert d["range"] == [0.5, 0.6]


# ===========================================================================
# calibration_error
# ===========================================================================

class TestCalibrationError:
    def _make_scored(self, pairs: list[tuple[float, bool]]) -> list[ScoredPrediction]:
        """Build ScoredPrediction objects from (confidence, correct) pairs."""
        import math
        result = []
        for i, (conf, correct) in enumerate(pairs):
            sp = ScoredPrediction(
                transition_id=f"T{i}", target="status",
                predicted_value="ok", confidence=conf, abstained=False,
                timestamp=0.0, actual_value="ok" if correct else "err",
                correct=correct,
                log_loss=-math.log2(max(1e-6, conf)) if correct else -math.log2(max(1e-6, 1 - conf)),
                brier=(conf - (1 if correct else 0)) ** 2, observed_at=0.0,
            )
            result.append(sp)
        return result

    def test_empty(self):
        assert calibration_error([]) == 0.0

    def test_perfect_calibration(self):
        """All predictions at exactly confidence=accuracy in each bin -> ECE = 0."""
        # Build 10 predictions in a single bin (confidence=0.9) where 9/10 are correct.
        # accuracy = 0.9, mean_confidence = 0.9 -> gap = 0.
        scored = self._make_scored([(0.9, True)] * 9 + [(0.9, False)])
        ece = calibration_error(scored, n_bins=10)
        assert abs(ece) < 1e-9

    def test_known_miscalibration(self):
        """Single bin at confidence=0.9 but all wrong -> accuracy=0, ECE = 0.9."""
        scored = self._make_scored([(0.9, False)] * 10)
        ece = calibration_error(scored, n_bins=10)
        assert abs(ece - 0.9) < 1e-9

    def test_ece_between_zero_and_one(self):
        scored = self._make_scored([(0.6, True), (0.6, False), (0.9, True), (0.9, True)])
        ece = calibration_error(scored, n_bins=10)
        assert 0.0 <= ece <= 1.0

    def test_different_n_bins(self):
        scored = self._make_scored([(0.55, True), (0.55, True), (0.95, False)])
        ece5 = calibration_error(scored, n_bins=5)
        ece10 = calibration_error(scored, n_bins=10)
        # Both should be finite and non-negative
        assert math.isfinite(ece5) and ece5 >= 0
        assert math.isfinite(ece10) and ece10 >= 0


# ===========================================================================
# calibration_report
# ===========================================================================

class TestCalibrationReport:
    def _make_scored(self, pairs: list[tuple[float, bool]]) -> list[ScoredPrediction]:
        import math
        result = []
        for i, (conf, correct) in enumerate(pairs):
            sp = ScoredPrediction(
                transition_id=f"T{i}", target="status",
                predicted_value="ok", confidence=conf, abstained=False,
                timestamp=0.0, actual_value="ok" if correct else "err",
                correct=correct,
                log_loss=-math.log2(max(1e-6, conf)) if correct else -math.log2(max(1e-6, 1 - conf)),
                brier=(conf - (1 if correct else 0)) ** 2, observed_at=0.0,
            )
            result.append(sp)
        return result

    def test_empty_report(self):
        report = calibration_report([])
        assert report["n"] == 0
        assert report["accuracy"] is None
        assert report["ece"] == 0.0

    def test_report_has_required_keys(self):
        scored = self._make_scored([(0.9, True), (0.8, False)])
        report = calibration_report(scored)
        for key in ("n", "accuracy", "logloss", "brier", "ece", "bins", "by_target"):
            assert key in report, f"missing key: {key}"

    def test_accuracy_in_report(self):
        scored = self._make_scored([(0.9, True)] * 3 + [(0.9, False)])
        report = calibration_report(scored)
        assert abs(report["accuracy"] - 0.75) < 1e-9

    def test_by_target_in_report(self):
        import math as _math
        scored = self._make_scored([(0.9, True), (0.8, True)])
        # Add a shape target prediction manually
        sp = ScoredPrediction(
            transition_id="Tx", target="shape",
            predicted_value="list", confidence=0.7, abstained=False,
            timestamp=0.0, actual_value="obj{a,b}",
            correct=False,
            log_loss=-_math.log2(0.3),
            brier=(0.7) ** 2, observed_at=0.0,
        )
        scored.append(sp)
        report = calibration_report(scored)
        assert "status" in report["by_target"]
        assert "shape" in report["by_target"]
        assert report["by_target"]["shape"]["n"] == 1
        assert report["by_target"]["shape"]["accuracy"] == 0.0

    def test_bins_list_length(self):
        scored = self._make_scored([(0.9, True), (0.5, False)])
        report = calibration_report(scored, n_bins=5)
        assert len(report["bins"]) == 5
