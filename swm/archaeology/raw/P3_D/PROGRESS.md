# P3 Team D (predictive world model) progress

Started 2026-12-11. Owner paths: src/swm2/wm/ (additive), experiments/p3/wm/, tests for those.

## Milestones
- [x] M0 read brief, existing wm, map, runtime, data sources
  - Read: `swm/src/swm2/wm/__init__.py`, `model.py`, `records.py`, `plugin.py`
  - Read: `swm/results/p2_dev/acceptance/round2/logs/B.log` (criterion B failed: needs explicit prequential instrumentation)
  - Mapped: `WMPlugin.before_action` -> predict; `after_action` -> observe+score; both need seal/score wiring.

- [x] M1 prequential scorer implemented
  - `swm/src/swm2/wm/scoring.py` (new):
    - `PredictionRecord`: sealed prediction (transition_id, target, predicted_value, confidence, abstained, timestamp)
    - `ScoredPrediction(PredictionRecord)`: adds actual_value, correct, log_loss (bits), brier, observed_at
    - `PrequentialScorer`: `seal()` / `score()` / `metrics()` / `to_jsonl()`; enforces no retrospective scoring
  - `swm/src/swm2/wm/calibration.py` (new):
    - `CalibrationBin`: confidence bucket (low, high, n, accuracy, avg_confidence)
    - `calibration_error(scored, n_bins=10) -> float`: ECE
    - `calibration_report(scored) -> dict`: accuracy, logloss, brier, ECE, n, bins, by_target
  - `swm/src/swm2/wm/plugin.py` (modified, additive):
    - `WMPlugin.__init__` gains `prequential_scorer: PrequentialScorer | None = None` parameter
    - `before_action`: seals per-target `PredictionRecord` objects (with `timestamp=time.time()`) into `_pre_sealed[tid]` before action runs
    - `after_action`: assigns real `transition_id` (from `wtr.id`), calls `seal()` then `score()` for each outcome target; writes metrics to episode trace on request
  - `swm/tests/swm2/wm/test_prequential.py` (new):
    - 30+ test cases covering seal/score pairing, log-loss values, Brier values, double-seal ValueError, unsealed returns None, wrong-target / wrong-id returns None, metrics breakdown, to_jsonl, CalibrationBin, calibration_error (perfect, miscalibrated, known ECE), calibration_report structure

- [ ] M2 offline replay evaluation (needs container / full benchmark data)
  - Plan: replay recorded transitions from `results/p2_dev/` through `PrequentialScorer`; compare `metrics()` against B.log baselines; write report to `experiments/p3/wm/replay_eval.json`
