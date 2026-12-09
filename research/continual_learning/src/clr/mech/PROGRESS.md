# RES-E progress (workstream E: learned representation and mechanism discovery; session 2; CPUs 98-99, 1 thread)

Brief: label-free mechanism discovery (src/clr/mech/), change detection + regime inference with the §15 six-step
failure protocol, false-spawn calibration under misspecified noise, E-B4 / E-B6 / E-B9 / E-B10 (levels 1-5) dev runs,
results/RES-E/REPORT.md. Dev seeds only.

## Log
- 22:15-22:50 UTC read preamble, README, DIRECTIVE Part 5 (§1-6, §15, §16, §22, §25, §36), RECOVERY, STATUS, SCHEMA,
  X3 PROPOSAL (§0-6), R2-ROUTE_on_X3, R2-CAUSAL_on_X3 (§0-3), REPRO-2_X3_VFML (§1-3), THEORY-R2 X3 rows,
  ROUTING_IMPOSSIBILITY §1-2, CONSOLIDATED_REVIEW Q7, bench contract + E-B4/E-B6/E-B9/E-B10 generators,
  CALIBRATION.md, evalx PROTOCOL/README/CHANGELOG/evaluator/learner_proc, worlds.py, planning.py, X3 fml.py API,
  components (RES-G LinearEvidence, FeatureFamily).

## Done
- 22:50-23:35 src/clr/mech: nig.py (NIG + FreshTracker), features.py (RES-G random_family feature maps), detect.py
  (GLR/BOCPD/CUSUM/PPC), structure.py (greedy evidence parent search), learner.py (MechLearner, six-step protocol),
  labelled.py (level-1 upper bound), identify.py (causal vs predictive labels), baselines.py (X3 wrapper, ridges,
  replay, oracle-segment), harness.py (prequential + assignment metrics).
- Tuning on seed 100 only: n_rff 128 / ls 1.5 (feature probe), detection features 24 RFF, reliability step compared on
  UNCLIPPED evidence (clipped comparison made big mechanism and big noise changes indistinguishable), extended
  window (128 rows) while the noise explanation is competitive. E-B6 seed 100: 6/6 versions, ARI 0.9996, delays 16 rows.
- Registered (experiments/REGISTRY.jsonl, actor RES-E): RES-E-CAL, RES-E-EB6, RES-E-EB4, RES-E-EB10, RES-E-EB9.

## Final state (00:25 UTC, all runs finished, nothing running)
- Done: RES-E-CAL (162 cells), RES-E-EB6 (105), RES-E-EB4 (72), RES-E-EB10 proxy (63) + interactive control (20,
  seed 0), RES-E-EB9 (45; x3 cells of seeds 0-1 rerun after a wrapper deep-copy fix), RES-E-EVALX (2 cells),
  tests/test_mech.py 9 passed, context-identifiability check (results/RES-E/ctx_identifiability.json).
- Report: results/RES-E/REPORT.md (write_report.py), tables results/RES-E/TABLES.md + tables.json (make_report.py),
  level table + verdicts computed from raw files (levels.py, verdicts.py).
- KB lines: src/clr/mech/KB_ENTRIES.md (C-RESE-1..13, Q-RESE-1..3, D-RESE-1).
- Deviations: CAL first pass superseded (mixed code versions; registry deviation); EVALX attempt-1 failure in the
  routing diagnostic (registry deviation); E-B9 x3 rerun; mech-bocpd/-cusum/-ppc CAL variants decide identically to
  mech (safety test each event) — monitors compared by alarm rates only.

## Next (for a later session)
1. Fix context association (reverse-direction test, merge-before-test, held-out validation) and rerun E-B10 L3/L4, E-B9.
2. Detector comparison with a real per-monitor trigger (test interval > event size).
3. Sealed seeds via clr.evalx for E-B4 / E-B9 / E-B10 proxy; independent rerun.
4. Interactive control with >= 3 seeds; agent-side action history for delayed effects (L5).
