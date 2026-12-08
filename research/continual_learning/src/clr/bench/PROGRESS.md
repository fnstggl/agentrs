# BENCH progress (session 2, agent BENCH, CPUs 96-97)

Write scope: src/clr/bench/, tests/test_bench.py, experiments/E-B*/, results/bench_calibration/.

## State at 22:15 UTC — DONE (nothing running)

- Generators E-B1…E-B12 (`src/clr/bench/eb01_exact.py` … `eb12_pareto.py`), registry `clr.bench.FAMILIES`,
  contract `contract.py` (Episode/Capability per PROTOCOL §3; adopted as canonical by evalx CHANGELOG v1.1/v1.2:
  dev seeds [0, 2^31), sealed [2^32, 2^62), named independent RNG streams, `overlap_allowed_splits`, `eval_points`,
  `adaptation`, `public_fields`, `meta` alias), helpers `_common.py`.
- Tests `tests/test_bench.py`: 67 passed in 5.5 s (determinism, public-event schema, label-column scan,
  indistinguishability probe, evalx leakage audit, split/seed disjointness, oracle-vs-trivial separability, E-B1
  minimum-norm exactness, E-B2 bounds, E-B5 ambiguity ordering, E-B6/E-B7/E-B8/E-B10/E-B11/E-B12 specifics, and an
  end-to-end run of the clr.evalx Evaluator on an E-B4 episode).
- Manifests `experiments/E-B<k>/MANIFEST.md` + `manifest.json`, status registered-design (not appended to
  experiments/REGISTRY.jsonl: coordinator / EVAL-HARDEN tooling). D0 deviations recorded for H8a/H8b, H10b, H12a
  (revised after dev calibration, original wording kept in the manifest).
- Calibration `results/bench_calibration/` (`CALIBRATION.md`, `summary.json`, `cells/*.json`, logs): 329 + 6 cells,
  0 failed; harness `src/clr/bench/calibrate.py` (resumable, atomic writes) + `calibration_report.py`.
  Pass 1 kept in `superseded_v1/` (MLP under-trained at 1 step/event; E-B12 replay sizing overshot; E-B9 novel-slot
  construction too easy).
- evalx compatibility: Evaluator (v1.2) ran E-B1, E-B2, E-B4, E-B5(history), E-B6, E-B9 episodes in a separate learner
  process with 0 failures (scratchpad smoke script; one case kept as a test).
- KB lines: `src/clr/bench/KB_ENTRIES.md` (C-BENCH-1…12, Q-BENCH-1…4, D-BENCH-1).

## Re-run
    PYTHONPATH=src taskset -c 96 python -m clr.bench.calibrate --worker 0 --n-workers 2   (and worker 1 on 97)
    PYTHONPATH=src python -m clr.bench.calibrate --report
    PYTHONPATH=src python -m pytest -q -p no:cacheprovider tests/test_bench.py

## Open (for the next agent)
- Q-BENCH-1: E-B10 levels 2/4/5 need a history-aware AgentView in clr.planning / evalx.
- Q-BENCH-2/3: E-B8 fresh-learner tuning; harder non-stationarity for loss-of-plasticity claims.
- E-B10 interactive calibration ran 1 seed at levels 1/3/5 only.
