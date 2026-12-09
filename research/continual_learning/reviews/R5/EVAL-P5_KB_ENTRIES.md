# EVAL-P5 proposed KB entries (format kb/SCHEMA.md; the coordinator merges)

## claims
- [C-EVALP5-1] clr.evalx v1.4 measures persistent bytes itself: at every evaluation row and restart point the
  learner's `state_dict()` is serialised by `clr.verify.save_state` and the evaluator counts array leaves at their
  stored dtype (npy headers) plus scalar leaves at their JSON length; a learner that keeps a raw archive in its state
  but self-reports only its base learner's bytes (`controls:HiddenArchive`) is flagged `bytes_underreported` and,
  with a budget set from its self-report, `over_budget`; the analytic learner's measurement equals 8(d^2 + dk) plus
  < 4 KiB of scalar leaves — [CODE src/clr/evalx/accounting.py, evaluator.py:_measure_bytes] [EMP-ours
  tests/test_evalx.py::test_bytes_measured_from_serialised_state_and_cpu_recorded,
  ::test_control_underreported_bytes_caught_and_budget_enforced]. Scope: max over rows and restart points, not over
  every training event.
- [C-EVALP5-2] Learner-process CPU is measured by the evaluator from /proc (schedstat per call, ns; utime+stime
  totals) and attributed to train / query / state / other, separately for the learner lineage (incl. restarted
  processes) and the evaluator's reference passes — [CODE src/clr/evalx/accounting.py:CpuMeter]. Self-reported
  `train_flops` is not used for matching (ADV-FAIR on REX O2).
- [C-EVALP5-3] In the shared venv every learner process that builds a torch optimiser spends ~9 s of CPU compiling
  torch._dynamo / sympy / torch.distributed sources (no .pyc shipped): measured 9.1 s CPU for one `Replay` build as
  root or nobody, 3.6 s with a read-only pre-compiled pycache prefix (results unaffected). Per-cell CPU comparisons
  must separate process start-up from training — [EMP-ours experiments/R5-PLAN (cProfile of torch.optim.Adam:
  builtins.compile 5.0 s over 1,077 modules), CHANGELOG v1.4 item 8].
- [C-EVALP5-4] Round-5 baselines `src/clr/baselines` (MLP+reservoir replay, DER++, exact / discounted RF ridge, kNN,
  LSH hash map, fresh-per-task, joint retraining, RES-E mech wrapper) are sized by one byte rule evaluated with the
  evaluator's own measurement (largest knob with measured state <= B - max(1 KiB, 0.2%)); 26 tests incl. bitwise
  restore + continued training for every arm — [CODE src/clr/baselines/sizing.py] [EMP-ours tests/test_baselines.py].

## open questions
- [Q-EVALP5-1] Byte budgets are enforced at evaluation rows and restart points only; a learner whose state grows
  between rows and shrinks before the next row is not caught. Measuring after every event costs one serialisation
  per event — worth it for the finalists?
- [Q-EVALP5-2] A "fresh learner per task" arm evaluated by rows is meaningless when the evaluator calls end_task
  (and the arm resets) before the row; its acquisition must be read from the within-segment curve (EVAL-P5 selection
  deviation, registry 2026-12-09). Should the evaluator take boundary-setting rows BEFORE end_task?

## disagreements
- (none yet)

## incident (for the coordinator, not a KB line)
- 2026-12-09 ~01:00 UTC (container clock): while restarting its own workers EVAL-P5 SIGKILLed pid 2293966, a
  `clr.evalx.learner_proc` with CPU affinity 98,99 (IMPL-B's lane), wrongly taken for an orphan of its own workers.
  The affected IMPL-B dev run shows a learner death caused by EVAL-P5, not by its learner.
