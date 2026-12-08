# EVAL-HARDEN proposed KB lines (coordinator merges into kb/; format kb/SCHEMA.md)

Validation numbers come from `results/EVALX-VALIDATION/` (SUMMARY.md from metrics.recomputed.json, COMPARISON.md).

## kb/claims.md

- [C-EVALX-1] The CLR evaluator (`clr.evalx`) runs every learner in a separate interpreter that receives only public
  training events (x, y, declared public fields), `end_task` when the setting declares boundaries, and evaluation
  inputs, over a pickle-free JSON+raw-array channel; as root it drops the learner to uid/gid 65534, and a learner
  that tries to read the sealed salt (root, 0700) gets PermissionError and sees no CLR_* / token environment
  variables. Scope: OS permission barrier only — no seccomp / namespaces in this unprivileged container; not a
  defence against kernel exploits. — [CODE src/clr/evalx/learner_proc.py] [EMP-ours tests/test_evalx.py::test_learner_process_isolation]
- [C-EVALX-2] Every negative control of DIRECTIVE Part 5 §28 is detected by the evaluator's flags on a 4-task
  class-incremental episode: random function (no_acquisition), frozen-after-first-segment (plasticity_below_fresh,
  with zero forgetting), shuffled outcomes (no_acquisition), corrupted routing newest/random (forgetting_above_L3,
  worst > 0.5), no weight updates (no_persistent_state_change + no_acquisition), learning kept outside the persisted
  state (learning_outside_persistent_state + persistence_mismatch), destructive re-initialisation
  (forgetting_above_L3), answer peeking through an opened leak channel (canary_leak), query-adaptive learner
  (eval_impurity), protected-state tampering (integrity_violation; integrity_false_report when the learner lies),
  flaky predictions (explicit failure records, NaN cells, nothing substituted). The honest analytic reference raises
  none of these flags. — [EMP-ours tests/test_evalx.py, 19 tests, ~35 s on one CPU]
- [C-EVALX-3] Static leak audit: an undeclared event field and a private generator value inside a public field are
  hard errors; a declared public field that is constant within hidden segments and changes across them (the C5
  `task.id = family:seed` pattern that canaries cannot see) is reported as a task-identity surrogate; input columns
  constant within segments are reported as privileged context in x (the S3 compositional stream's task descriptor
  c_t is flagged, as designed). — [CODE src/clr/evalx/leakage.py] [EMP-ours tests/test_evalx.py::test_leakage_audit]
- [C-EVALX-4] Float64 AnalyticLearner predictions are NOT batch-invariant bitwise on this machine (OpenBLAS
  scipy-openblas 0.3.34, 1 thread): the same input predicted alone vs inside a 64-row mixed batch differs by up to
  ~3e-15 (0 of 20 rows bitwise on CI-gauss seed 0); classification labels never changed. Any bit-exact retention
  claim on probes must fix the evaluation batch layout (as clr.verify's protocol digest does) or use batch-invariant
  kernels (H2's condition). — [EMP-ours results/EVALX-VALIDATION/cls-analytic-rf1024__s0/checks.json rows[*].single_vs_mixed]
- [C-EVALX-5] Separate-process evaluation reproduces in-process `clr.core.run_stream` BITWISE: for analytic-rf1024,
  replay (M=200/500) and finetune-adam on CI-gauss (20 tasks) and S3-comp (50 trained + 20 held-out), seeds 0-2,
  every R[t,i] cell (18 cells; 400 or 2,500 per cell) and every held-out score equals both a fresh in-process rerun
  and the session-1 stored runs (max |diff| = 0.0); acc_final, forgetting_max, BWT and learning accuracy agree exactly;
  the session-1 baseline numbers are therefore reproduced bit-for-bit by an independent code path for evaluation
  (training code shared — a reproducibility check, not an independent reimplementation of the learners). Mixed-
  context batches of 64 vs run_stream's per-task batches of 100/128 gave identical outputs; single-sample queries
  never did (0 of 840 rows bitwise across 24 cells; max 3.4e-15 analytic float64, 5.7e-6 MLP float32 logits; labels
  identical) — row-count-1 BLAS paths differ. — [EMP-ours results/EVALX-VALIDATION/COMPARISON.md, comparison.json]
- [C-EVALX-6] Kill-and-restart persistence (save -> SIGKILL -> fresh process -> load_state_dict -> identical query
  layout) is bitwise for analytic-rf1024, replay and finetune-adam: 48/48 checks (mid-run and final, 24 cells incl.
  sealed seeds), and the R matrices of runs that were restarted mid-run equal uninterrupted in-process runs bitwise,
  so these learners' state_dicts are complete (weights, optimiser, buffers, RNG). Scope: same machine, same
  library versions, 1 thread. — [EMP-ours results/EVALX-VALIDATION/*/checks.json persistence]
- [C-EVALX-8] Under the evaluator (§11 C over rows, 4 seeds = 3 dev + 1 sealed, mean [95% t-interval]):
  analytic-rf1024 (exact cumulative ridge) on CI-gauss: forgetting mean 0.0074 [0.0036, 0.0112], worst 0.030,
  worst transient 0.053 — above the Level-3 milestones (0.005 / 0.02) despite joint-ridge exactness
  (capacity-induced interference, consistent with RET-G Thm 3); on S3-comp: mean 0.0037 [0.0019, 0.0055], BWT
  +0.070, but worst TRANSIENT forgetting 0.48 [0.25, 0.71] R^2 (old tasks dip and recover) — final-row metrics hide it.
  replay: CI-gauss mean 0.26, worst 0.56; S3-comp mean 0.038, worst 0.18. finetune-adam: CI-gauss mean 0.67, worst
  0.99; S3-comp mean 0.31, worst 1.11 (R^2 scale). — [EMP-ours results/EVALX-VALIDATION/SUMMARY.md]
- [C-EVALX-7] `clr.metrics` definitional notes (not changed, other teams depend on them): (a) `max_previous` and
  `bwt` use the within-task curve end measured BEFORE `end_task`, while DIRECTIVE §11 C defines F over evaluation
  rows R[k,i], k ∈ [i,t]; identical for learners whose end_task does not change predictions, different otherwise;
  (b) the ratio metrics `retention_vs_best_mean`, `adaptation_ratio_vs_fresh`, `auc_ratio_vs_fresh`,
  `plasticity_late_vs_fresh` divide signed R^2 scores and are meaningless (can invert) when the denominator is ≤ 0;
  (c) `mean_ci` returns a zero-width interval (m, m, m) for n = 1 instead of an undefined interval;
  (d) `clr.verify.flatten_tree` joins keys with '.' and '[i]', so `{"a.b": x}` and `{"a": {"b": x}}` get the same
  `tree_digest` (structural ambiguity; harmless for current learners, exploitable by a hostile state layout);
  (e) DEFECT, FIXED 2026-12-08: `summarize()["forgetting_mean"/"forgetting_p95"]` averaged UNCLIPPED best-minus-final
  values (best excludes the final row), so later improvements entered as negative forgetting; this underestimated
  forgetting_mean by up to 0.022 (factor 2.3 on comp-analytic s1); clipped now, old value kept as
  `forgetting_mean_signed`; numbers previously reported by H2/H3/IMPL-N via summarize() are low by that amount;
  (f) `clr.planning.control_summary` takes the max over ALL rows incl. rows before a task was trained (not fixed).
  evalx computes C over rows only, reports differences next to ratios and treats n = 1 intervals as undefined. —
  [CODE src/clr/metrics.py:31-41,50,58-61,85-113@45a31158] [CODE src/clr/verify.py:149-168@45a31158]
  [CODE src/clr/planning.py:810-823@45a31158] [EMP-ours results/EVALX-VALIDATION/comparison.json]

## kb/open_questions.md

- [Q-EVALX-1] The fresh-learner plasticity ratio (§11 D, Level-3 "≥ 95% of a matched fresh learner") is not a pure
  plasticity measure on single-head class-incremental streams: a fresh learner solves a 2-class problem, the
  cumulative learner a 2t-class problem. A capacity-limited exact learner (analytic, 64 random features) scores late
  ratio 0.82 with no optimisation-induced plasticity loss. Which reference makes the criterion fair (fresh learner
  with the same output space? fresh learner trained on the union?) — [EMP-ours tests run, see PROGRESS.md]
- [Q-EVALX-2] §11 E recoverability with tolerance 0.005 is below the resolution of a 100-item sealed split (0.01):
  "lost under budget" then counts one-item fluctuations. Use a statistical criterion (item-level paired test) or a
  resolution-aware tolerance? — [EMP-ours results/EVALX-VALIDATION/*/metrics.json E]
- [Q-EVALX-3] E-B10 (continual RL, events without x/y) has no scoring path in the evaluator yet: it needs
  evaluator-side environment rollouts against the learner's policy/model through the same process boundary.

## kb/disagreements.md

- [D-EVALX-1] "Chance" for forward transfer on class-incremental capabilities: evalx uses the majority-class rate of
  the capability's sealed labels (a learner that knew the label subset); an untrained single-head learner cannot
  reach it, so forward_transfer_vs_chance is negative by construction (−0.54 on CI-gauss). Alternative: 1/n_classes
  over the whole head. — open; evalx reports both vs-chance and vs-fresh.
