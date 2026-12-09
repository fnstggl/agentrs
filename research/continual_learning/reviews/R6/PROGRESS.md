# R6-CONFIRM progress (Round 6 confirmation) — resume file

Agent R6-CONFIRM, session 2. Lane: CPU 53 only (light work, one process) while Round-5 workers run
(`pgrep -f "R5-PLA[N]/drive.py work"`); afterwards CPUs 48 49 50 51 (<= 4 processes, 1 thread each).
Writes: reviews/R6/, experiments/R6-*/, results/R6-*/, experiments/R6-PLAN/ helper modules, tests/test_r6_*.py.

## State
- 2026-12-09 ~06:00 UTC: read preamble, README, DIRECTIVE 5-6, RECOVERY, STATUS, SCHEMA, R5 PLAN/DECISIONS/PROGRESS/
  REPORT, R3 REQUESTS (B-RP-L), infra (make_manifests, drive, runner, sealed, sizing, baselines, learner_proc).
  R5 still finishing E-B5 (10 workers alive). R5 max measured bytes of the candidates (famx bytes_max, 5 seeds):
  EB4 mech-layout 1587 KiB; EB3 crisp-*-schema 2500, v0p_schema 7919, v1 9322; EB6 v1 3949, rexc 626;
  EB7 certgate 84, crisp-posthoc100 374 KiB.
- NEXT: write layout-given baselines (experiments/R6-PLAN/learners/r6lb.py) + tests, sizing, manifests, PLAN.md
  with frozen predictions, registration; then run when R5 workers have exited.
- 06:00-06:08 UTC: r6lb.py (ridgeL / replayL / knnL), r6sizing.py, r6select.py, drive6.py, make_manifests6.py,
  warm_pycache6.py written; tests/test_r6_layout_baselines.py 11 passed (CPU 53). Dev-seed-7 probe (unregistered)
  logged in experiments/R6-PLAN/logs/smoke_dev7.txt. Predictions frozen: reviews/R6/PREDICTIONS.json sha256
  95aff634b8ac13790f82c85367a693d6e7f81b23aea4a0f925a473f2ee324563 (a first draft b0ea2617... had a keyword bug in two
  entries — `primary` held a note string — and was replaced BEFORE any registration or run). PLAN.md written.
- 06:02 UTC: R5 workers gone (pgrep empty; R5 finalised by the coordinator 05:56).
- 06:08 UTC REGISTERED (experiments/REGISTRY.jsonl, actor R6-CONFIRM): R6-TUNE-EB4L b60168b73295e7b3,
  R6-TUNE-EB3L c4d012e5d180ec87, R6-CONF-EB4 05dcd81ec9484b06, R6-CONF-EB3 686074870e0c72a2,
  R6-CONF-EB7 37fcc66174f05345, R6-CONF-EB6 7feacdea690e2a7b (manifest sha256 prefixes); "started" events 06:09.
- 06:09 UTC RUNNING: 4 workers (drive6.py work, CPUs 48 49 50 51, pids in experiments/R6-PLAN/logs/pids.log),
  order experiments/R6-PLAN/ORDER.txt. Status: `PYTHONPATH=src python experiments/R6-PLAN/drive6.py status
  $(cat experiments/R6-PLAN/ORDER.txt)`. Restart after interruption: same launch command (DONE cells skipped, stale
  claims reclaimed): `CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r6 bash
  experiments/R6-PLAN/launch6.sh`. Graceful stop: `touch experiments/R6-PLAN/STOP` (remove before relaunch).
- NEXT: report generator reviews/R6/make_report6.py (+ r5_regen.py), KB_ENTRIES.md; finalize when all cells terminal.
- 06:12 UTC: R6-TUNE-EB4L complete; selection results/R6-CONFIRM/tuning/EB4L/SELECTION.json (dev seed 1000):
  ridgeL cfg4 {lam 1, scale 1}, replayL cfg7 {lr 3e-3, replay_batch 64, steps 4}, knnL cfg4 {k 7}.
  R5 report regenerated into results/R6-CONFIRM/r5_regen/ (experiments/R6-PLAN/r5_regen.py): section 0 identical to
  reviews/R5/REPORT.md (05:53); reviews/R5 untouched. Report generator reviews/R6/make_report6.py written and run on
  partial data. Light work (status, report) stays on CPU 53, one process; cells only on 48-51.
- 06:35 UTC: R6-CONF-EB4 COMPLETE (170/170 cells). Interim (generated report): mech-layout 0.919 vs replay@2M 0.716,
  paired +0.202 [0.172, 0.232] (advantage confirmed at matched bytes; 10/10 seeds <= 2 MiB, max 1725 KiB, 0/10 <= 1 MiB);
  vs schema-matched replayL@2M 0.891: +0.028 [0.016, 0.040] (advantage, Holm p 4.8e-4), vs knnL +0.037 [0.020, 0.055];
  replayL - replay = +0.174 (the declared layout accounts for ~86% of the gap). P-R6-EB4-5/6 (tie) REFUTED.
  Budget non-binding for replay/derpp/knn (1M == 2M outputs). Results ~0.3 MB per cell (items.npz ~160 KB).
- 07:17 UTC LANE CHANGE (coordinator message; operational only, NO design change): lane widened to CPUs 48-52, 54, 55,
  97-103 (<= 14 concurrent processes, 1 thread each); CPUs 53 and 96 are the coordinator's reserve, so R6 no longer
  uses CPU 53 (my CPU-53 wait loop was stopped). The 4 running workers (ids 0-3, CPUs 48-51) were left alone; 9 more
  workers added to the same queue (ids 4-12 on CPUs 52 54 55 97 98 99 100 101 102; pids in logs/pids.log; DONE cells
  skipped, claim files shared). CPU 103 is kept for R6's light work (status, report generation, wait loop), so R6 runs
  at most 13 workers + 1 light process. Interim at 07:14: R6-CONF-EB4 170/170, R6-TUNE-EB3L 16/16 (selection
  ridgeL cfg3 {lam 0.1, scale 0.5}, replayL cfg7), R6-CONF-EB3 253/320; EB7 / EB6 pending.
- 07:31 UTC ALL DONE: 880 / 880 cells terminal, 0 failures (R6-TUNE-EB4L 24, R6-TUNE-EB3L 16, R6-CONF-EB4 170,
  R6-CONF-EB3 320, R6-CONF-EB7 220, R6-CONF-EB6 130); all 13 workers exited ("nothing runnable"); `drive6.py finalize`
  appended "completed" registry events and results/<exp>/SUMMARY.md. reviews/R6/REPORT.md generated (840/840 sealed
  cells; figures/, report_data/). KB proposals: reviews/R6/KB_ENTRIES.md. Predictions: 20 held, 8 refuted.
- Verdicts (registered rule): EB4 mech-layout advantage confirmed at matched bytes (+0.202 vs replay@2M) and a residual
  advantage over the schema-matched baselines (+0.028 vs replayL); EB3 crisp-design-schema advantage only at unmatched
  bytes (tie with ridge@4M, reversed by ridgeL@4M), crisp-posthoc100-schema confirmed vs ridge@4M (+0.021) but
  tie-equivalent with ridgeL@4M, v0p_schema and v1 reversed at matched bytes; EB7 certgate tie-equivalent with kNN,
  crisp-posthoc100 reversed; EB6 v1 / rexc tie-equivalent with ridge_disc.
- Flags (generated in REPORT §6): E-B3 privileged_context_in_x on every cell (also R5: descriptor constant per task,
  family design); E-B7 sealed seed 0 has 1 train/sealed duplicate row (train_eval_overlap on all 22 arms, paired);
  mech-layout bytes_underreported (self-report only) in 4/10 seeds; routing_impure for VCEN as in R5.
- Disk: results/R6-* ~365 MB total; items.npz 227 MB over 880 cells (max 0.5 MB each) — coordinator decides .gitignore.
- Nothing of R6 is running. Light work used CPU 53 until 07:17, CPU 103 afterwards.
