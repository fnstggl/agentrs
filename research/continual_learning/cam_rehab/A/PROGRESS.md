# REHAB-A progress (session 2)

Agent: REHAB-A. CPUs: 104-107 at launch; CPU 102 only after the first re-assignment; CPUs 96 + 102 (2 processes) since ~22:19 UTC. Earlier: CPU 102 only (1 process, 1 torch
thread; CPU 102 is also inside REPRO-2's 101-103 queue, so timings are on a shared CPU). Write scope: cam_rehab/A/,
cam_rehab/common/, results/cam_rehab/A/, experiments/CAM-REHAB-A*/.

## Done
- Read preamble, README, DIRECTIVE Part 5 §6/§30 + Part 6, RECOVERY, STATUS, SCHEMA, audit/CAM_LIVE_AUDIT.md (whole),
  audit/scripts/cam_baseline_probe.py, audit/cam_baseline_probe.json.
- Research copy of 14 CAM Live files (+9 reference-only) from c8db8c48a -> cam_rehab/common/camlive_c8db8c48a/
  (byte-identical; PROVENANCE.json with blob SHAs).
- cam_rehab/A/SYMBOLS.md: every Part 5 §30 symbol verified at c8db8c48a (file:line), schedule facts, 3 discrepancies
  with the audit text (none material).
- cam_rehab/A/INTERFACE.md (v1) for REHAB-B.
- camrehab package (cam_rehab/common/camrehab/): model (CAM modules verbatim + frozen proxy), store, learner (faithful
  schedule; single write path `apply_step`), agents (7 conditions), envs (controlled decision worlds on clr.worlds +
  sealed evaluator), harness (learner in a separate spawned process), metrics, selftest. Selftest passes (in-process and
  subprocess).
- Env tuned (dev seeds only): informative regime random 0.31 vs true-model planner 0.62 success; sparse regime success
  impossible by construction.
- Sanity (dev seed, not a result): parametric condition learns: held-out success 0.31 -> 0.41-0.44 in 120 episodes.
- Registered CAM-REHAB-A1 (experiments/CAM-REHAB-A1/manifest.json; registry experiments/CAM-REHAB-A/REGISTRY.jsonl).

## State: COMPLETE (2026-12-08 ~23:45 UTC). Nothing of REHAB-A is running.
- A1 (6 cells), A2 (35), A3 (9 + 9 probe v2), A4 (51): all DONE, 0 FAILED; registry events in
  experiments/CAM-REHAB-A/REGISTRY.jsonl (registered / started / deviation / completed).
- Analyses: results/cam_rehab/A/*/summary.json, item7_audit.json, param_map.json, write_path_check.json, 4 figures.
- Write-up: cam_rehab/A/RESULTS.md (§1-7), FAITHFULNESS.md, SYMBOLS.md, INTERFACE.md v1.2, KB_ENTRIES.md
  (C-REHABA-1..12, Q-REHABA-1..3, D-REHABA-1).
- Logs gzip-compressed (results/cam_rehab/A 59 MB incl. 20 MB of .pt states needed to rerun A3); analysis readers
  handle .gz; summaries verified identical before / after compression.

## Next (for a later session)
1. Port camrehab.harness to clr.evalx.learner_proc (uid isolation) + clr.evalx.sealed salts.
2. Non-Markov / long-history task family to test whether training the core becomes useful (Q-REHABA-2).
3. Retrieval vs parametric on generalisation splits (Q-REHABA-3); live-scale plasticity (Q-REHABA-1).

## Notes
- ~22:19 UTC lane change to CPUs 96,102: the old single queue was replaced by `scripts/run_lane.sh 102 fwd` and
  `run_lane.sh 96 rev` (cells claimed by RUNNING.lock, skipped when DONE); A1 informative seed 2 runs on CPU 96.
- BENCH / evalx reuse (coordinator request): the controlled environment is built on the same substrate as E-B10
  (`clr.worlds.WorldFamily`). E-B10 itself is a supervised transition stream + continuous-action control tasks
  (CEM), with no action proposals, no delayed verified outcomes and no LCL-compatible objectives, and the evalx learner
  process implements the supervised `observe / predict` contract, not interactive decisions; neither fits CAM's
  decision loop directly, and A1-A4 were registered and running on `camrehab.envs` when the request arrived. Not
  reused yet: evalx's stronger isolation (scrubbed environment, uid 65534) and `clr.evalx.sealed` salts; planned as a
  transport swap for `camrehab.harness` (recorded as a limitation in RESULTS.md).
- ~22:54 UTC CPU 100 added (lane 96,100,102). Lane shells 102/96 were restarted (their running Python children kept
  running and finished their cells) because an in-place edit of run_lane.sh could have corrupted the running bash
  readers; the script body is now a single function (edit-safe).
- REPRO-2 note (factored world models need an identification signal): the controlled environment gives no mechanism
  codes; the family label is public (as live objective families are); none of REHAB-A's learners is a factored world
  model, so the note does not change A1-A4.
