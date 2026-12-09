# NEXT_SESSION — exact resume state (coordinator keeps this current)

Last update: 2026-12-09 ~02:40 UTC, session 2.

State: Rounds 1-4 complete (R2 digest reviews/R2/SUMMARY.md, R4 digest reviews/R4/SUMMARY.md); research
workstreams RES-E/F/G, E-A1b, REPRO-1/2, CAM REHAB-A/B done; Phase 5 running (reviews/R5/PLAN.md: EVAL-P5 scores,
IMPL-A builds VCEN V0+/V1 + REX, IMPL-B builds certgate + CRISP-lite; RES-E MechLearner is the mechanism arm);
CAM REHAB-C and REHAB-VERIFY running. Older notes follow.
Round 1 complete (H1 finalised). Round 2 complete except R2-GEN (X1, H2 reviews drafted, finishing its
queues). Digest: reviews/R2/SUMMARY.md. Literature consolidated (lit/CONSOLIDATED_REVIEW.md, kb/papers_dedup.jsonl,
kb/lit_matrix.csv). Theory: theory/ROUTING_IMPOSSIBILITY.md, theory/FORGETTING_TAXONOMY.md. Benchmarks E-B1…E-B12
(src/clr/bench, registered designs). Observatory v1 (observatory/, rebuild `PYTHONPATH=src python -m observatory.build`).
REPRO-1 done. Running at this update (see STATUS.md table for CPUs): R2-GEN, E-A1b (runs done, analysis pending),
REPRO-2, EVAL-HARDEN, REHAB-A, REHAB-B, RES-G, RES-F, RES-E, Round 3 SYN-VCEN / SYN-MECH / SYN-SIMPLE / SYN-WILD.

## Session 3 (2026-12-09 ~21:55 UTC): Round 7 = the E-B4 follow-up (R7-EB4), RUNNING
- Design reviews/R7/PLAN.md (§8 = POST HOC R7-DEC-1); frozen predictions reviews/R7/PREDICTIONS.json (26) and
  PREDICTIONS_PH.json (6); learners experiments/R7-PLAN/learners/r7lb.py (routeL / pooledL / derppL); pre-registration
  commit b64e91b53. Workers: 12 on CPUs 48-55, 100-103, PIDs in experiments/R7-PLAN/logs/pids.log (kill / wait only those
  PIDs; never pgrep -f patterns). Order experiments/R7-PLAN/ORDER.txt (calib, hard_cue, post hoc, long stream).
- If interrupted: `CLR_SEALED_DIR=<sealed dir> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r7 FIRST_ID=<n> bash
  experiments/R7-PLAN/launch7.sh` (resumable); then `PYTHONPATH=src python experiments/R7-PLAN/drive7.py finalize
  $(cat experiments/R7-PLAN/ORDER.txt)` and `PYTHONPATH=src python reviews/R7/make_report7.py`; fold into REPORT.md.

## State at the end of session 2 (2026-12-09 ~08:30 UTC) — nothing running
- Final: REPORT.md (classification + 14 verdict answers), reviews/R5/REPORT.md (1,005 sealed cells), reviews/R6/REPORT.md
  (880 cells, byte-matched, 10 new sealed seeds), cam_rehab/INTEGRATION_REPORT.md, results/cam_rehab/C/REPORT.md,
  reviews/repro/REHAB-C-VERIFY_INDEX.md, REPRODUCE.md, Observatory (`PYTHONPATH=src python -m observatory.build`).
- Local only (gitignored, regenerable): results/**/items.npz, R5 tuning detail, C2 run*.npz, B5 state.npz,
  observatory/site/.
- Open follow-ups, by value:
  1. E-B4 is the one non-trivial surviving win (+0.028 over layout-given replay): rerun with more seeds and a
     layout-given DER++ / kNN, and test whether the margin comes from versioned statistics (two-version routed ridge).
  2. CAM: an arm that learns goal semantics from outcomes (Q-RCV-1); seal the context / retrieval memories in the
     operator; remove regime ids from eval episode ids (cam_rehab/C/rehab_c/tasks.py); a non-oracle lineage capability
     measure; a CAM-scale (85.6 M) rerun of the decisive Stage F contrasts.
  3. Benchmarks: budgets that bind (buffers hold the whole stream at >= 1 MiB); fix E-B7's train/sealed overlap (seed 0,
     one row); E-B2 and the E-B5 observable/noisy/missing levels; 10,000-shift long-horizon runs.
  4. REX-C's E-B9 IndexError (rex/learner.py `_try_commit`): repair only as a labelled post-hoc rerun.
  5. Optional: move experiments/R6-PLAN/learners/r6lb.py (layout-given baselines) into src/clr/baselines (shared code;
     R6 pinned it by sha256).

Resume steps:
1. `git fetch origin research/cam-continual-learning`; worktree `/workspace/agentrs-wt-clr`; `git status` — commit any
   agent output left uncommitted (agents never commit). Check sizes (results npz < 1 MB each; observatory/site is ignored).
2. For each team in STATUS.md marked running: read its PROGRESS.md. If not running and incomplete, relaunch with its
   brief (STATUS row + kb/AGENT_PREAMBLE_S2.md + reviews/R3/BRIEF.md for SYN-*) and "resume from PROGRESS.md".
3. Registry: append only via `clr.evalx.registry.append_event` (hash-chained; 35 early lines were appended by hand and are
   reported by `verify_chain` as unchained — known, not tampering). Merge KB: `python3 kb/tools/merge_kb.py <team KB_ENTRIES.md>` (idempotent).
4. Next: Round 4 adversarial review of reviews/R3/*/DESIGN.md (two non-author reviewers per design, counterexamples);
   then Phase 5 prototypes (V0-V3 + simple alternatives) by a non-designing implementation team, evaluated through
   src/clr/evalx by EVAL (not the implementers); CAM-REHAB continuation (Part 6 items 6, 9, 10); Observatory refresh.
Tests: `cd research/continual_learning && PYTHONPATH=src taskset -c <lane> /workspace/venvs/clr/bin/python -m pytest -q -p no:cacheprovider tests`.
CPU lane: 48-55, 96-103 only (Crucible 6 WORKSTREAMS_R.md reserves these for CLR; it owns 24-47, 80-95, 104-111).
Never CPUs 0-23/56-79, never GPUs. Two sleeping session-1 shells (RECOVERY.md §9) are harmless; leave them.
