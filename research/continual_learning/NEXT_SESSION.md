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

## In flight (read first; 2026-12-09 ~07:55 UTC)
- Done this session: Round 5 sealed screening (reviews/R5/REPORT.md), REHAB-C final (results/cam_rehab/C/REPORT.md),
  REHAB-C-VERIFY (reviews/repro/REHAB-C-VERIFY_INDEX.md), CAM integration report (cam_rehab/INTEGRATION_REPORT.md),
  REPRODUCE.md, REPORT.md v3 (only §3 Round 6 open).
- **R6-CONFIRM** running (CPUs 48-52, 54-55, 97-103): byte-matched, 10 new paired sealed seeds, layout-given baselines.
  Status: `PYTHONPATH=src python experiments/R6-PLAN/drive6.py status $(cat experiments/R6-PLAN/ORDER.txt)`. Relaunch
  after an interruption: `CLR_SEALED_DIR=<sealed dir, see coordinator memory> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r6
  bash experiments/R6-PLAN/launch6.sh` (resumable; graceful stop: touch experiments/R6-PLAN/STOP). Report:
  `PYTHONPATH=src python reviews/R6/make_report6.py` -> reviews/R6/REPORT.md. Then: commit results/R6-* (items.npz
  ignored), merge reviews/R6/KB_ENTRIES.md, update REPORT.md §0/§2/§3/Q12 and the classification, rebuild the
  Observatory, `python3 kb/tools/make_reproduce.py`.
- Open follow-ups (not started): remove regime ids from eval episode ids in cam_rehab/C/rehab_c/tasks.py; seal context /
  retrieval memories in the operator; an outcome-learned-goal arm (Q-RCV-1); repair REX-C's E-B9 IndexError
  (rex/learner.py `_try_commit`) only as a labelled post-hoc rerun; V2-V6, E-B2, long-horizon (10,000-shift) runs.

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
