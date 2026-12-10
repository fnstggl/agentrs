# NEXT_SESSION — exact resume state (coordinator keeps this current)

Last update: 2026-12-10 ~02:45 UTC, session 3 (Round 7 done; nothing running).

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

## Session 3, later (2026-12-10 ~04:20 UTC): DIRECTIVE Part 7 — the DNI programme. READ THIS FIRST
- The operator re-scoped the initiative: Developmental Neural Intelligence (DIRECTIVE.md Part 7, verbatim). The
  standing instructions are `CLAUDE.md` and the `continual-intelligence-research` skill (`.claude/skills/`).
  Workstream: `dni/` (CHARTER, FRONTIER, HYPOTHESES, FAILED_IDEAS, TEAMS, REVIEWS, AGENT_PREAMBLE, lab/ harness).
- Wave 1 (background agents, started ~04:45Z): R8 (Tier-1 engineering, CPUs 100-102), A (developmental growth, 48-49),
  RD (continual feature learning, 50-51), E (fast/slow consolidation, 52-53), D (compositional + Tier-2 benchmark,
  54-55), F (continual LMs on SmolLM2, 96-99), I1 / I2 (blind radical architectures), J (commercial demo + Tier-4
  benchmark audit), KS (research-skill security review). Each writes only in `dni/teams/<id>/` with PROGRESS.md.
- If interrupted: read each `dni/teams/*/PROGRESS.md`; relaunch unfinished teams with their brief (the TEAMS.md row +
  AGENT_PREAMBLE + "resume from PROGRESS.md"). Wave 2 (G, B, H, K critics) starts when wave-1 proposals land.
- Known failing test (pre-existing, not caused by R8; fails on the committed tree too): tests/test_observatory.py::
  test_forgetting_matches_independent_evaluator on P1-R5-SCREEN-EB6 calib-derpp sealed0 (acc_final 0.837 vs -0.185). Investigate.
- Data: `data/` (gitignored): CIFAR-100 and MNIST, md5-pinned in `dni/lab/data.py`; re-download from the
  publishers if missing.

## Session 3 (2026-12-09 ~21:55 UTC → 2026-12-10 ~02:45 UTC): Round 7 = the E-B4 follow-up (R7-EB4), DONE — nothing running
- Result: reviews/R7/REPORT.md (510 / 510 sealed cells, 0 failed), folded into REPORT.md §0, §3b, §5; KB C-R7-1..7,
  Q-R7-1..3, D-R7-1 merged. Design reviews/R7/PLAN.md (§8 R7-DEC-1, §9 R7-DEC-2, both post hoc); frozen predictions
  PREDICTIONS.json (26: 17 held), PREDICTIONS_PH.json + PREDICTIONS_PH2.json (12: 7 held).
- Answer: on clean-cue E-B4 the mech-layout margin (+0.025 over layout-given replay, n 50) is matched by that replay
  with 2-4x more steps and beaten by a constant-memory cue-routed exact ridge (routeL, +0.022, post-hoc threshold);
  archive refits contribute nothing. Under a weak cue (hard_cue) mech-layout beats every layout-given baseline
  (+0.031..+0.096, n 10, calib-tuned baselines). On a 30,720-row stream its archive reaches 8-9 MiB and it trails
  1 MiB replayL / routeL.
- Known nit: drive7.py `sidecar()` uses a fixed tmp name, so two workers racing on one cell can crash one worker
  (worker14 once, R7-TUNE-EB4PH; the cell completed via another worker). Use a per-pid tmp name if reused.
- Large local-only files: results/R7-CONF-EB4LONG*/**/resources.json (gitignored; regenerable by rerunning the cell).
- Operator review after R7 (2026-12-10): asked whether anything actually stops forgetting and whether the search was
  broad enough. Answer: the literature and baselines were broad; the experiments were not (small CPU-scale streams
  where memory never bound; one candidate family; R6-R7 chased a +0.025 E-B4 margin). Operator: "Yes, plan it".
- Next, by value:
  1. **Round 8 (R8-HARD), DRAFT plan `reviews/R8/PLAN.md`** — the regime where forgetting binds: Split CIFAR-100
     class-incremental from scratch (E-B13), 1,000-task rotated/permuted MNIST (E-B14), the same CIFAR split on frozen
     CLIP features (E-B15), an optional SmolLM2-135M fact-injection pilot (E-B16); memory budgets at 0.04-10 % of the
     stream; replay / no-buffer / plasticity / frozen-pretrained baselines; candidates C-LATENT, C-CLS, C-REPLAST,
     C-MEMLAYER. First step: evalx v1.5 (uint8 payloads, dataset-backed families), data download, CNN backbone.
     Awaiting the operator's go-ahead; GPU tier only if the operator lends GPUs 2-3.
  2. Parked: Q-R7-1 (outcome-informed routeL on hard_cue) and Q-R7-2 (bounded mech archive) — they refine a < 0.06
     effect on a 4-d synthetic cue (R8 PLAN §5 stopping rule).
  3. The session-2 list below (CAM goal semantics, REX-C E-B9 repair).

## State at the end of session 2 (2026-12-09 ~08:30 UTC) — nothing running
- Final: REPORT.md (classification + 14 verdict answers), reviews/R5/REPORT.md (1,005 sealed cells), reviews/R6/REPORT.md
  (880 cells, byte-matched, 10 new sealed seeds), cam_rehab/INTEGRATION_REPORT.md, results/cam_rehab/C/REPORT.md,
  reviews/repro/REHAB-C-VERIFY_INDEX.md, REPRODUCE.md, Observatory (`PYTHONPATH=src python -m observatory.build`).
- Local only (gitignored, regenerable): results/**/items.npz, R5 tuning detail, C2 run*.npz, B5 state.npz,
  observatory/site/.
- Open follow-ups, by value:
  1. (DONE in session 3 as Round 7, see above.) E-B4 is the one non-trivial surviving win (+0.028 over layout-given
     replay): rerun with more seeds and a layout-given DER++ / kNN, and test the versioned-statistics explanation.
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
