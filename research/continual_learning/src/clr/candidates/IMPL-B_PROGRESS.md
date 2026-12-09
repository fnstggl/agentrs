# IMPL-B progress (Phase 5 / Round 5, session 2) — resume file

Team IMPL-B: implements `certgate` (RES-G certified gated features, E-B7 arm) and `crisp` (CRISP-lite: CRISP-0c sealed
operator + Round-4 changes; pool-vs-isolate as `crisp-design` and the POST-HOC `crisp-posthoc100`) as clr.evalx
learners. Designed neither, scores neither (EVAL-P5 registers, runs and scores). CPUs 98-99 (<= 2 processes,
1 thread each). Write scope: src/clr/candidates/{crisp,certgate}/, tests/test_candidates_b.py, this file,
IMPL-B_KB_ENTRIES.md. Dev-seed smoke runs only (never sealed seeds, never R5 manifests).

## Done
- 2026-12-09 ~00:45 UTC read: AGENT_PREAMBLE_S2, README, DIRECTIVE Parts 5-6, RECOVERY, STATUS, kb/SCHEMA,
  reviews/R5/PLAN.md, reviews/R4/SUMMARY.md, evalx README/PROTOCOL/CHANGELOG/learner_proc/evaluator (row loop,
  integrity, persistence, accounting), core.Learner, components learners/registry/admission/evidence (API),
  experiments/RES-G-EB7 manifest + results, SYN-WILD DESIGN + checks (crisp0, crisp0b, run_checks), ADV-EMP_on_CRISP,
  ADV-CAM_on_CRISP, ADV-EMP poolrule check (EV-pool / t100), bench E-B7 / E-B3 generators.

- ~00:55 certgate package written (src/clr/candidates/certgate/learner.py: CertGateLearner = subclass of
  clr.components ExpansionLearner[certzero]; base "affine" (RES-G-EB7 config) or "rf" (exact RF-ridge base)).
  In-process dev check E-B7 seed 0: base affine = RES-G's numbers (phase-1 0.956, phase-2 0.691, 1 admission
  exact:case1, self bytes 75,130 = RES-G-EB7 seed 0); base rf: phase-1 -1.0, 0 admissions (the RF base absorbs
  phase 2; certificates inert) -> base in {affine, rf} is a grid hyper-parameter (R5-DEC-2), D-IMPLB-1.
- ~01:00 crisp package written (blocks.py, learner.py, util.py). Port equivalence (Round-4 flags at prototype
  values): bitwise A, B, W, lambda at EVERY batch vs CRISP-0c (E-B7 calib s3, 200 batches, 6 local blocks, seal 121)
  and vs ADV-EMP EV-t100 (E-B7 calib s6, 200 batches; E-B3 calib s6 tensor, 120 batches, 0 blocks = W0).
- tests/test_candidates_b.py written.

- 01:05-01:10 UTC: 27/27 tests pass (34 s, CPUs 98-99). crisp default solver -> "triangular" (2.3x faster on E-B7;
  "prototype" kept for the equivalence tests). Dev flag exploration (in-process, E-B7 calib/gap, seeds 0-1): the R4
  exclusion margin removes ADV-EMP's gap counterexample (phase-1 forgetting 0.33/0.12 -> 0.0002/0.0006) at a phase-2
  cost (0.656/0.740 -> 0.536/0.631); see crisp/README.md §6.
- READMEs (crisp, certgate) and READY files (JSON; 8-config grids per R5-DEC-1, read from reviews/R5/DECISIONS.md and
  src/clr/baselines/grids.py) written.

- 01:10-01:18 smoke (dev seed 0, clr.evalx): certgate 4/4 cells done (E-B7 calib/gap/overlap affine base, E-B3 rf
  base; persistence bitwise, bytes self-report ok). crisp E-B7 cells ran; E-B3 design-concat FAILED the evaluator's
  output-bitwise persistence check with equal digests -> layout defect (Fortran-ordered weights from
  solve_triangular vs C after reload). Fixed (learner._solve, blocks.rowdot -> C order), regression test added,
  30/30 tests pass; superseded crisp smoke files moved to crisp/smoke/superseded_pre_layout_fix/ (NOTE.md).

- 01:20-01:35 crisp smoke re-run with the fix: 10/10 crisp cells + 4/4 certgate cells DONE, 0 failures. Table below
  (generated from crisp/smoke/*.json and certgate/smoke/*.json; dev seed 0, clr.evalx, uid-isolated learner,
  mid + final kill-and-restart; SMOKE ONLY - EVAL-P5 scores the arms).
- 01:35-01:40 compute check of the heaviest crisp grid point (family concat, D_local 256, kappa 3; E-B7 dev seed 2,
  in-process): design rule calib / overlap 108 / 164 s training, max 6.8 / 10.7 s per event, 9 local blocks,
  D = 2,826, 32.2 MB state; posthoc100 23 / 37 s, 1 block, 2.5 MB. Feasible under evalx's 900 s per-call timeout.

### Smoke table [EMP-ours: IMPL-B, dev seed 0, single run per cell, not an evaluation]
| cell | final sealed R² by group | C forgetting mean / worst | persistence (digest+bitwise, mid/final) | single=mixed bitwise | purity | max measured bytes | byte self-report | integrity units ok (checks) | local blocks / admissions | seal batch | evalx flags | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| eb3-calib-certgate | task 0.757, novel 0.695 | 0.0596 / 0.2820 | Y/Y | N | Y | 977,752 | ok | None (0) | 1 | - | plasticity_below_fresh, forgetting_above_L3, privileged_context_in_x | 31 |
| eb7-calib-certgate | phase1 0.956, phase2 0.691, shell 0.635 | 0.0055 / 0.0337 | Y/Y | N | Y | 86,452 | ok | None (0) | 1 | - | forgetting_above_L3 | 20 |
| eb7-gap-certgate | phase1 0.946, phase2 0.658, shell 0.613 | 0.0128 / 0.1064 | Y/Y | N | Y | 86,442 | ok | None (0) | 1 | - | forgetting_above_L3 | 21 |
| eb7-overlap-certgate | phase1 -0.604, phase2 0.606, shell 0.572 | 0.7700 / 1.8285 | Y/Y | N | Y | 86,420 | ok | None (0) | 1 | - | forgetting_above_L3 | 19 |
| eb3-calib-crisp-design-concat | task 0.830, novel 0.716 | 0.0443 / 0.1678 | Y/Y | Y | Y | 1,241,800 | ok | None (0) | 0 | None | plasticity_below_fresh, forgetting_above_L3, privileged_context_in_x | 69 |
| eb3-calib-crisp-design-tensor | task 0.862, novel 0.837 | 0.0323 / 0.2825 | Y/Y | Y | Y | 2,554,909 | ok | None (0) | 0 | None | forgetting_above_L3, privileged_context_in_x | 148 |
| eb3-calib-crisp-posthoc100-concat | task 0.839, novel 0.730 | 0.0360 / 0.1656 | Y/Y | Y | Y | 1,241,804 | ok | None (0) | 0 | None | plasticity_below_fresh, forgetting_above_L3, privileged_context_in_x | 60 |
| eb3-calib-crisp-posthoc100-tensor | task 0.898, novel 0.865 | 0.0116 / 0.0390 | Y/Y | Y | Y | 2,554,912 | ok | None (0) | 0 | None | forgetting_above_L3, privileged_context_in_x | 99 |
| eb7-calib-crisp-design | phase1 0.964, phase2 0.606, shell 0.589 | 0.0008 / 0.0107 | Y/Y | Y | Y | 1,786,873 | ok | True (8) | 5 | 121 | - | 19 |
| eb7-calib-crisp-posthoc100 | phase1 0.964, phase2 0.566, shell 0.504 | 0.0014 / 0.0147 | Y/Y | Y | Y | 690,681 | ok | True (8) | 3 | 121 | - | 12 |
| eb7-gap-crisp-design | phase1 0.964, phase2 0.536, shell 0.452 | 0.0013 / 0.0121 | Y/Y | Y | Y | 1,186,640 | ok | True (8) | 4 | 121 | - | 21 |
| eb7-gap-crisp-posthoc100 | phase1 0.964, phase2 0.539, shell 0.426 | 0.0012 / 0.0121 | Y/Y | Y | Y | 704,725 | ok | True (8) | 3 | 121 | - | 16 |
| eb7-overlap-crisp-design | phase1 -0.480, phase2 0.319, shell 0.145 | 0.0150 / 0.0815 | Y/Y | Y | Y | 3,409,914 | ok | True (19) | 7 | 11 | no_acquisition, plasticity_below_fresh, forgetting_above_L3 | 37 |
| eb7-overlap-crisp-posthoc100 | phase1 0.058, phase2 0.570, shell 0.514 | 0.2278 / 0.8144 | Y/Y | Y | Y | 681,219 | ok | True (8) | 3 | 121 | forgetting_above_L3 | 36 |

Notes: certgate's predict is RES-G's BLAS path (single vs mixed equal within tolerance, not bitwise; no evalx
batch_dependence flag). E-B3 `privileged_context_in_x` is the evaluator's leakage audit flagging E-B3's public
task descriptor columns (a benchmark property). crisp E-B3 cells grew no local block (no seal; nothing to declare as
an integrity unit). crisp-design on E-B7 overlap sealed at batch 11 (a phase-1 growth: the affine family misfits the
weak phase-1 relation), the "sealed too early" failure DESIGN §8.2 item 5 describes.

## Running
- (nothing; no IMPL-B process alive)

## Next
- (handed back) EVAL-P5: grids in crisp/READY and certgate/READY; optional diagnostics(x) call for BC.2 (Q-IMPLB-1).

## Next (original plan, done)
1. certgate package (subclass of clr.components ExpansionLearner, variant certzero; RF-ridge or affine base)
2. crisp package (port of CRISP-0c + EV-t100 rule, Round-4 changes as flags; equivalence test vs the prototypes)
3. tests/test_candidates_b.py; dev-seed smoke runs through clr.evalx.Evaluator (E-B7 calib/gap, E-B3 calib)
4. READMEs, READY markers, KB entries
