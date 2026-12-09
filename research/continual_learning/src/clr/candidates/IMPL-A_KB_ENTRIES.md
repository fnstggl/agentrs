# IMPL-A proposed KB lines (for the coordinator to merge into kb/claims.md, kb/open_questions.md, kb/disagreements.md)

Format kb/SCHEMA.md. All [EMP-ours] lines are implementer dev-seed checks (single team, dev seeds, mostly seed 0;
unregistered; not results, not independently rerun). Code commit: uncommitted working tree of
research/cam-continual-learning (the coordinator commits).

## claims.md

- [C-IMPLA-1] VCEN V0+/V1 (schema-free main arms + labelled schema-conditional arms) and REX-0/REX-C (repaired main
  arms + faithful `*_design` arms) exist as clr.evalx learners in `src/clr/candidates/{vcen,rex}`; 22 tests pass incl.
  fresh-process save -> load -> continue BITWISE for both, task ids / end_task provably unused (identical state
  digests), inference never mutates state, integrity digests equal the evaluator's recomputation — [CODE
  tests/test_candidates_a.py] [EMP-ours]
- [C-IMPLA-2] VCEN V1 reuses RES-F's Bayesian router unchanged (sticky HMM, fixed-lag smoother, belief carry-over,
  stream/independent query prior) with event-level steps and VCEN versions built on RES-G LinearEvidence + registry —
  [CODE src/clr/candidates/vcen/assign.py]
- [C-IMPLA-3] The Round-4-corrected routability heuristic (cross-fitted cue separation, one-sided 95% margin,
  usage-prior correction) is load-bearing on E-B4 schema-free (independent mode, dev seed 0, in-process harness, final
  code): with it 3-5 versions per slot and final 0.566 (b0 1e-6) / 0.591 (b0 1e-2), forgetting max 0.29 / 0.18; with
  it disabled 15-31 versions per slot, final 0.271 / 0.105, forgetting max 0.87 / 0.91, 10-14 MB of state —
  [EMP-ours, dev s0, clr.bench.calibrate, single seed; src/clr/candidates/vcen/smoke_out/devcheck.log]
- [C-IMPLA-4] With a tiny NIG noise prior (b0 = 1e-6) type-II ML can drive small versions (n < D) to lambda ~ 3e-6
  (observed with the pre-final code on E-B4, routability off: final -0.86); ADV-MATH O7's b0-dependence matters for V1,
  not only for E-B1 low-energy recovery — [EMP-ours, dev s0; superseded numbers, mechanism only]
- [C-IMPLA-5] VCEN V1 schema-free on E-B1 calib spawned 4 versions per slot (cue = all of x makes each new-dimension task
  look new; step-2 rank growth absorbed 16 events per slot but not all) and lowered the unit-probe score from 1.000
  (V0+) to 0.494 (final code re-check identical): a dev indication against P1.3 / for F3 — [EMP-ours, dev s0,
  clr.bench.calibrate, single seed; vcen/smoke_out/devcheck.log]
- [C-IMPLA-6] Two defects of the REX-C detector as read from the prototype, found while implementing: (a) a conflict test
  that compares the window with archived rows must exclude the window's own (already archived) rows, else it never
  fires (E-B6: 0 spawns); (b) sigma^2 = in-sample residual alone is ~0 for a young context and caused 13 spawns on E-B6
  calib; prequential EMA frozen under suspicion + floored by the long-run residual gave 3 contexts (2 spawns, 3
  re-activations), current-regime 0.969 in clr.evalx — [EMP-ours, dev s0]
- [C-IMPLA-7] The repaired REX-C (same-input conflict test, >= 2 consecutive events) spawned 0 contexts on E-B3 n_train 128
  (dev seed 6), where ADV-EMP found 2-4 spawns in 6/6 seeds with the prototype — [EMP-ours, dev s6, single seed]
- [C-IMPLA-8] clr.verify.save_state adds ~24 KB of serialisation overhead to a REX state (~60 arrays: zip headers,
  per-array digests, JSON tree); a byte rule judged on the saved file must reserve it (REX reserves 32 KB; saved file
  1,030,960 B at B* = 1 MiB in clr.evalx) — [EMP-ours]
- [C-IMPLA-9] clr.evalx's routing diagnostic (`Evaluator._routing`) raises IndexError when a learner's `route()` returns a
  2-D array (one column per output channel); seen with VCEN's former per-slot route (now encoded to shape (n,)); RES-F's
  `comp` router returns 2-D routes too — [CODE src/clr/evalx/evaluator.py:711]

## open_questions.md

- [Q-IMPLA-1] Tuning-grid size for Phase 5: VCEN READY lists 4 configurations, REX READY lists 4 (+ the design's 8);
  which size do the baselines get (R5 PLAN: "equal per arm")?
- [Q-IMPLA-2] VCEN/REX query mode (independent vs stream; REX-0 vs REX-C) is chosen per family from the evaluator's query
  protocol. Should the main comparison fix one mode for all families and report the per-family choice as
  protocol-conditional, like the schema-conditional arms?
- [Q-IMPLA-3] The REX-C "refuse" K_max policy keeps every readout intact but leaves an over-capacity regime unlearned by
  any readout; is a counted scratch readout (never promoted) preferable for EVAL-P5's §11 E/H accounting?

## disagreements.md

- [D-IMPLA-1] ADV-MATH O1(ii): routability must use "the mode's actual prior" (independent mode: usage counts, so a
  freshly spawned version needs D_B >= log(1/eps) + 1/2 log(n_old/n_new)) vs IMPL-A observation: the usage prior AT
  SPAWN TIME is not the steady-state query prior of a recurring regime, and the corrected rule blocks most spawns on
  E-B4 schema-free (23-42 blocked events per slot, dev s0, final code); IMPL-A implements ADV-MATH's form (plus a blocked-row
  buffer that lets later evidence raise the candidate's usage) and offers `routability="off"` — open; EVAL-P5's arms
  decide.
