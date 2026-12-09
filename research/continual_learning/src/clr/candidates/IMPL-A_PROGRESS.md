# IMPL-A progress (Phase 5 / Round 5, session 2)

Team IMPL-A: implements VCEN V0+/V1 and REX as evalx learners. Designed neither, scores neither (EVAL-P5 does).
CPUs 49 and 97 (<= 2 processes, 1 thread each). Write scope: src/clr/candidates/{vcen,rex}/, src/clr/candidates/__init__.py,
tests/test_candidates_a.py.

## Done
- Read: AGENT_PREAMBLE_S2, README, DIRECTIVE Part 5 (§1, §11, §12-14, §27-29), RECOVERY, STATUS, kb/SCHEMA,
  reviews/R5/PLAN.md; evalx README/PROTOCOL/CHANGELOG, learner_proc, core.Learner; SYN-VCEN DESIGN (all, incl. §9
  A1-A3); ADV-MATH_on_VCEN; ADV-FAIR_on_VCEN; SYN-SIMPLE DESIGN (§0-§6, §8); ADV-FAIR_on_REX; ADV-EMP_on_REX (already
  present); RES-G components (evidence, registry, exact_sum); RES-F routing (modules, routers.Engine, RoutedLearner).

- VCEN code written (src/clr/candidates/vcen/: schema, substrate, version, assign, learner). In-process dev checks
  (calibrate harness, dev seed 0): E-B6 V1 stream 0.958 (3 versions/slot); E-B4 V1 schema-free 0.531 (b0 1e-6) /
  0.622 (b0 1e-2) vs V0+ 0.349; E-B1 V0+ 1.000 incl. unit probes; save/load/continue bitwise; single vs batch 1e-15.
  Routability-off ablation on E-B4: 18-32 versions/slot, final -0.86 / 0.20 (the rule matters).
- REX code written (src/clr/candidates/rex/: readout, archive, learner). Dev checks: E-B4 REX-0 0.566 (1.04 MB <=
  1 MiB); E-B6 REX-C 0.966 (3 contexts, 2 spawns, 3 re-activations) after two fixes found in dev: the conflict test
  must exclude the window's own archived rows; sigma^2 = prequential EMA floored by the long-run residual (in-sample
  residual alone ~0 for a young context -> 13 spawns). E-B3 n_train 128 REX-C: 0 spawns (ADV-EMP: 6/6 seeds spawned).

- Coordinator message (ADV-EMP on REX) incorporated: REX gate variants (repaired main arm: symmetric, one aggregate
  held-out test; faithful design gate as *_design factories; 'off' ablation), repaired detector (calibrated sigma^2 with
  EMA frozen under suspicion, >= 2 consecutive events, same-input conflict test on post-change events), K_max policy
  'refuse' (over-capacity regime retracted + absorbed by no readout; design 'evict' kept for the faithful arm), skip
  kept at every budget, K_max monotone (largest-feasible running max; H yields), serialisation overhead reserved in
  the budget (saved file <= budget, tested), full state incl. archive/Adam/RNG/detector (fresh-process test).
- tests/test_candidates_a.py: 22 passed (80 s, CPU 49).

- Smoke queue DONE (dev seed 0, unregistered, clr.evalx, kill/restart bitwise in all 8 cells): VCEN E-B4 V1 0.602
  (V0+ 0.345), E-B6 V1 stream current-regime 0.964 (V0+ 0.357); REX E-B4 REX-0 0.602 (= design gate), E-B6 REX-C
  current-regime 0.969 (design 0.967). Tables: src/clr/candidates/{vcen,rex}/smoke_out/SUMMARY.md.
- READMEs (deviations, Round-4 changes), READY markers (factories + 4-config dev grids), IMPL-A_KB_ENTRIES.md written.

## Running
- Full test suite (tests/, CPU 97) -> src/clr/candidates/full_suite.log (one failure at ~17% to inspect).
- In-process dev re-check of the KB numbers with the final code (CPU 49) -> vcen/smoke_out/devcheck.log.

## Next
- Inspect full-suite failure; refresh C-IMPLA-3/-5 numbers from devcheck.log; final message.
