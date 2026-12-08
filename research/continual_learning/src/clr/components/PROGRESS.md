# RES-G progress (workstream G, session 2; CPU 48, 1 thread)

Brief: Component A (versioned feature registry + transactional admission), Component B (exact local evidence
mechanisms), solver study, E-B7 through the evaluator, Component G probe on E-B2 / E-B12. Dev seeds only.

## Log
- 22:20 UTC read preamble, README, DIRECTIVE Part 5 §1-8, §12-14, §19, §24-25, RECOVERY, STATUS, SCHEMA, X1/X2/H1
  proposals (relevant sections), R2-NUM on X1/H1, E-A1 RESULTS, analytic.py, verify.py, evalx (PROTOCOL, README,
  CHANGELOG, runner, learners), bench (contract, E-B1, E-B2, E-B4 header, E-B7, E-B12). CPU 48 measured idle (5%).
- E-A1b: still running (results/E-A1b has raw/ but no RESULTS.md at 22:20).

## Done
- 22:40 src/clr/components/{exact_sum,evidence,registry,admission,solvers,learners,sparse_memory}.py;
  tests/test_components.py (27 tests pass, CPU 48).
- 22:42 E-B7 tuning on tuning seed 100 (results/RES-G/eb7_tuning.json); manifest experiments/RES-G-EB7/manifest.json
  REGISTERED (REGISTRY.jsonl, git ca9802fdc; actor field says EVAL-HARDEN = registry default, registrant RES-G).
- 22:50 RES-G-SOLVERS manifest registered (actor RES-G); run.py + analyze.py written.
- E-A1b RESULTS.md landed (read; cited in NOTES.md).

- 23:20 RES-G-EB7 complete (60/60 cells DONE, 0 failed); remetric run after EVAL-HARDEN's update
  (metrics.recomputed.json); analysis results/RES-G/eb7/{analysis.json,RESULTS_TABLES.md}; NOTES §4.
- 23:25 solver study complete (results/RES-G/solvers/{rows.jsonl,SUMMARY.md,summary.json,DONE.json}); NOTES §3.
- 23:30 Component G tuning (results/RES-G/g/tuning.json; first pass log results/RES-G/logs/g_tune_pass1.log);
  RES-G-G manifest registered (actor RES-G). Two aborted attempts (learner bugs: empty-state serialisation; method
  name `route` colliding with the evalx routing extension) — moved to results/RES-G/g/aborted_attempt_{1,2}/,
  deviations recorded in REGISTRY.jsonl, code fixed + tests (35 pass).

- 00:10 RES-G-G complete (80/80 DONE, 0 failed), remetric, analysis results/RES-G/g/; NOTES §5-6; KB lines.
- tests: tests/test_components.py 35 passed; tests/test_observatory.py 15 passed (after the EB7 remetric).

## Running
(none — no background process of RES-G is alive)

## Next (for a successor)
- sealed-seed runs of RES-G-EB7 / RES-G-G (needs CLR_SEALED_DIR from the coordinator; new manifest version)
- protected-residual fix: advance the checkpoint only at clean checks (NOTES §6.2); re-gating certificates (Q-RESG-1)
- vectorised superaccumulator for the bitwise tier at large d (Q-RESG-3)
