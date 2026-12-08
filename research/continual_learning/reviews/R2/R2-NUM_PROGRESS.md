# R2-NUM progress (session 2)

Reviewer R2-NUM (lens: numerical exactness, sufficient statistics, solvers, floating point). CPU 48 (changed from 45 by
coordinator; no check ran on 45), 1 thread, one process at a time.
Write scope: reviews/R2/R2-NUM_* and reviews/R2/checks/R2-NUM_*.

STATE: DONE (both reviews complete).

## Done
- R2-NUM_on_X1.md (complete) — checks: R2-NUM_on_X1_theorem_scope, _float_order, _lazy_prune_admit, _solver
  (solver stopped by me after 6 of 9 rows to respect the CPU budget; t = 200 not run)
- R2-NUM_on_H1.md (complete; reviewed the FINAL H1 version) — checks: R2-NUM_on_H1_routing_flip, _solvers,
  _compressed_state
- R2-NUM_KB_ENTRIES.md: C-R2NUM-1..15, Q-R2NUM-1..4, D-R2NUM-1..3
- CPU used: X1 ≈ 3.4 CPU-min + 6.5 (solver), H1 < 1 CPU-min; every check pinned to one CPU, 1 thread

## Not done
- thread-count determinism of H1 T7 / RET-G (would need > 1 BLAS thread; cited RET-G instead)
- X1 solver check at t = 200 (stopped); H1 compressed-state construction at D = 160 (naive SVD basis failed; noted)
