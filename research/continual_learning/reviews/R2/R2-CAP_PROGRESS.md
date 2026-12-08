# R2-CAP progress (Round 2, session 2; lens: capacity, persistent memory, active compute, storage walls)

CPU 49 from ~21:45 UTC (coordinator lane change; was 46; CPU 49 shared with R2-PROT), 1 thread, one process at a time. Write scope: reviews/R2/R2-CAP_*, reviews/R2/checks/R2-CAP_*.

| step | state |
|---|---|
| read preamble, README, DIRECTIVE Part 5 §5/§10/§11/§19/§20, RECOVERY, STATUS, SCHEMA, BRIEF | done 21:35 |
| skeletons R2-CAP_on_X2.md, R2-CAP_on_H1.md | done |
| X2: read PROPOSAL, claims, proto, results | done |
| X2 checks | running: growth_vs_experience (re-pinned to 49 by coordinator); planned: hashmap_budget, ledger_promotion_scaling, fork_growth, candidate_scaling, equal_budget_baselines |
| H1: wait for proposals/H1/FINAL | pending |
| H1 checks | pending |
| KB entries | pending |

## Findings so far (X2)
- growth_vs_experience (done, .out/.json): X2 world saturates at 4,984 cells (149,520 counts) after ~3k samples; card-10
  schema saturates at 17.1 M counts (> raw ledger until ~8,100 tasks); continuous R=3 schema: 667 M counts at n=300k
  (69x raw ledger, still growing, slope 0.28); entity-id schema: never saturates, slope ~0.8, 20-65x raw ledger.
- hashmap_budget (done): at 40,960 numbers and 10k facts hashmem 0.476 vs dict 1.000, bottom-m (order-invariant,
  mergeable) 1.000, 1-label-per-slot table 0.900; hashmem dominated at every load 2.5k-80k; 0.16-0.18 bits/number.
- ledger_promotion_scaling T=1000 (done): lace_p total persistent = 2.37x lace4 at 1000 tasks (crossover 381 tasks);
  backfill reads 703.5 M; sleep CPU 21.4 s vs fast path 4.1 s; extrapolated 10k tasks: 70 G reads, ~2,600 s sleep CPU.
  T=3000 running.
- ledger_promotion_scaling T=3000 (done): total/lace4 6.78; reads 6.31 G; sleep CPU 357 s vs fast path 13.7 s (26x),
  superquadratic growth (exp ~2.5); held-out stays 1.000, no spurious promotions (supports X2 correctness).
- candidate_scaling (done): counts ~V^4.1, prototype update/query CPU ~V^4.5-4.9; V=41: 35 M counts, 3.7 s/query after
  update; projection V=100: 1.31e9 counts (10.5 GB int64), 1.65e7 increments/sample.
- fork_growth stationary/recurring/fresh T=1000 (running, background).
- H1 check scripts written (not yet run): protect_capacity, hashmap_equal_bytes, wta_balance, dual_growth,
  knn_generalization. Next: equal_budget_baselines (X2), then H1 runs once X2 checks finish.
- fork_growth T=1000 (done): stationary contexts [1,2,1,1,1,1] (1 spurious, supports X2); recurring (99 A/B
  alternations) [3,2,1,...] stable, final acc 1.000 (supports X2); fresh (99 never-recurring regimes) contexts stop at
  7 per affected output by task 100, final current-regime acc on affected outputs 0.437 (unaffected 1.000) ->
  suspected plasticity loss; follow-up script R2-CAP_on_X2_fork_fresh_eval.py (fork vs decay, seeds 1,2) to run after
  the queue.
- queue (R2-CAP_run_queue.sh, started 22:03): fork_order -> equal_budget -> H1 protect -> hashmap -> wta -> dual -> knn.
- H1 FINAL exists (21:49); reviewing the FINAL PROPOSAL.md.
- 22:15 X2: fork_order (counterexample 3/3 seeds), equal_budget (supports X2) done; review sections 1-7 drafted, KB
  entries in R2-CAP_KB_ENTRIES.md. Waiting only for fork_fresh_eval (queue2).
- H1: protect_capacity done (unprotected old facts e 0.70 after 2e5 new; task-level protection -> 100% rejection from
  task 5). hashmap_equal_bytes running; then wta_balance, dual_growth, knn_generalization (queue1), label_capacity
  (queue2). H1 review sections 1, 2 (partly), 4, 5, 6 drafted.
- 22:35 H1: all six checks done (protect, hashmap, wta_balance, dual_growth, knn_generalization, label_capacity);
  R2-CAP_on_H1.md complete (verdict, O1-O7, checks table, decisive experiment, adoption, 17 questions, KB entries).
- X2: waiting for fork_fresh_eval (fork s1 at regime 50: contexts [7,4,..], affected acc 0.59; then decay s1, fork s2)
  to close O5 / Q8 / Q11. Everything else in R2-CAP_on_X2.md complete. KB entries in R2-CAP_KB_ENTRIES.md (C-R2CAP-1..13,
  Q-R2CAP-1..4, D-R2CAP-1..3).
- 22:45 DONE. All X2 and H1 checks finished (queue logs R2-CAP_run_queue{,2}.log); both reviews complete; KB entries
  C-R2CAP-1..13, Q-R2CAP-1..4, D-R2CAP-1..3 in R2-CAP_KB_ENTRIES.md. No files written outside reviews/R2/R2-CAP_* and
  reviews/R2/checks/R2-CAP_* (PYTHONDONTWRITEBYTECODE=1; no __pycache__ in proposal dirs).
