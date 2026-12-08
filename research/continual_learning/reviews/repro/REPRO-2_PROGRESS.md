# REPRO-2 progress (session 2)

Lane: CPUs 100-101 (coordinator change 21:43 UTC; was 101-103), <= 2 concurrent processes, 1 thread each.
Items: (5) X2 LACE toy, (6) X3 VFML recurrence/novel objective, (7) factored causal worlds + WM vs MF + OA,
(8) best neural baselines. Code + raw outputs: reviews/repro/code/REPRO-2/. Job runner: code/REPRO-2/queue/run_queue.sh
(resumable; *.done / *.log next to each job file).

## Done
- 21:36 read preamble, README, DIRECTIVE Part 5 (§5.6, §33), RECOVERY, STATUS, SCHEMA, PROTOCOL; read X2/X3 proposals,
  worlds REPORT + run_worlds.py/analyze.py, baselines REPORT + run_sanity.py.
- 21:40-21:43 X2 builder-code reruns (exp_a lace A seeds 0-2, A2 seeds 0-2, fresh A seeds 3-7, fresh A2 3-4) done;
  X3 run_main seeds 0,1 (FML, MLP+replay) done. Lane change: killed my in-flight jobs (X3 s2, s3, X2 a2 s5,
  check_exact), re-queued under taskset -c 100-101.
- written: x2/indep_lace.py (independent LACE + world), x3/x3_posthoc.py (id-window audit + independent planner),
  x3/x3_truth_audit.py.

- 21:49 phase 1 done: X3 seeds 0-4 (FML, MLP+replay; libraries saved), X2 check_exact seeds 0-4, X2 NN s0/s3.
  Bitwise identity with builder JSON confirmed for X2 A/A2 seeds 0-2 + NN s0 and X3 FML/MLP/oracle/random/FQI s0-2.
- 21:49 phase-2 supervised/control jobs failed at import (wrong src path in run_worlds_r2.py) -> fixed; they are
  re-queued (not in .done).
- X3 truth audit: truth= argument has no effect on learning (bitwise identical stats/events, 30 segments).

- 22:05-22:12 X2 independent LACE (k3 s0-4, k2, corr, order-4) done -> REPRO-2_X2_LACE.md written (item 5 DONE).
- item 8 builder reruns cls (7 learners) and comp (8 learners) seeds 0-2: bitwise identical R and held-out scores.
- item 7: mechlib growth s0-2 identical rows (r=0.998 / 0.562 reproduced); control C1 s0 raw returns identical;
  indep_factored s0-4 done; mechlib_ablation failed (purity call) -> fixed, re-queued.
- 22:13 restructure.sh: remaining jobs (phase 3 rest + phase 4 + extra) split over two P=1 runners (jobs_restA/B).

- 22:13-22:50 remaining jobs (X3 posthoc s0-4 + sliding variant, routing ablation, independent impls, comp_nodesc,
  fresh seeds, control C1 s3 / C2 codes & no-codes) done; rebalanced twice (restructure2/3.sh). 0 unrecovered
  failures (20 rc!=0 lines are the import/purity failures that were fixed and rerun).
- 22:50 all four reports, INDEX and KB entries written.

## Running
- nothing (no REPRO-2 process alive).

## Status: COMPLETE (session 2). Not done: TML/JointRidge/ForgetRidge/stress reruns for X3, X2 lace_p/Exp B/C,
  worlds T1000/ident/revision/stage-9/100-task control, non-top baselines.
