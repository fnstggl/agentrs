# R2-CAUSAL progress (session 2)

Reviewer: R2-CAUSAL (lens: mechanism discovery, change detection, causal identification vs association, reuse, planning).
CPU: 50 (taskset -c 50, 1 thread); moved to CPU 49 by the coordinator at ~22:35 UTC (queue2 now uses -c 49). Targets: X2 LACE, then X3 VFML. All checks run SEQUENTIALLY through
`checks/R2-CAUSAL_queue.sh` / `checks/R2-CAUSAL_queue2.sh` (log: `checks/R2-CAUSAL_queue.log`).

## Done
- Read preamble, README, RECOVERY, STATUS, SCHEMA, DIRECTIVE Part 5 §5.5, §5.6, §10, §11, §15, §16, §22, §25, R2 BRIEF.
- Read X2 PROPOSAL + proto (world, lace, lace_fork, lace_promote, exp_a, exp_b); X3 PROPOSAL + proto (mechworld,
  fml, run_main, baselines, check_T4, run_stress); results/worlds/REPORT.md; worlds.py API; lit/C §2.2, §2.3, §2.8.
- Skeletons: R2-CAUSAL_on_X2.md, R2-CAUSAL_on_X3.md.
- Check scripts written: X2_recurring, X2_structure_limits, X2_confound, X2_change_detection, X2_order;
  X3_planning (per seed), X3_confounder, X3_change_detection.

- DONE checks: X2_recurring, X2_structure_limits, X2_confound (results written into R2-CAUSAL_on_X2.md §3.1/3.4/3.5).
- Drafted: X2 §1, §2, §4, §5, §6; X3 §1, §2, §5, §6; R2-CAUSAL_KB_ENTRIES.md (partial).

- DONE: X2_change_detection, X2_order (X2 review complete), X3_confounder, X3_change_detection (X3 §3.2, §3.3 filled).
- X3_planning:0 first attempt aborted (too slow for 15 CPU-min; window10 dropped, 10 fresh tasks) -> rerun queued.

- Seed-0 planning: reproduction of X3's 6 checkpoint-100 tasks is EXACT (window30 returns = X3's FML returns).
- NOTE: from ~22:07 UTC another reviewer's process (R2-GEN_on_H2_decomp.py) runs pinned on CPU 50 (not mine; not
  touched); my wall-clock times roughly double. CPU-min per check unaffected.

- DONE: X3_planning:0 (exact reproduction; online_start 0.927; stale 0.257), X3_planning_online:0 (0.851, no
  window and no boundary). X3 review §0, §1, §2, §3.1–3.3, §4–§6 filled. KB entries C-1..8, Q-1..4, D-1..3 written.

- DONE: X3_planning:1:8 (seed-1 library retrained, reproduces X3's 27 versions and planning returns exactly),
  X3_library_audit (seed-0 '18 of 18' = one wrong merge + one duplicate; 17/18 recovered).
- Both reviews complete (STATUS: complete); KB entries C-R2CAUSAL-1..9, Q-R2CAUSAL-1..4, D-R2CAUSAL-1..4.

## Running
- nothing.

## Not done / limitations
- X3 planning ablation: 2 of 3 seeds (seed 2 not run; budget). X2 checks: 3 seeds each.
- The X2 hidden-common-cause case is argued mathematically (§3.7), not run; the empirical counterpart is X3 §3.2.
- All results are single-reviewer [EMP-ours] and need an independent rerun.
