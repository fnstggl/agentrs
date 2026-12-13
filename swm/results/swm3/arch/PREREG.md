# swm3/arch: pre-registration of the one confirmation (written 2026-12-13, before the confirmation runs)

**Task and schedule.** `blind_spectrum_monitoring`, schedule `default` (the frozen 90-scan corpus, 3 stages), permutation
`run_index` 3 (scans shuffled within each stage; the task has no run-index argument, so the launcher sets the index
on the runner's own permute path: `ARCH_RUN_INDEX=3`, `experiments/swm3/clb/run_clb.py`. A first launch with a
`--task.run-index` argument was rejected by the CLI before any model call). Nothing was tuned on this
corpus or this order: development used three generated worlds with their own channel grids and seeds
(`experiments/swm3/arch/setup_dev.sh`; 36 scans each). What I had seen of the default corpus before writing this: the
task README (which describes the benchmark's grid), the per-scan reward curves and final reports of the earlier Haiku
run and the reward curve of the CL-Bench agent's `deepseek-flash` runs in the canonical order (stores 0.369, plain
0.220). Chosen because the fast loop showed its most reliable effect here (+0.064 mean reward over the current system
on the dev worlds, higher in 3 of 3 worlds, per-instance s.e. 0.008; on the database dev set the best change, executor
reasoning, gave +0.070 with s.e. 0.036, higher in 3 of 6 repetitions).

**Arms, one run each, started together.** Executor and learner `deepseek-flash` (`ds-flash`), executor thinking off,
learner thinking on, `max_tokens` 8000, `code_skills=off`, a learner session every 2 scans (`block=2`) in both arms.
**pre** = the system as it was (`arch=""`, the code path of CL-Bench round 6). **new** = `arch=evidence,standing,budget`:
system-kept statistics per recurring thing (`observe`), the learner's standing result that the executor starts from,
and room for the reasoning learner (16000-token replies, one retry after an empty reply). No other difference; the
surprise trigger, open questions, support counts and the reviewed final result are NOT in the confirmed arm.

**Read-outs.** Mean reward per arm, per stage (scans 1-30, 31-60, 61-90) and in blocks of ten; new - pre paired by
scan with its standard error; learner sessions, sessions that wrote nothing, cost per scan (executor and learner
apart); plain `deepseek-flash` (0.220, canonical order, the CL-Bench agent's run) for scale. A plain-Opus number for
this task is reported if one exists in `results/swm3/clb/RESULTS.md` of the CL-Bench track when the runs finish;
none exists now.

**Rules fixed now.** "Improved" needs new - pre >= +0.05 in mean reward (the CL-Bench track's threshold for this task)
AND new's last stage not below its first stage. A difference below 0.05 in either direction is "not distinguishable".
One run per arm: run-to-run variation is not measured here (on the dev worlds the spread across worlds was 0.07-0.08).
A run that dies on a provider error is restarted once from the beginning; a run that reaches its spend cap ($0.55 pre,
$1.05 new) is reported as the prefix it completed, paired with the same prefix of the other arm.
