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

# Round 2 (written 2026-12-13, before the round-2 confirmation runs)

Model for the whole round: `claude-haiku-5-5`, executor and learner (`max_tokens` 4096, the learner's reply room 16000
with one retry after an empty reply -- on for every arm since this round, it is a bug fix). A run that dies on a
provider error or on a refusal that persists through the adapter's three in-run retries is started again from the
beginning (at most 3 attempts; no rewording, no fallback model). Two runs per arm, all started together; pairing is by
permutation index. "pre" is the current system (`arch=""`).

**Spectrum.** `blind_spectrum_monitoring`, schedule `default`, 90 scans, permutation indices 5 and 6 (not used so
far: 0 = canonical order, 3 = round 1), `block=2` in both arms. **new** = `arch=evidence,assemble`: system-kept
statistics per recurring thing, and the learner's ASSEMBLER program (run in the sandbox before every request; versions
activated only if they run, are deterministic and fit the reply schema on the recent requests; the executor submits
its output unless it states a reason to deviate). Dev (3 generated worlds x 36 scans, Haiku): current 0.486; new 0.543
in the first run of the arm (the assembler was installed in only 1 of 3 worlds) and 0.510 after a nudge that makes
the learner install one (installed in 3 of 3, accepted in 15-22 of 36 scans); higher than current in 3 of 3 worlds
both times. Read-outs: mean reward per arm and run, stages, blocks of ten, new - pre per pair and pooled with a
paired standard error, how often an assembler was active / accepted / deviated from, versions installed and rejected,
cost per scan. Rule: "improved" needs the pooled new - pre >= +0.05 AND both pairs positive; a pooled difference
within +-0.05 is "not distinguishable"; anything else is reported as it falls.
What in this arm was informed by having read the task README: the idea of keeping per-thing running statistics and
promoting what recurs (the README sketches such a learner), and my round-1 after-the-fact calculation used the
README's channel grid. The prompts and the code name no spectrum concept, no grid, no width and no threshold; the
recurrence threshold and every other constant are chosen by the learner inside its program from the evidence.

**Database (appended before the database confirmation runs; the spectrum runs were in progress, none read).**
`database_exploration`, schedule `default`, 40 instances, permutation indices 6 and 7 (not used so far by this track
or, as far as its RESULTS show, by the CL-Bench track: 0 and 1). **new** = `arch=checks`: the learner writes CHECKS
keyed to MAP entities (a property every action on them must respect); a check is shown to the executor together with
the result of the first action of a request that touches its entities. No extra model call and no forced action.
The first-use profile gate (`profile`) is NOT in the arm: with it the dev arms lost reward on the migration fixture
(-0.108 field-level, -0.082 entity-level; it fired in about half of the requests). Dev for the arm as confirmed
(Haiku): hold-out questions 0.709 vs 0.642 (+0.067, 2 of 3 repetitions higher, s.e. 0.066), migration fixture 0.675 vs
0.743 (-0.068, 1 of 4 higher, s.e. 0.057): no distinguishable effect, opposite signs. It is confirmed anyway because
the round's brief asks for one database confirmation of the entity-keyed check; I expect "not distinguishable".
Read-outs: mean reward per arm and run, stage 1 (1-20) and stage 2 (21-40), blocks of five, correct answers, queries
per question, checks written / shown, new - pre per pair and pooled with paired s.e. (by stream position), cost per
instance; distance of each arm to plain Opus 0.555 and to the best earlier Haiku run 0.713 (both in other orders).
Rule: "improved" needs pooled new - pre >= +0.10 (the CL-Bench track's threshold for this task) AND both pairs
positive; within +-0.10 is "not distinguishable".
