# CL-Bench `database_exploration`, schedule `default`: results (2026-12-12, one run per arm)

Pre-registration: `PREREG.md` (commit 2a0e27100). Per-arm summaries: `m1_*/summary.json`
(`python experiments/swm3/clb/report.py results/swm3/clb/m1_*`). Reward = 1 - queries/15 if the answer is right,
else 0; 40 instances, a schema migration after instance 20.

| | arm | mean reward | 1-20 | 21-40 | first third (1-13) | last third (28-40) | correct | queries / question | cost / instance | cost |
|---|---|---|---|---|---|---|---|---|---|---|
| A | Haiku 5.5 + SWM stores, stateful | **0.597** | 0.783 | 0.410 | 0.759 | 0.415 | 27/40 | 2.1 | $0.0055 (executor $0.0025 + learner $0.0030) | $0.221 |
| B | same system, runner's baseline pass | 0.265 | 0.440 | 0.090 | 0.467 | 0.138 | 16/40 | 5.2 | $0.0031 | $0.125 |
| B' | plain Haiku 5.5, sequential (control) | 0.320 | 0.447 | 0.193 | 0.462 | 0.297 | 18/40 | 5.1 | $0.0031 | $0.123 |
| C | plain Opus 5.5, sequential | 0.555 | 0.657 | 0.453 | 0.733 | 0.549 | 31/40 | 4.7 | $0.0778 | $3.111 |

Gain A - B (the benchmark's metric) +0.332; A - B' +0.277 (paired s.e. 0.075): +0.337 in stage 1, +0.217 in stage 2.
A - C +0.042 (paired s.e. 0.069): +0.127 in stage 1, -0.043 in stage 2.

Reward by blocks of five instances:

| instances | 1-5 | 6-10 | 11-15 | 16-20 | 21-25 | 26-30 | 31-35 | 36-40 |
|---|---|---|---|---|---|---|---|---|
| A | 0.52 | 0.91 | 0.80 | 0.91 | 0.37 | 0.37 | 0.36 | 0.53 |
| B' | 0.33 | 0.44 | 0.57 | 0.44 | 0.00 | 0.32 | 0.16 | 0.29 |
| C | 0.73 | 0.73 | 0.60 | 0.56 | 0.28 | 0.57 | 0.41 | 0.55 |
| B | 0.27 | 0.53 | 0.56 | 0.40 | 0.00 | 0.00 | 0.00 | 0.36 |

A per instance: 0 0 .87 .80 .93 .93 .87 .87 .93 .93 .87 .93 .93 .87 .40 .93 .93 .93 .93 .80 | .93 0 0 0 .93 0 .93 .93 0 0 0
.93 .87 0 0 0 .93 .80 .93 0.

## Reading, by the rules fixed in advance
1. Learns as it goes: **partly**. Condition 1 holds (A - B' = +0.28 >= 0.10). Condition 2 does not: A's last third
   is below its first third (0.759 -> 0.415, -0.34) and B' fell less (-0.17). Inside stage 1 the curve is what
   learning looks like: two wrong answers with 7 and 2 queries, then 0.87-0.93 (one or two queries, right) for 17
   of the next 18. The migration halves the reward and stage 2 does not recover (0.37, 0.37, 0.36, 0.53): 9 of 20
   right, and 7 of the 11 wrong answers were given after one or two queries, from memory that was no longer true
   or with a definition the feedback had not yet resolved.
2. Haiku + SWM vs plain Opus: **approaches** (within 0.10; +0.04, not distinguishable), at 1/14 of the cost per
   instance ($0.0055 vs $0.078). Opus is right more often (31 vs 27) and holds up better after the migration
   (0.45 vs 0.41); Haiku + SWM wins by needing 2.1 queries instead of 4.7.
3. Skills doing work: **not shown.** 14 templates were saved (13 by instance 16, when that store reached its budget; one more at 35); by
   the machine test, 0 template applications in 38 instances that had templates. The executor named a skill in
   its `uses` field in 4 instances. The learner saved whole queries, mostly without placeholders, not pieces.

## Stores
Growth (entries at the start of an instance; map / knowledge / templates, memory tokens): t=2 11/2/0, 945;
t=5 11/6/4, 1980; t=10 11/11/10, 3259; t=20 11/15/14, 3996; t=21 11/15/14, 4090; t=30 12/15/14, 4265;
t=40 12/15/14, 4325 (per instance: `growth` in `m1_swm/summary.json`).
Reuse counted from the actions: a map entity was named in 39 of 39 instances that started with a memory (12
distinct entities); `uses` cited map entries 71 times, knowledge entries 28 times, skills 4 times.
At the end: 12 map entries (one per table: all fields with types, keys, row counts, units; the renamed attribute
table and its legacy copy of the migrated database were added at t=24-33), 15 knowledge entries (group layout,
price units of the cents/dollars twin fields, timestamp encodings, and ten question-specific "answered X, correct
Y, untested: ..." notes), 14 templates. Budgets: map 1392/3000, knowledge 1395/1500, templates 1413/1500 tokens.
The knowledge store was above 1400 of its 1500 tokens from the session after instance 9 on: at least 24 writes
were refused for size in the sessions after instances 22-39 (the log keeps six refusals per session), and the
session after instance 34 ran out of turns. Full content: `stores` in
`m1_swm/clbench/database_exploration/traces/m1_swm/artifacts/run_0000/artifacts.json`.

## Deviations and caveats
- The first launch of A/B ended at baseline instance 4 on an API 500 and the first launch of B' on a safeguard
  refusal (`reasoning_extraction`, a false positive) before its first instance finished. Both were re-run from the
  start after adding retries for such errors to the adapter (commit c35e9f584; no prompt or logic change). The
  aborted runs are kept (`m1_swm_aborted_api500`, `m1_plain_haiku_aborted_refusal`); the three baseline rewards
  seen in the first were 0, 0, 0. C ran once, with the code of the pre-registration commit.
- B is not a clean stateless number in stage 2: the runner's baseline worker serves instances 21-40 from the
  original database (checked: same file size as `products.db`, no notice in the prompt) and grades them against
  post-migration answers. B' is the control for that.
- One run, canonical order; the schedule's own protocol is 5 permuted runs. Standard errors above are paired
  per-instance and ignore run-to-run variation of the models (in development the same 10 questions gave stateful
  0.71, 0.53, 0.81).
- Development used the stage-1 database (10 hold-out questions), so prompt wording was tuned on that database's
  traps; nothing was tuned on the migration.
- Not run: the repo's `icl` reference (optional), any ablation of the three stores, other tasks.

## Cost
Anthropic $4.12 of the $15.00 cap: development $0.53 (Haiku $0.21, Opus 3-instance estimate $0.32), A+B $0.36
(including $0.01 of the aborted launch), B' $0.12, C $3.11. DeepSeek $0.02 (one aborted development run before the
design change). All in the track ledger under run ids `p3x_clb_*`.

# Round 2 (2026-12-12): fixed stores, one run (A2) on permutation 1 of the default schedule

Pre-registration: the "Round 2" paragraph of `PREREG.md`. A2 = Haiku 5.5 + SWM stores after the three fixes, stateful
pass only, `run_index` 1 (questions shuffled within each stage; migration still after instance 20). A, B', C are the
round-1 runs in the canonical order, not re-run; stage means cover the same questions, pairing is by question id.

| | mean reward | stage 1 | stage 2 | first third | last third | correct | queries / question | cost / instance |
|---|---|---|---|---|---|---|---|---|
| A2: Haiku + SWM, round 2 | **0.713** | 0.710 | **0.717** | 0.600 | 0.841 | 32/40 | 1.7 | $0.0046 (executor $0.0023 + learner $0.0023) |
| A: Haiku + SWM, round 1 | 0.597 | 0.783 | 0.410 | 0.759 | 0.415 | 27/40 | 2.1 | $0.0055 |
| B': plain Haiku | 0.320 | 0.447 | 0.193 | | | 18/40 | 5.1 | $0.0031 |
| C: plain Opus | 0.555 | 0.657 | 0.453 | | | 31/40 | 4.7 | $0.0778 |

Paired by question: A2 - A +0.117 (s.e. 0.078) overall, +0.307 (s.e. 0.118) in stage 2; A2 - B' +0.393 (0.068);
A2 - C +0.158 (0.046), stage 2 +0.263 (0.061).

A2 per instance (its own order): .67 .80 .93 .93 0 .93 0 .93 .80 .87 0 0 .93 .87 .87 .93 .93 .93 .93 .93 | .73 0 .80 0 0
.93 .93 .93 .93 .87 0 .87 .93 .93 .93 .87 .87 .93 .93 .93. Blocks of five: 0.67 0.71 0.53 0.93 | 0.31 0.92 0.73 0.91
(round-1 A: 0.52 0.91 0.80 0.91 | 0.37 0.37 0.36 0.53).

## Reading
- Stage 2: 0.717 against 0.410, above the 0.10 threshold (wrong answers after the migration: 4, were 11; 3 of the 4
  are questions round 1 also got wrong). After the notice the first request spent 4 queries re-inspecting, of the
  next four only 1 was right, and from the sixth on 14 of 15 were right with one or two queries. This time the
  last third is above the first (0.60 -> 0.84).
- Overall: 0.713 against 0.597, +0.117 with a standard error of 0.078: above the threshold, within two standard
  errors. Stage 1 is not better (0.71 vs 0.78; 4 wrong instead of 2).
- Against plain Opus: +0.16 overall at about 1/17 of the cost per instance.
- Skills: **still not doing work, and the reason is visible.** 32 requests had positive feedback; mining admitted 7
  pieces (each found in 2 or 3 of them, 10-16 tokens). They are query scaffolding (a grouping clause, a percentage
  expression, a null filter), not join paths or conversions. Applications by the machine test: 1, in 1 of 38
  instances that had pieces (that instance: 1 query; the 37 others: mean 1.6 queries -- nothing can be read from
  n = 1). The executor cited a piece 3 times. The verified queries of different requests share almost no text:
  each question joins and filters differently, and the conversions that matter were stated as knowledge entries,
  which were cited 60 times. On this task reusable knowledge is facts about the schema, not reusable actions.

## What the fixes did, from the logs
- Durable knowledge vs notes: 49 knowledge writes and 35 notes; knowledge ended at 1490 of 1500 tokens with 18
  entries; no write was refused and no store overflowed, so the compaction session never ran in A2 (it is covered
  by a unit test only). Round 1 had at least 24 refused writes.
- Change handling: the notice at instance 21 was detected from the request text; 11 map entries and 4 pieces were
  marked stale; the executor re-inspected on its own (the enforced re-inspection never had to fire); the learner
  rewrote 18 map entries over stage 2. At the end 6 map entries were still marked stale (never shown again by a
  later request) and 4 pre-migration pieces likewise.
- A flaw: "an action naming mapped entities failed" also fired on query time-outs and one disallowed statement
  (5 times, instances 7, 32, 36), which marked 1-2 entries stale each without any change of the environment. An
  error that says nothing about structure should not count as evidence.
- Store sizes per instance (entries map / knowledge / notes / pieces, memory tokens): t=2 10/2/0/0, 913; t=10
  11/11/7/2, 2899; t=20 11/14/8/4, 3496; t=21 (11 + 4 stale) 3800; t=30 12/18/8/5, 3915; t=40 12/18/8/7, 3982
  (`growth` in `a2_swm/summary.json`).

## Not verified
- One run each, in different orders: the fixes are confounded with the order and with run-to-run variation (the
  same 10 development questions gave 0.53-0.81 across four runs). Which of the three fixes carries the stage-2 gain
  is not separated.
- The default questions were run in round 1 and their traces read for the diagnosis; the fixes are generic and the
  prompts name nothing of the task, but this is no longer an unseen test.
- Compaction, the enforced re-inspection and "a verified piece now errors" did not occur in A2; unit tests only.

## Cost, round 2
Anthropic $0.22 of the $3.00 round cap (development $0.03, A2 $0.18); whole task $4.34. No DeepSeek.
