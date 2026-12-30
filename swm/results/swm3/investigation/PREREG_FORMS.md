# Preregistration: does a learner that makes its own operations become a better learner by building on them, day after day?

Draft of 2026-12-27 13:50 UTC, rewritten 16:40 UTC after an independent reading (`VERIFICATION.md`, V4) and again 20:06 UTC after an architecture challenge (V7). Known: development worlds 0, 1, 2 and 900. Confirmatory: worlds 1001 to 1006 with hidden functions, tasks and exam problems of their own; none has been generated. **Freeze: see the last section.**

**Why.** Every earlier inventor in this project recombined eight operations given by a person (ledger V19). Here the hidden functions are random smooth functions of two quantities that are *outside* that language: single quantities explain at most half of them, the best computation of two given operations at most 60%. A learner can only have them by making them from data.

**Problem (`forming.pool`).** 140 tasks of 128 labelled rows and six inputs in random order: 36 of each of three levels, 8 whose function never comes back, 8 without any function, 16 with exchanged answers. Level 1: one of four hidden functions of two inputs. Level 2: one of four *new* functions of a level 1 value and another input. Level 3 likewise on level 2. Every hidden function has a shift and a scale of its own, so a whole computation is **one fixed function of its inputs in every task**. Every task has a linear part and noise of its own; which inputs go where, sign and size differ. Nobody tells the learner the level of a task, the number of functions, or what can be solved when.

**Learner (`forms.live`).** Each day, at most six, it goes through all tasks it cannot explain well yet: tries its operations at all places; if none does it, fits a free surface over every pair of quantities (inputs, and stored computations; at most one of the two is a stored computation) (all pairs with one strength, the best 32 with three) and keeps the best as a new operation. It pools the rows of all tasks that seem to use the same operation, merges doubles, and keeps an operation only if it explains at least two tasks, and at least half of those that use it, clearly (drop of the leave-one-out error of 1.0 log units) **when it is shaped without them** (`forms.tested`), revises all own operations together through the whole computations, and uses what it has as quantities on the next day. It stops when a day brings nothing new. Decisions use the exact leave-one-out error of the 128 rows; no test rows, no truth.

**Knowledge given by a person (Claude):** the way of finding, pooling, merging, composing and revising; that functions take two quantities of which one is an input (this is how the worlds are built); the size of the noise assumed for a known function (close to the true one); the thresholds.

**Arms on the same tasks.** `build`; `keep` (finds and keeps operations, never builds on them: the frozen first improver); `foreign` (as `keep`, but has four true two-input computations of another world from the start and in the exam); `fresh` (every new operation is revised on its own day, never again by later evidence); `parts` (the stored computations of `build` as quantities, with a free surface on top instead of its own operations); `flat` (pooled operations of two, three or four inputs learned whole, over up to three days, doubles merged, six widths chosen again from the pooled tasks, the same proof for a new operation); `network` (a transformer that reads the rows of a task); per task without memory: `surface` (best free surface), `conventional` (ridge, kernels, Gaussian process, neighbours, forest, boosting, chosen by 5-fold error). `true`: ceiling with the hidden functions.

**The network rival is weak.** In development it learned nothing (about -0.03) from the pool; it now gets 4000 steps instead of 1500. It stays in as reported; no claim rests on having beaten it. The strong rivals are `flat`, `keep` and `conventional`.

**Exam.** 24 fresh tasks per cell, 48 (and 24) labelled rows; loss on independent rows relative to the linear start, in log units. Cells: levels 1 to 3; `new 2`, `new 3`: hidden functions of the last step on another inner computation than in any task of the experience. One answering procedure for all arms with own operations: any of them on any two quantities, stored computations with either sign. Whatever is found must beat the best of 19 searches on scrambled answers by 0.05 (the rule of `doubt.py`), also for `surface`, `parts` and `flat`; otherwise the task is left alone.

**Frozen learners.** The memory is frozen every evening; a life that ends earlier leaves its last learner for the evenings that do not come. Each evening's learner takes the same exam, and learns *new* hidden functions of inputs, of level 1 values and of level 2 values (correlation below 0.7 with every function of the pool) from 8 or 16 fresh tasks: one stage of learning (`forms.learn`, the same proof for new operations, no revision), then 24 fresh tasks with 48 rows. `last` is the learner of the last evening; `foreign` holds eight true computations of two levels of another world (level 3 only); `again` lives through the whole pool anew with 16 tasks of new functions in it.

| Claim | Comparison per world, 48 rows | Decision | Expectation |
|---|---|---|---|
| later levels need them | best of keep, foreign, surface, conventional, network, flat minus `build`; the worse of levels 2 and 3 | mean at least 0.3, 95% interval above 0 | SUPPORTED |
| serve combinations never practised | same on `new 2`, `new 3` | same | SUPPORTED |
| solves more every day | the evening learner against the better of the one before it (first: `surface`) and doing nothing, each on the level that day opens; the **smallest** of three steps | same | SUPPORTED |
| each day opens functions the learner of the day before cannot learn | mean of 8 and 16 tasks: nothing minus day 0 on functions of level 1 values; day 0 minus day 1 on functions of level 2 values; the **smaller** step | same | SUPPORTED; close to certain by construction once the inner computations are found |
| later experience still improves how new functions are learned | new functions of level 2 values: day 1 minus `last` | mean at least 0.1, interval above 0 | uncertain (0.21 in development) |
| learns on as well as by living through everything again, five times cheaper | new functions of level 2 values, 16 tasks: `last` minus `again`; CPU seconds | upper end below 0.3, `again` itself gains at least 0.3 over nothing, and the ratio of CPU seconds above 5 with its whole interval | SUPPORTED |
| the operations matter, not only the stored quantities | `parts` minus `build`, mean of levels 2, 3, new 2, new 3 | mean at least 0.3, interval above 0 | SUPPORTED |
| leaves tasks alone that it cannot solve | worlds without reuse: `build` on levels 2 and 3 against doing nothing (0) | equivalence: upper end below 0.1 | SUPPORTED |
| no harm where nothing earlier helps | new functions of plain inputs: `last` minus nothing | equivalence: upper end below 0.3 | SUPPORTED |
| nothing to gain without reusable functions | worlds in which the inner functions occur nowhere else (`forming.poolflat`, same procedure): `keep` minus `build`, levels 2 and 3 | equivalence: upper end below 0.3 | SUPPORTED |
| revising old operations by later evidence helps | `fresh` minus `build`, mean of all five cells | mean at least 0.1, interval above 0 | uncertain |
| nothing is made of nothing | tasks explained at the end of `build` among the 48 without a function, the 96 with exchanged answers and the 48 whose function never comes back: three rates | one-sided 95% bounds below 15%, 8% and 15% | SUPPORTED |

The two equalities need a yardstick that can differ (ledger V21): "no harm" also requires that learning without experience gains at least 0.3 on these functions; "nothing to gain" also requires that the same difference is at least 0.3 in the worlds with reuse. Otherwise they are INCONCLUSIVE.

Unit: world (6). Code: `evidence.claim_forms`, `claim_silence`. UNSUPPORTED if the upper end is below the margin (superiority) or the lower end above it (equivalence); else INCONCLUSIVE. Refused: other settings than stated, results or memories of one learner under two names, missing evenings, records whose stored memories do not give the recorded losses when they take the exam again (`forming.replay`).

**Reported without a test:** how well every hidden function was found, tasks explained per day, 24 rows, computation of every arm, cost per task with and without the experience, `recall` (stored computations only).

**By construction.** `keep` and `foreign` have no quantity on which a level 2 function could be seen as a function of two quantities; that they fail there says that the chain is needed, not that they learn badly. The test is whether `build` gets the chain from an unsorted pool.

**What a positive result would mean, and what not.** The operations are functions found by the learner; no list given by a person contains them. Repeated improvement here means repeated passes over one fixed pool; that there are three levels to climb was chosen by a person. "Solves more" shows more knowledge; only the claims on *new* functions concern learning ability, and they measure loss after a fixed number of tasks. The worlds are built from functions of two quantities applied to each other, which suits this learner. The result would not show that real problems have such structure, and not that the learner improved its own method. On real tables with few labels no such gain was found (ledger V22).

## Changes after the independent reading (all before any confirmatory world was generated)

1. **Worlds:** inner values were standardised on the rows of each task, so a computation of level 2 or 3 was a slightly different function in every task, which no whole function (`flat`, `network`) can represent. Repaired: fixed shift and scale per function. Easier for the rivals.
2. **`flat`** had two widths, both too large: now six, chosen again from the pooled tasks. A stronger rival.
3. **"Every day makes a better learner"** averaged over levels that a day cannot touch. Now two claims: solves more (own level of each day) and learns new functions better.
4. A life that ends early is judged by its last learner instead of leaving the claim untested.
5. Tasks without a function and tasks with exchanged answers are two rates; the many exchanged ones could hide that all functionless tasks are explained.
6. The world without reuse is now lived through by the same procedure on an unsorted pool.
7. `foreign` keeps its computations in the exam (it had lost them); revision leaves foreign operations alone.
8. New functions are unlike the old ones.
9. Stored computations are tried with either sign: a sign is an accident of how an operation was found.
10. The check "equal results under two names" refused honest twins (a memory that neither helps nor hurts); it now compares only arms that must differ, and digests of their memories.

## Change after all records existed (06:44 UTC 2026-12-30)

11. **A check was wrong, no rule of a claim changed.** The check "one learner under two names" compared the digests of all stored memories. `forming.py` stores the last evening of the life (`day 3`) and the finished learner (`build`) from the same snapshot, so every honest record was refused as contaminated; the test did not notice because its made-up records gave the two different digests. Now the last evening *must* equal `build`, and all others must differ. Found when the audit refused all twelve claims in all six worlds alike. The per-arm means of the records had been printed while looking for the reason, before the repair; margins, units, contrasts and seeds are untouched.

12. **The same check in the world without reuse** (07:17 UTC 2026-12-30, after change 11, all records existed). In four of six such worlds the builder finds nothing it could build with, holds as many computations as `keep` every evening and answers every question alike; that is what the claim "nothing to gain without reusable functions" is about, and the check refused it. Now `build` and `keep` may answer alike there, only if their lives show equal numbers of computations every evening. Everywhere else equal answers are refused as before. Seen on the way: the digests contain the names a life gave its operations, so one learner under two *lives* is caught by its answers, not by its digest. The two claims concerned (*nothing to gain without reusable functions*, *leaves tasks alone that it cannot solve*) are to be read as results after a repair made with the records known.

## Changes after the architecture challenge (20:06 UTC, before any confirmatory world was generated; `VERIFICATION.md`, V7)

1. **Found operations were judged by the tasks they were shaped from.** In the world without reuse three operations "explained" 4 of 8 tasks whose functions occur once: two unrelated tasks fitted together by 121 coefficients. Now every operation is judged by tasks it was shaped without. In development: 0 of 8 instead of 4 and 1.
2. The fixed threshold of 0.1 took chance hits: on unsolvable levels `build` was 0.26 to 0.67 **worse** than doing nothing. Now the scrambled search decides, in all arms: 0.00 to 0.04. New claim, tested against 0; a day no longer gets credit for ending harm done the evening before.
3. "Learns better every day" and "what any other memory cannot" hold nearly by construction: renamed, `later experience` and `again` added.
4. `unrevised` lost more than later evidence: replaced by `fresh`.
5. `flat` never merged doubles and saw the pool once: repaired.
6. `exchanged` as a life of its own ended on its first day and could not fail: exchanged tasks are now in the learner's own pool.
7. Missing rival `parts` added.
8. An end-to-end nested fit over the whole pool is still missing as a rival.

## Development results of the design before this challenge (world 0)

Mean log loss relative to the linear start, 48 rows, 24 tasks per cell:

| Learner | level 1 | level 2 | level 3 | new 2 | new 3 |
|---|---|---|---|---|---|
| build | -2.95 | -2.94 | -2.81 | -2.77 | -2.66 |
| keep | -2.84 | 0.07 | 0.27 | -0.02 | 0.30 |
| foreign | -2.84 | -0.03 | 0.22 | -0.20 | 0.24 |
| unrevised | -2.78 | -1.96 | -1.93 | -2.06 | -1.60 |
| after day 0 / 1 / 2 | -2.85 / -2.89 / -2.95 | 0.05 / -2.69 / -2.93 | 0.27 / -0.39 / -2.81 | | |
| recall of whole computations | -2.68 | -2.72 | -2.57 | 0.16 | 0.19 |
| surface | -1.64 | 0.15 | 0.10 | 0.05 | -0.08 |
| conventional | -1.29 | 0.02 | 0.05 | -0.03 | -0.02 |
| flat | -2.56 | -0.90 | 0.12 | 0.28 | 0.25 |
| network | -0.06 | -0.04 | -0.01 | -0.04 | -0.04 |
| true functions | -2.82 | -2.97 | -2.95 | -2.90 | -2.90 |

Pool: 36 of 36 tasks explained on every level after three days, 1 of the 8 tasks with functions that hardly come back, 0 of 8 without a function, 0 of 124 with exchanged answers. Learning new functions (loss after 8 / 16 tasks): of inputs, all learners alike (-1.61 to -1.75 / -2.43); of level 1 values, nothing 0.00 / 0.00, day 0 -1.19 / -1.55, day 1 -1.52 / -1.99, last -1.66 / -2.09, foreign 0.36 / 0.35; of level 2 values, nothing 0.00 / 0.21, day 0 0.22 / 0.22, day 1 -0.80 / -1.23, last -0.99 / -1.47, foreign 0.32 / 0.32.

## Development results of the final design (world 0; 24 / 48 rows)

| Learner | level 1 | level 2 | level 3 | new 2 | new 3 |
|---|---|---|---|---|---|
| build | -2.81 / -2.95 | -2.60 / -2.94 | -2.66 / -2.81 | -2.76 / -2.75 | -2.50 / -2.65 |
| fresh | -2.63 / -2.85 | -1.62 / -2.13 | -1.50 / -1.88 | -1.52 / -1.58 | -1.23 / -1.75 |
| keep | -2.62 / -2.84 | 0.04 / -0.05 | 0.00 / 0.01 | 0.05 / -0.04 | 0.05 / 0.00 |
| foreign | -2.62 / -2.84 | 0.04 / -0.06 | 0.03 / -0.01 | 0.03 / -0.12 | 0.05 / 0.02 |
| parts | -1.05 / -2.01 | -1.11 / -2.07 | -0.31 / -1.75 | -0.68 / -1.93 | -0.45 / -1.94 |
| flat | -2.62 / -2.84 | -0.61 / -0.93 | 0.04 / 0.03 | 0.19 / 0.05 | 0.09 / 0.04 |
| recall | -2.45 / -2.68 | -2.27 / -2.71 | -2.30 / -2.57 | 0.45 / 0.16 | 0.42 / 0.19 |
| surface | -0.58 / -1.58 | 0.02 / 0.03 | 0.00 / 0.01 | 0.07 / 0.04 | -0.01 / -0.04 |
| conventional | -0.33 / -1.29 | 0.05 / 0.02 | 0.10 / 0.05 | 0.05 / -0.03 | 0.08 / -0.02 |
| network | -0.02 / -0.07 | -0.04 / -0.03 | -0.01 / -0.03 | -0.06 / -0.04 | 0.00 / -0.05 |
| evening 0 | -2.63 / -2.85 | 0.04 / -0.07 | 0.00 / 0.01 | | |
| evening 1 | -2.71 / -2.89 | -2.11 / -2.69 | 0.06 / -0.42 | | |
| evening 2 | -2.80 / -2.95 | -2.59 / -2.93 | -2.65 / -2.81 | | |
| true functions | -2.57 / -2.82 | -2.63 / -2.97 | -2.73 / -2.95 | -2.61 / -2.90 | -2.57 / -2.90 |
| build in the world without reuse | -2.61 / -2.84 | 0.00 / 0.04 | 0.02 / 0.03 | | |

Explained at the end by `build`: 36 of 36 on every level, 1 of 8 whose function never comes back, 0 of 8 without a function, 0 of 16 with exchanged answers. `flat` chose three-input tables and explains 24 of 36 on level 2, none on level 3. New functions of level 2 values from 8 tasks: nothing 0.00, `last` -1.03, `foreign` 0.02. The arms `again` and 16 tasks were still being computed when this was frozen.

**Expected weak point.** One world only: with six worlds, a single world in which one of four functions of a level is missed lowers "solves more every day", which takes the smallest of three steps.

## Freeze (2026-12-27 22:32 UTC, before any confirmatory world was generated)

Code: export `8c26cf4fc5d7`, queue `queue_forms.txt`, worker 12. Jobs: `forming.pool`, `forming.poolflat`, `forming.replay`, `forming.replayflat` for worlds 1001 to 1006.
