# Preregistration: does a learner that makes its own operations become a better learner by building on them, day after day?

Draft of 2026-12-27 13:50 UTC, rewritten 16:40 UTC after an independent reading (`VERIFICATION.md`, V4). Known: development worlds 0, 1, 2 and 900. Confirmatory: worlds 1001 to 1006 with hidden functions, tasks and exam problems of their own; none has been generated. **Not final until the freeze is entered below.**

**Why.** Every earlier inventor in this project recombined eight operations given by a person (ledger V19). Here the hidden functions are random smooth functions of two quantities that are *outside* that language: single quantities explain at most half of them, the best computation of two given operations at most 60%. A learner can only have them by making them from data.

**Problem (`forming.pool`).** 124 tasks of 128 labelled rows and six inputs in random order: 36 of each of three levels, 8 whose function hardly ever comes back, 8 without any function. Level 1: one of four hidden functions of two inputs. Level 2: one of four *new* functions of a level 1 value and another input. Level 3 likewise on level 2. Every hidden function has a shift and a scale of its own, so a whole computation is **one fixed function of its inputs in every task**. Every task has a linear part and noise of its own; which inputs go where, sign and size differ. Nobody tells the learner the level of a task, the number of functions, or what can be solved when.

**Learner (`forms.live`).** Each day, at most six, it goes through all tasks it cannot explain well yet: tries its operations at all places; if none does it, fits a free surface over every pair of quantities (inputs, and stored computations; at most one of the two is a stored computation) and keeps the best as a new operation. It pools the rows of all tasks that seem to use the same operation, merges doubles, keeps what explains at least two tasks clearly (median drop of the leave-one-out error of 1.0 log units), revises all own operations together through the whole computations, and uses what it has as quantities on the next day. It stops when a day brings nothing new. Decisions use the exact leave-one-out error of the 128 rows; no test rows, no truth.

**Knowledge given by a person (Claude):** the way of finding, pooling, merging, composing and revising; that functions take two quantities of which one is an input (this is how the worlds are built); the size of the noise assumed for a known function (close to the true one); the thresholds.

**Arms on the same tasks.** `build`; `keep` (finds and keeps operations, never builds on them: the frozen first improver); `foreign` (as `keep`, but has four true two-input computations of another world from the start and in the exam); `unrevised`; `exchanged` (answers permuted within every task); `flat` (pooled operations of two, three or four inputs learned whole; six widths, chosen again from the pooled tasks); `network` (a transformer that reads the rows of a task); per task without memory: `surface` (best free surface), `conventional` (ridge, kernels, Gaussian process, neighbours, forest, boosting, chosen by 5-fold error). `true`: ceiling with the hidden functions.

**The network rival is weak.** In development it learned nothing (about -0.03) from 124 tasks, also at its last step. It stays in as reported; no claim rests on having beaten it. The strong rivals are `flat`, `keep` and `conventional`.

**Exam.** 24 fresh tasks per cell, 48 (and 24) labelled rows; loss on independent rows relative to the linear start, in log units. Cells: levels 1 to 3; `new 2`, `new 3`: hidden functions of the last step on another inner computation than in any task of the experience. One answering procedure for all arms with own operations: any of them on any two quantities, stored computations with either sign.

**Frozen learners.** The memory is frozen every evening; a life that ends earlier leaves its last learner for the evenings that do not come. Each evening's learner takes the same exam, and learns *new* hidden functions of inputs, of level 1 values and of level 2 values (correlation below 0.7 with every function of the pool) from 8 or 16 fresh tasks: one stage of learning (`forms.learn`: every operation that serves two tasks, no revision), then 24 fresh tasks with 48 rows. `last` is the learner of the last evening; `foreign` holds eight true computations of two levels of another world.

| Claim | Comparison per world, 48 rows | Decision | Expectation |
|---|---|---|---|
| later levels need them | best of keep, foreign, surface, conventional, network, flat minus `build`; the worse of levels 2 and 3 | mean at least 0.3, 95% interval above 0 | SUPPORTED |
| serve combinations never practised | same on `new 2`, `new 3` | same | SUPPORTED |
| solves more every day | the evening learner against the one before it (first: `surface`), each on the level that day opens; the **smallest** of three steps | same | SUPPORTED |
| learns new functions better every day | mean of 8 and 16 tasks: nothing minus day 0 on functions of level 1 values; day 0 minus day 1 on functions of level 2 values; the **smaller** step | same | SUPPORTED |
| the last learner learns what the first and any other memory cannot | new functions of level 2 values: best of nothing, day 0, foreign, minus `last` | same | SUPPORTED |
| no harm where nothing earlier helps | new functions of plain inputs: `last` minus nothing | equivalence: upper end below 0.3 | SUPPORTED |
| nothing to gain without reusable functions | worlds in which the inner functions occur nowhere else (`forming.poolflat`, same procedure): `keep` minus `build`, levels 2 and 3 | equivalence: upper end below 0.3 | SUPPORTED |
| revising old operations by later evidence helps | `unrevised` minus `build`, mean of all five cells | mean at least 0.1, interval above 0 | uncertain |
| nothing is made of nothing | tasks explained among the 48 without a function, and among the 744 with exchanged answers: two rates | one-sided 95% bounds below 10% and 2% | SUPPORTED |

The two equalities need a yardstick that can differ (ledger V21): "no harm" also requires that learning without experience gains at least 0.3 on these functions; "nothing to gain" also requires that the same difference is at least 0.3 in the worlds with reuse. Otherwise they are INCONCLUSIVE.

Unit: world (6). Code: `evidence.claim_forms`, `claim_silence`. UNSUPPORTED if the upper end is below the margin (superiority) or the lower end above it (equivalence); else INCONCLUSIVE. Refused: other settings than stated, results or memories of one learner under two names, missing evenings.

**Reported without a test:** how well every hidden function was found, tasks explained per day, 24 rows, computation of every arm, cost per task with and without the experience, `recall` (stored computations only).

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

## Development results with the final design (world 0, seen before the freeze)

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

