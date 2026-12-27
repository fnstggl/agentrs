# Preregistration: does a learner that makes its own operations become a better learner by building on them, day after day?

Draft of 2026-12-27 13:50 UTC. Known: development worlds 0, 1, 2 and 900 (small). Confirmatory: worlds 1001 to 1006 with hidden functions, tasks and exam problems of their own; none has been generated. **Not final until the independent reading is answered and the freeze is entered below.**

**Why.** Every earlier inventor in this project recombined eight operations given by a person (ledger V19). Here the hidden functions are random smooth functions of two quantities that are *outside* that language: single quantities explain at most half of them, the best computation of two given operations at most 60%. A learner can only have them by making them from data.

**Problem (`forming.pool`).** 124 tasks of 128 labelled rows and six inputs in random order: 36 of each of three levels, 8 whose function hardly ever comes back, 8 without any function. Level 1: one of four hidden functions of two inputs. Level 2: one of four *new* functions of a level 1 value and another input. Level 3 likewise on level 2. Every task has a linear part and noise of its own; which inputs go where, sign and size differ. Nobody tells the learner the level of a task, the number of functions, or what can be solved when.

**Learner (`forms.live`).** Each day it goes through all tasks it cannot explain yet: tries its operations at all places; if none does it, fits a free surface over every pair of quantities (inputs, and stored computations of one input set) and keeps the best as a new operation. It pools the rows of all tasks that seem to use the same operation, merges doubles, keeps what at least two tasks need, revises all old operations together through the whole computations, and uses what it has as quantities on the next day. It stops when a day brings nothing new. Decisions use the exact leave-one-out error of the 128 rows; no test rows, no truth.

**Arms on the same tasks.** `build`; `keep` (finds and keeps operations, never builds on them: the frozen first improver); `foreign` (as `keep`, but starts with eight true computations of another world); `unrevised`; `exchanged` (answers permuted within every task); `flat` (pooled operations of two, three or four inputs learned whole, similar computation); `network` (a transformer that reads the rows of a task, trained on the same tasks in all arrangements of the inputs); per task without memory: `surface` (best free surface), `conventional` (ridge, kernels, Gaussian process, neighbours, forest, boosting, chosen by 5-fold error). `true`: ceiling with the hidden functions.

**Exam.** 24 fresh tasks per cell, 48 (and 24) labelled rows; loss on independent rows relative to the linear start, in log units. Cells: levels 1 to 3; `new 2`, `new 3`: hidden functions of the last step on another inner computation than in any task of the experience. One answering procedure for all cells.

**Frozen learners.** The memory is frozen every evening. Each evening's learner takes the same exam, and learns *new* hidden functions (of inputs; of level 1 values; of level 2 values) from 8 or 16 fresh tasks.

| Claim | Comparison per world, 48 rows | Decision | Expectation |
|---|---|---|---|
| later levels need own operations | best of keep, foreign, surface, conventional, network, flat minus `build`; the worse of levels 2 and 3 | mean at least 0.3, 95% interval above 0 | SUPPORTED |
| they serve combinations never practised | same on `new 2`, `new 3` | same | SUPPORTED |
| every day makes a better learner | mean of the three levels: surface, day 0, day 1, day 2 on the same problems; the **smallest** of the three steps | same | SUPPORTED |
| later learners find new functions from fewer tasks | new functions of level 2 values, mean of 8 and 16 tasks: best of nothing, day 0, foreign, minus the learner of the last evening but one | same | SUPPORTED |
| no harm where nothing earlier helps | new functions of plain inputs: the last learner minus nothing | equivalence: upper end below 0.3 | SUPPORTED |
| nothing to gain without reusable functions | worlds in which the inner functions occur nowhere else (`forming.flat`): `ancestor` minus `recursive`, levels 2 and 3 | equivalence: upper end below 0.3 | SUPPORTED |
| revising old operations by later evidence helps | `unrevised` minus `build`, mean of all five cells | mean at least 0.1, interval above 0 | uncertain |
| nothing is made of nothing | tasks explained among those without a function and among all with exchanged answers | one-sided 95% bound of the rate below 10% | SUPPORTED |

The two equalities need a yardstick that can differ (lesson of ledger V21): "no harm" also requires that learning without experience gains at least 0.3 on these functions; "nothing to gain" also requires that the same difference is at least 0.3 in the worlds with reuse. Otherwise they are INCONCLUSIVE.

Unit: world (6). Code: `evidence.claim_forms`, `claim_silence`. UNSUPPORTED if the upper end is below the margin (superiority) or the lower end above it (equivalence); else INCONCLUSIVE.

**Reported without a test:** how well every hidden function was found (correlation after removal of linear parts), tasks explained per day, 24 rows, computation of every arm, cost per task with and without the experience, `recall` (stored computations only).

**What a positive result would mean, and what not.** The operations are functions found by the learner; no list given by a person contains them. The way of finding them (surfaces over pairs, pooling, merging, composing, revising) was written by a person (Claude), and the worlds are built from functions of two quantities applied to each other, which suits this way. The result would show repeated improvement of a learner through its own inventions in a world with such structure, not that real problems have it, and not that the learner improved its own method. On real tables with few labels no such gain was found (ledger V22).
