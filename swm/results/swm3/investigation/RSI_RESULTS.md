# Recursive improvement (workstream 9)

Written by `experiments/swm3/handoff/results.py`. Recursion on the training of neural networks is the work of the A40 worker and reported there.

**What changes from generation to generation here:** the memory an improver searches with (ladder), and eight settings of its search (self-editing). The search, the kind of edits and the way outcomes are learned from are written by Claude.

## Improvers whose discoveries are the tools of the next generation

| Claim | Result | Difference |
|---|---|---|
| descendants discover what the frozen ancestor cannot | SUPPORTED | +0.938 [+0.865, +1.010] |
| improvement goes on after the first generation | SUPPORTED | +0.984 [+0.947, +1.021] |
| need their own ladder's discoveries | SUPPORTED | +0.938 [+0.888, +0.987] |
| nothing to gain without reusable parts | SUPPORTED | +0.000 [+0.000, +0.000] |
| every generation makes better tools from the same experience | SUPPORTED | +0.781 [+0.647, +0.915] |
| learners with the last tools beat all others on level 4 | SUPPORTED | +2.598 [+2.474, +2.722] |
| tools serve combinations of level 4 never practised | SUPPORTED | +2.560 [+2.379, +2.742] |

*8 registered ladder worlds, mean and 95% interval over them.*

Mechanisms found of 4 in each stage, same tasks, at least equal computation:

| Lineage | stage 1 | stage 2 | stage 3 | stage 4 |
|---|---|---|---|---|
| recursive | 4.0 [4.0, 4.0] | 4.0 [4.0, 4.0] | 4.0 [4.0, 4.0] | 3.9 [3.6, 4.2] |
| ancestor | 4.0 [4.0, 4.0] | 0.6 [-0.3, 1.5] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| first | 4.0 [4.0, 4.0] | 4.0 [4.0, 4.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| unrelated | 4.0 [4.0, 4.0] | 0.6 [0.0, 1.2] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |

Every generation given the same stage of a level (found of 4):

| Improver | level 2 | level 3 | level 4 |
|---|---|---|---|
| I0 | 0.6 [0.0, 1.2] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| I1 | 4.0 [4.0, 4.0] | 0.1 [-0.2, 0.4] | 0.0 [0.0, 0.0] |
| I2 | 4.0 [4.0, 4.0] | 3.9 [3.6, 4.2] | 0.0 [0.0, 0.0] |
| I3 | 4.0 [4.0, 4.0] | 3.9 [3.6, 4.2] | 4.0 [4.0, 4.0] |

Learners that solve new tasks from 48 rows with what an improver hands over (mean log loss, lower is better):

| Memory from | level 1 | level 2 | level 3 | level 4 | new 3 | new 4 |
|---|---|---|---|---|---|---|
| recursive | -2.63 [-2.75, -2.51] | -2.62 [-2.76, -2.48] | -2.68 [-2.80, -2.56] | -2.64 [-2.68, -2.60] | -2.62 [-2.72, -2.52] | -2.58 [-2.68, -2.48] |
| ancestor | -2.64 [-2.75, -2.52] | -2.54 [-2.67, -2.41] | -0.12 [-0.83, 0.59] | 0.33 [0.15, 0.50] | -0.06 [-0.54, 0.43] | 0.35 [0.24, 0.45] |
| first | -2.62 [-2.76, -2.49] | -2.62 [-2.74, -2.50] | -2.65 [-2.76, -2.54] | 0.28 [0.05, 0.51] | -2.64 [-2.74, -2.55] | 0.29 [0.15, 0.43] |
| unrelated | -2.64 [-2.75, -2.52] | -2.58 [-2.73, -2.42] | -0.14 [-0.64, 0.35] | 0.35 [0.16, 0.54] | -0.20 [-0.94, 0.55] | 0.36 [0.28, 0.44] |
| nothing | -2.82 [-2.93, -2.70] | -0.25 [-0.62, 0.11] | 0.06 [-0.01, 0.14] | 0.18 [0.06, 0.29] | 0.03 [-0.12, 0.17] | 0.18 [0.13, 0.23] |
| I1 | -2.71 [-2.84, -2.59] | -2.65 [-2.77, -2.53] | 0.15 [0.01, 0.29] | 0.32 [0.15, 0.49] | 0.14 [-0.01, 0.29] | 0.35 [0.28, 0.42] |
| I2 | -2.66 [-2.78, -2.54] | -2.65 [-2.78, -2.52] | -2.68 [-2.79, -2.57] | 0.32 [0.12, 0.52] | -2.66 [-2.77, -2.56] | 0.29 [0.15, 0.44] |
| I3 | -2.67 [-2.80, -2.54] | -2.63 [-2.76, -2.49] | -2.73 [-2.84, -2.61] | -2.66 [-2.70, -2.61] | -2.08 [-2.98, -1.17] | -2.61 [-2.72, -2.50] |
| conventional | -0.98 [-1.23, -0.74] | -0.22 [-0.45, 0.00] | -0.10 [-0.21, 0.01] | -0.04 [-0.16, 0.08] | -0.12 [-0.23, -0.00] | -0.02 [-0.12, 0.08] |
| exhaustive |  | -2.74 [-2.85, -2.62] | 0.17 [0.00, 0.33] | 0.24 [0.06, 0.43] |  |  |

## Improvers that edit their own search

| Claim | Result | Difference |
|---|---|---|
| the descendant beats its frozen ancestor on new worlds | SUPPORTED | +0.907 [+0.404, +1.409] |
| accumulating edits beats as many edits of the ancestor | INCONCLUSIVE | +0.056 [-0.035, +0.148] |
| choosing by results matters | INCONCLUSIVE | +0.221 [-0.153, +0.595] |
| learning from the outcomes of its own edits beats blind edits | INCONCLUSIVE | +0.273 [-0.032, +0.577] |
| outcomes of earlier lives predict which edits help in a new world | SUPPORTED | +0.190 [+0.070, +0.309] |
| they tell more than the places where earlier lives ended | INCONCLUSIVE | +0.145 [-0.090, +0.381] |
| outcomes of edits in earlier lives help from the first generation | INCONCLUSIVE | +0.055 [-0.122, +0.233] |
| these outcomes must be true | INCONCLUSIVE | +0.020 [-0.029, +0.068] |
| knowing the outcomes beats inheriting the last procedure | UNSUPPORTED | -0.251 [-0.411, -0.092] |
| the experienced descendant also learns unfamiliar targets better | SUPPORTED | +0.125 [+0.100, +0.149] |
| it does no harm on any unfamiliar target | SUPPORTED | +0.041 [-0.015, +0.097] |

*8 registered lineages, mean and 95% interval over them.*

| Procedure | worlds | few | flat | physics | tables |
|---|---|---|---|---|---|
| I0 | -1.49 [-1.76, -1.21] | -1.05 [-1.28, -0.82] | -0.86 [-1.00, -0.71] | -0.30 [-0.37, -0.23] | 0.16 [0.12, 0.20] |
| recursive 1 | -1.99 [-2.49, -1.50] | -1.61 [-2.08, -1.15] | -1.01 [-1.18, -0.84] | -0.34 [-0.42, -0.25] | 0.02 [-0.08, 0.12] |
| recursive 2 | -2.33 [-2.58, -2.09] | -1.89 [-2.16, -1.63] | -1.04 [-1.16, -0.92] | -0.34 [-0.42, -0.26] | 0.00 [-0.08, 0.09] |
| recursive 3 | -2.39 [-2.69, -2.09] | -1.96 [-2.27, -1.66] | -1.10 [-1.18, -1.01] | -0.30 [-0.37, -0.24] | -0.02 [-0.09, 0.05] |
| frozen 3 | -2.02 [-2.41, -1.63] | -1.66 [-2.00, -1.33] | -1.01 [-1.15, -0.88] | -0.33 [-0.41, -0.25] | 0.02 [-0.05, 0.09] |
| drift 3 | -1.48 [-1.95, -1.00] | -1.10 [-1.59, -0.62] | -0.97 [-1.20, -0.74] | -0.33 [-0.38, -0.28] | 0.09 [-0.04, 0.22] |
| learned 1 | -1.99 [-2.49, -1.50] | -1.61 [-2.08, -1.15] | -1.01 [-1.18, -0.84] | -0.34 [-0.42, -0.25] | 0.02 [-0.08, 0.12] |
| learned 3 | -2.58 [-2.90, -2.27] | -2.31 [-2.61, -2.01] | -1.15 [-1.29, -1.01] | -0.28 [-0.33, -0.23] | -0.04 [-0.06, -0.01] |
| carried 1 | -2.49 [-2.91, -2.06] | -2.00 [-2.33, -1.67] | -1.05 [-1.19, -0.92] | -0.33 [-0.41, -0.26] | -0.01 [-0.12, 0.10] |
| carried 3 | -2.57 [-2.84, -2.29] | -2.32 [-2.55, -2.09] | -1.09 [-1.19, -0.98] | -0.27 [-0.33, -0.21] | -0.01 [-0.06, 0.03] |
| misled 1 | -2.06 [-2.67, -1.45] | -1.69 [-2.12, -1.26] | -1.10 [-1.29, -0.91] | -0.31 [-0.37, -0.25] | 0.00 [-0.10, 0.11] |
| heir 1 | -2.62 [-2.88, -2.36] | -2.32 [-2.61, -2.02] | -1.10 [-1.20, -0.99] | -0.28 [-0.33, -0.24] | -0.04 [-0.07, -0.01] |
| heir 3 | -2.61 [-2.87, -2.35] | -2.29 [-2.56, -2.02] | -1.09 [-1.19, -0.99] | -0.28 [-0.33, -0.23] | -0.04 [-0.07, -0.01] |

Every generation on its own (loss of the generation before minus its own, new worlds, mean of 48 and 24 rows):

| Step | gain | lineages with a gain above 0.05 |
|---|---|---|
| I0 to recursive 1 | 0.54 [-0.09, 1.16] | 6 of 8 |
| recursive 1 to recursive 2 | 0.31 [-0.09, 0.70] | 5 of 8 |
| recursive 2 to recursive 3 | 0.06 [-0.03, 0.16] | 4 of 8 |

Improvement is **not shown to be repeated**: at least one step has an interval that reaches zero. The registered claim is about the net gain only.

Differences before the rule about equal computation, and the rival's share of candidates looked at:

| Claim | raw difference | rival's share, mean (lowest) | reason |
|---|---|---|---|
| accumulating edits beats as many edits of the ancestor | +0.334 [-0.001, +0.668] | 0.92 (0.61) |  |
| choosing by results matters | +0.886 [+0.273, +1.498] | 0.90 (0.41) |  |
| learning from the outcomes of its own edits beats blind edits | +0.273 [-0.032, +0.577] | 1.34 (0.99) |  |
| outcomes of edits in earlier lives help from the first generation | +0.439 [-0.129, +1.006] | 0.70 (0.27) |  |
| these outcomes must be true | +0.366 [-0.049, +0.780] | 0.74 (0.23) | not matched in computation |
| knowing the outcomes beats inheriting the last procedure | -0.225 [-0.425, -0.026] | 0.46 (0.20) |  |

What the experience knows about edits it never saw (rank correlation with what they brought):

| Prediction from | pooled | among edits of one parent |
|---|---|---|
| true outcomes of 72 earlier edits | 0.77 [0.72, 0.81] | 0.73 [0.68, 0.78] |
| outcomes exchanged inside every generation | 0.60 [0.47, 0.74] | 0.55 [0.46, 0.64] |
| outcomes exchanged among all 72 | 0.25 [0.05, 0.46] | 0.19 [-0.02, 0.40] |
| no outcomes: closer to the nearest end point of an earlier life | 0.57 [0.23, 0.92] | 0.58 [0.31, 0.85] |
| no knowledge: number of settings changed | 0.26 [0.09, 0.43] | 0.15 [-0.02, 0.31] |

Unfamiliar targets, I0 minus carried 3 with harm on tables counted as zero: 0.06 [0.05, 0.08]. Same score on every problem of new worlds as recursive 3 (nothing left to tell them apart): learned 3 in 0, heir 3 in 0 of 8 lineages.

Who made the memory and who uses it (one more world):

| | mean log loss |
|---|---|
| made by ancestor, used by ancestor | -1.59 [-1.86, -1.33] |
| made by ancestor, used by descendant | -2.13 [-2.42, -1.84] |
| made by descendant, used by ancestor | -1.60 [-1.84, -1.35] |
| made by descendant, used by descendant | -2.18 [-2.67, -1.68] |

Computation (candidates looked at while improving):

| Lineage | own three generations | earlier lives |
|---|---|---|
| recursive | 39,784,558 | 0 |
| frozen | 32,808,698 | 0 |
| drift | 32,970,030 | 0 |
| learned | 29,761,054 | 0 |
| carried | 36,034,274 | 140,098,596 |
| misled | 30,131,332 | 140,098,596 |
| heir | 29,697,459 | 140,098,596 |

## The same improver, 24 fresh lineages without earlier lives: does it learn from its own edits?

| Claim | Result | Difference |
|---|---|---|
| learning from their outcomes beats blind edits | INCONCLUSIVE | +0.035 [-0.085, +0.154] |
| the outcomes must be true | INCONCLUSIVE | +0.006 [-0.101, +0.113] |
| choosing by results matters | SUPPORTED | +0.536 [+0.238, +0.834] |
| accumulating beats as many edits of the ancestor | SUPPORTED | +0.169 [+0.008, +0.329] |
| every generation improves on the one before | SUPPORTED | +0.229 [+0.026, +0.432] |

*24 registered lineages, mean and 95% interval over them.*

Mean log loss on new worlds (48 and 24 rows), lower is better; the switch is `support` 1: store a discovery after one task instead of two.

| Improver | loss | lineages with the switch | with it | without it |
|---|---|---|---|---|
| I0 | -1.39 [-1.53, -1.24] | 0 of 24 |  | -1.39 [-1.53, -1.24] |
| recursive 3 | -2.26 [-2.46, -2.06] | 22 of 24 | -2.35 [-2.51, -2.20] | -1.22 [-3.13, 0.70] |
| learned 1 | -1.70 [-1.93, -1.47] | 9 of 24 | -2.23 [-2.47, -1.99] | -1.39 [-1.60, -1.17] |
| learned 2 | -2.11 [-2.37, -1.86] | 17 of 24 | -2.42 [-2.60, -2.24] | -1.37 [-1.71, -1.02] |
| learned 3 | -2.34 [-2.55, -2.14] | 20 of 24 | -2.48 [-2.66, -2.30] | -1.68 [-2.35, -1.01] |
| fooled 3 | -2.34 [-2.54, -2.13] | 22 of 24 | -2.42 [-2.60, -2.24] | -1.38 [-3.46, 0.70] |
| frozen 3 | -2.09 [-2.32, -1.86] | 20 of 24 | -2.21 [-2.43, -2.00] | -1.47 [-2.33, -0.61] |
| drift 3 | -1.72 [-1.98, -1.47] | 9 of 24 | -2.37 [-2.67, -2.06] | -1.34 [-1.49, -1.18] |

Among lineages in which both have the switch, blind edits minus learning from outcomes: 0.11 [-0.00, 0.23] (19 lineages).

Among lineages in which both have the switch, exchanged outcomes minus true ones: 0.04 [-0.08, 0.15] (20 lineages).

Among lineages in which both have the switch, edits of the ancestor minus accumulated edits: 0.12 [-0.01, 0.25] (20 lineages).

**Control after the fact** (the switch was found by reading the lineages): the ancestor with `support` 1 and nothing else changed.

| Improver | loss | minus the ancestor with the switch | million candidates |
|---|---|---|---|
| ancestor with the switch | -2.12 [-2.28, -1.95] | | 9.8 |
| I0 | -1.39 [-1.53, -1.24] | 0.73 [0.57, 0.89] | 3.3 |
| recursive 3 | -2.26 [-2.46, -2.06] | -0.14 [-0.30, 0.02] | 4.0 |
| learned 1 | -1.70 [-1.93, -1.47] | 0.42 [0.19, 0.65] | 4.5 |
| learned 2 | -2.11 [-2.37, -1.86] | 0.00 [-0.23, 0.23] | 5.4 |
| learned 3 | -2.34 [-2.55, -2.14] | -0.23 [-0.38, -0.07] | 3.2 |
| fooled 3 | -2.34 [-2.54, -2.13] | -0.22 [-0.36, -0.07] | 4.1 |
| frozen 3 | -2.09 [-2.32, -1.86] | 0.03 [-0.14, 0.19] | 5.8 |
| drift 3 | -1.72 [-1.98, -1.47] | 0.39 [0.16, 0.63] | 4.6 |

## A learner that reads its own experience again

The learner made from 512 tasks of 16 rows reads the same tasks again and makes the next learner; `half` has 256 of them (domain verdicts: TRANSFER_RESULTS.md).

| Claim | Result | Difference |
|---|---|---|
| a better learner learns more from the same experience | SUPPORTED | +0.127 [+0.102, +0.152] |
| and once more | SUPPORTED | +0.071 [+0.043, +0.099] |
| a second reading is worth more than twice the experience | SUPPORTED | +0.045 [+0.018, +0.073] |
| the reader must know the domain | SUPPORTED | +0.107 [+0.079, +0.135] |

Mean log loss on new tasks, 12 seeds, lower is better:

|  | waves | rings | plaids | stripes | mean |
|---|---|---|---|---|---|
| generation 1 | -1.64 [-2.05, -1.22] | -1.26 [-1.53, -0.99] | -2.05 [-2.38, -1.71] | -1.23 [-1.31, -1.16] | -1.54 [-1.73, -1.36] |
| generation 2 | -1.72 [-2.11, -1.33] | -1.31 [-1.57, -1.06] | -2.36 [-2.62, -2.10] | -1.46 [-1.57, -1.35] | -1.71 [-1.88, -1.54] |
| generation 3 | -1.75 [-2.12, -1.38] | -1.34 [-1.59, -1.08] | -2.48 [-2.65, -2.31] | -1.56 [-1.67, -1.45] | -1.78 [-1.93, -1.64] |
| generation 4 | -1.77 [-2.13, -1.41] | -1.34 [-1.60, -1.09] | -2.52 [-2.66, -2.38] | -1.58 [-1.69, -1.47] | -1.80 [-1.94, -1.67] |
| generation 5 | -1.77 [-2.13, -1.42] | -1.34 [-1.60, -1.09] | -2.52 [-2.66, -2.39] | -1.60 [-1.71, -1.49] | -1.81 [-1.95, -1.67] |
| longer | -1.64 [-2.03, -1.25] | -1.26 [-1.51, -1.01] | -2.07 [-2.40, -1.74] | -1.37 [-1.47, -1.27] | -1.59 [-1.77, -1.40] |
| half, once | -1.54 [-1.98, -1.11] | -1.19 [-1.47, -0.90] | -1.95 [-2.32, -1.58] | -1.16 [-1.24, -1.08] | -1.46 [-1.66, -1.26] |
| half | -1.60 [-2.02, -1.18] | -1.22 [-1.51, -0.93] | -2.21 [-2.54, -1.87] | -1.33 [-1.45, -1.22] | -1.59 [-1.78, -1.40] |
| stranger | -1.68 [-2.06, -1.30] | -1.29 [-1.55, -1.03] | -2.17 [-2.46, -1.88] | -1.28 [-1.39, -1.17] | -1.61 [-1.77, -1.44] |
| told | -1.87 [-2.16, -1.59] | -1.48 [-1.69, -1.27] | -2.56 [-2.67, -2.44] | -1.66 [-1.75, -1.57] | -1.89 [-2.00, -1.78] |

Differences in every domain (positive: the second is better); verdicts above rest on the mean only:

|  | waves | rings | plaids | stripes | mean |
|---|---|---|---|---|---|
| generation 1 minus generation 2 | 0.08 [0.05, 0.11] | 0.05 [0.03, 0.07] | 0.31 [0.23, 0.40] | 0.22 [0.16, 0.28] | 0.17 [0.14, 0.19] |
| generation 2 minus generation 3 | 0.03 [0.01, 0.05] | 0.02 [0.02, 0.03] | 0.12 [0.03, 0.22] | 0.10 [0.07, 0.14] | 0.07 [0.04, 0.10] |
| generation 3 minus generation 4 | 0.02 [0.00, 0.03] | 0.01 [-0.00, 0.02] | 0.03 [-0.01, 0.08] | 0.02 [-0.01, 0.04] | 0.02 [0.01, 0.03] |
| generation 4 minus generation 5 | 0.01 [-0.00, 0.01] | 0.00 [-0.00, 0.01] | 0.01 [-0.01, 0.02] | 0.02 [0.01, 0.04] | 0.01 [0.00, 0.01] |
| longer minus generation 2 | 0.08 [0.05, 0.10] | 0.05 [0.02, 0.09] | 0.29 [0.21, 0.37] | 0.08 [0.05, 0.12] | 0.13 [0.10, 0.15] |
| stranger minus generation 2 | 0.04 [0.01, 0.07] | 0.02 [0.00, 0.04] | 0.19 [0.12, 0.26] | 0.18 [0.13, 0.23] | 0.11 [0.08, 0.14] |
| generation 1 minus half | -0.04 [-0.07, -0.01] | -0.04 [-0.08, -0.00] | 0.16 [0.07, 0.25] | 0.10 [0.04, 0.16] | 0.05 [0.02, 0.07] |

## Research on real training, generation by generation

| Claim | Result | Difference |
|---|---|---|
| the third descendant's experiments teach more than random ones | SUPPORTED | +0.047 [+0.034, +0.059] |
| more than its frozen ancestor's | UNSUPPORTED | +0.005 [-0.004, +0.015] |
| more than an ancestor's with as many trainings | UNSUPPORTED | -0.003 [-0.009, +0.003] |
| experience it chose itself makes a better chooser than as much random experience | UNSUPPORTED | -0.004 [-0.017, +0.009] |
| every generation is better than the one before | UNSUPPORTED | -0.001 [-0.010, +0.007] |
| there is still something to gain | SUPPORTED | +0.026 [+0.021, +0.031] |

Regret of a fresh learner that learned from 576 trainings chosen by each of them, 12 youths, lower is better:

| Chooser | generation 1 | generation 2 | generation 3 |
|---|---|---|---|
| random choice | 0.309 [0.302, 0.316] | 0.307 [0.299, 0.314] | 0.313 [0.304, 0.322] |
| frozen ancestor | 0.271 [0.265, 0.277] | 0.271 [0.266, 0.276] | 0.271 [0.264, 0.278] |
| descendant | 0.270 [0.264, 0.277] | 0.265 [0.259, 0.271] | 0.266 [0.259, 0.272] |
| equal ancestor | 0.274 [0.269, 0.280] | 0.266 [0.259, 0.272] | 0.263 [0.259, 0.267] |
| random experience | 0.273 [0.263, 0.283] | 0.263 [0.257, 0.268] | 0.262 [0.252, 0.271] |
| told | 0.256 [0.249, 0.264] | 0.247 [0.240, 0.253] | 0.240 [0.233, 0.246] |

## When an inherited memory does not apply

| Claim | Result | Difference |
|---|---|---|
| a memory from another world harms the usual rule | SUPPORTED | +0.152 [+0.091, +0.214] |
| scrambled search rejects that memory without experience | SUPPORTED | +0.024 [-0.015, +0.064] |
| scrambled search still uses the right memory | SUPPORTED | +2.975 [+2.854, +3.097] |
| learned trust is lost after a move | UNSUPPORTED | -0.024 [-0.053, +0.005] |
| thresholds tuned on experience elsewhere reject it as well | SUPPORTED | +0.015 [-0.020, +0.050] |
| learned trust beats thresholds tuned on the same rehearsals | UNSUPPORTED | -0.025 [-0.073, +0.024] |

*8 registered worlds, mean and 95% interval over them.*
