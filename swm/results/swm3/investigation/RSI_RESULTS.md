# Recursive improvement (workstream 9)

Written by `experiments/swm3/handoff/results.py`. Recursion on the training of neural networks is the work of the A40 worker and reported there.

**What changes from generation to generation here:** the memory an improver searches with (ladder), and eight settings of its search (self-editing). The search, the kind of edits and the way outcomes are learned from are written by Claude.

## Improvers whose discoveries are the tools of the next generation

| Claim | Result | Difference |
|---|---|---|
| descendants discover what the frozen ancestor cannot | NOT TESTED | registered runs not complete |
| improvement goes on after the first generation | NOT TESTED | registered runs not complete |
| need their own ladder's discoveries | NOT TESTED | registered runs not complete |
| nothing to gain without reusable parts | NOT TESTED | registered runs not complete |
| every generation makes better tools from the same experience | NOT TESTED | registered runs not complete |
| learners with the last tools beat all others on level 4 | NOT TESTED | registered runs not complete |
| tools serve combinations of level 4 never practised | NOT TESTED | registered runs not complete |

*Development only (1 ladder worlds); the registered runs are not complete. No claim rests on these numbers.*

Mechanisms found of 4 in each stage, same tasks, at least equal computation:

| Lineage | stage 1 | stage 2 | stage 3 | stage 4 |
|---|---|---|---|---|
| recursive | 4.0 | 4.0 | 4.0 | 3.0 |
| ancestor | 4.0 | 0.0 | 0.0 | 0.0 |
| first | 4.0 | 4.0 | 0.0 | 0.0 |
| unrelated | 4.0 | 0.0 | 0.0 | 0.0 |

Every generation given the same stage of a level (found of 4):

| Improver | level 2 | level 3 | level 4 |
|---|---|---|---|
| I0 | 0.0 | 0.0 | 0.0 |
| I1 | 4.0 | 0.0 | 0.0 |
| I2 | 4.0 | 4.0 | 0.0 |
| I3 | 4.0 | 4.0 | 3.0 |

Learners that solve new tasks from 48 rows with what an improver hands over (mean log loss, lower is better):

| Memory from | level 1 | level 2 | level 3 | level 4 | new 3 | new 4 |
|---|---|---|---|---|---|---|
| recursive | -2.52 | -2.73 | -2.57 | -2.72 | -2.70 | -2.66 |
| ancestor | -2.49 | -2.79 | 0.11 | 0.37 | 0.17 | 0.22 |
| first | -2.51 | -2.75 | -2.65 | 0.38 | -2.83 | 0.20 |
| unrelated | -2.54 | -2.68 | 0.04 | 0.43 | 0.12 | 0.32 |
| nothing | -2.60 | -0.16 | 0.17 | 0.19 | -0.02 | 0.18 |
| I1 | -2.57 | -2.80 | 0.22 | 0.38 | 0.13 | 0.25 |
| I2 | -2.54 | -2.79 | -2.61 | 0.36 | -2.89 | 0.24 |
| I3 | -2.53 | -2.78 | -2.65 | -1.84 | -2.81 | 0.06 |
| true | -2.53 | -2.77 | -2.61 | -2.71 | -2.73 | -2.65 |
| conventional | -1.24 | -0.23 | -0.12 | 0.02 | -0.11 | -0.04 |
| exhaustive |  | -2.85 | 0.17 | 0.37 |  |  |

## Improvers that edit their own search

| Claim | Result | Difference |
|---|---|---|
| the descendant beats its frozen ancestor on new worlds | NOT TESTED | registered runs not complete |
| accumulating edits beats as many edits of the ancestor | NOT TESTED | registered runs not complete |
| choosing by results matters | NOT TESTED | registered runs not complete |
| learning from the outcomes of its own edits beats blind edits | NOT TESTED | registered runs not complete |
| outcomes of earlier lives predict which edits help in a new world | NOT TESTED | registered runs not complete |
| they tell more than the places where earlier lives ended | NOT TESTED | registered runs not complete |
| outcomes of edits in earlier lives help from the first generation | NOT TESTED | registered runs not complete |
| these outcomes must be true | NOT TESTED | registered runs not complete |
| knowing the outcomes beats inheriting the last procedure | NOT TESTED | registered runs not complete |
| the experienced descendant also learns unfamiliar targets better | NOT TESTED | registered runs not complete |
| it does no harm on any unfamiliar target | NOT TESTED | registered runs not complete |

*Development only (1 lineages); the registered runs are not complete. No claim rests on these numbers.*

| Procedure | worlds | few | flat | physics | tables |
|---|---|---|---|---|---|
| I0 | -1.10 | -0.64 | -1.04 | -0.21 | 0.21 |
| recursive 1 | -1.25 | -1.01 | -1.16 | -0.26 | 0.00 |
| recursive 2 | -3.19 | -2.91 | -1.94 | -0.26 | 0.00 |
| recursive 3 | -3.19 | -2.91 | -1.94 | -0.26 | 0.00 |
| frozen 3 | -2.76 | -2.46 | -1.04 | -0.21 | 0.21 |
| drift 3 | -1.07 | -0.56 | -0.95 | -0.16 | 0.29 |
| learned 1 | -1.25 | -1.01 | -1.16 | -0.26 | 0.00 |
| learned 3 | -3.19 | -2.91 | -1.16 | -0.26 | 0.00 |
| carried 1 | -3.08 | -2.54 | -1.31 | -0.38 | -0.10 |
| carried 3 | -3.18 | -2.40 | -1.33 | -0.27 | -0.10 |
| misled 1 | -3.08 | -2.54 | -1.31 | -0.38 | -0.10 |
| heir 1 | -3.19 | -2.41 | -1.73 | -0.18 | -0.09 |
| heir 3 | -3.19 | -2.91 | -1.94 | -0.26 | 0.00 |

Every generation on its own (loss of the generation before minus its own, new worlds, mean of 48 and 24 rows):

| Step | gain | lineages with a gain above 0.05 |
|---|---|---|
| I0 to recursive 1 | 0.26 | 1 of 1 |
| recursive 1 to recursive 2 | 1.92 | 1 of 1 |
| recursive 2 to recursive 3 | 0.00 | 0 of 1 |

What the experience knows about edits it never saw (rank correlation with what they brought):

| Prediction from | pooled | among edits of one parent |
|---|---|---|
| true outcomes of 72 earlier edits | 0.61 | 0.67 |
| outcomes exchanged inside every generation | 0.48 | 0.32 |
| outcomes exchanged among all 72 | 0.01 | -0.21 |
| no outcomes: closer to the nearest end point of an earlier life | 0.78 | 0.77 |
| no knowledge: number of settings changed | 0.31 | 0.16 |

Unfamiliar targets, I0 minus carried 3 with harm on tables counted as zero: 0.11. Same score on every problem of new worlds as recursive 3 (nothing left to tell them apart): learned 3 in 1, heir 3 in 1 of 1 lineages.

Who made the memory and who uses it (one more world):

| | mean log loss |
|---|---|
| made by ancestor, used by ancestor | -1.25 |
| made by ancestor, used by descendant | -2.02 |
| made by descendant, used by ancestor | -1.13 |
| made by descendant, used by descendant | -3.13 |

Computation (candidates looked at while improving):

| Lineage | own three generations | earlier lives |
|---|---|---|
| recursive | 24,318,766 | 0 |
| frozen | 39,807,944 | 0 |
| drift | 28,292,884 | 0 |
| learned | 21,983,267 | 0 |
| carried | 45,118,224 | 138,705,917 |
| misled | 41,262,241 | 138,705,917 |
| heir | 24,559,508 | 138,705,917 |

## When an inherited memory does not apply

| Claim | Result | Difference |
|---|---|---|
| a memory from another world harms the usual rule | NOT TESTED | registered runs not complete |
| scrambled search rejects that memory without experience | NOT TESTED | registered runs not complete |
| scrambled search still uses the right memory | NOT TESTED | registered runs not complete |
| learned trust is lost after a move | NOT TESTED | registered runs not complete |
| thresholds tuned on experience elsewhere reject it as well | NOT TESTED | registered runs not complete |
| learned trust beats thresholds tuned on the same rehearsals | NOT TESTED | registered runs not complete |

*Development only (2 worlds); the registered runs are not complete. No claim rests on these numbers.*
