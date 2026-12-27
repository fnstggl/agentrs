# Claims

Rebuilt from saved records by `experiments/swm3/handoff/claims.py`, 2026-12-27 23:18 UTC. The decision rules are in `swm2.investigation.evidence` and in the `PREREG_*.md`.

9 INCONCLUSIVE, 53 NOT TESTED, 31 SUPPORTED, 12 UNSUPPORTED.

## Learned researcher of ordinary training (WS5, 6)

Not run as registered: development showed no lead over a fixed rule with early stopping (ledger V6, V8). Continued by the A40 worker.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| constructed algorithms beat the best fixed rule on unseen targets | NOT TESTED | researcher_full_4 does not exist |  |
| prior experience transfers to unseen targets | NOT TESTED | researcher_full_4 does not exist |  |
| observation is needed | NOT TESTED | researcher_blind_3 does not exist |  |
| separate trials pay for themselves | NOT TESTED | researcher_notrial_3 does not exist |  |
| chosen trials beat random trials | NOT TESTED | researcher_chance_3 does not exist |  |

## Editor of researchers, I0 to I3, on real training (WS9)

Belongs to the A40 worker; its records are read by another program (fleet/verify_lineages.py).

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| descendants improve over generations | NOT TESTED | recursion_0 does not exist |  |
| evolved editor with its memory beats frozen ancestor without | NOT TESTED | recursion_0 does not exist |  |
| evolved editor beats frozen ancestor at equal memory | NOT TESTED | recursion_0 does not exist |  |

## Learned inventor of programs (WS4, 6)

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| beats random programs at equal evaluations | SUPPORTED | +0.869 [+0.820, +0.918] | 4 |
| beats greedy screening at equal validations | UNSUPPORTED | -0.703 [-0.855, -0.550] | 4 |
| failure information is needed | SUPPORTED | +0.852 [+0.812, +0.893] | 4 |
| seeing where the program fails helps | SUPPORTED | +0.324 [+0.300, +0.348] | 4 |
| needs its own failure | SUPPORTED | +0.840 [+0.791, +0.889] | 4 |

## Improvers whose discoveries are the next improver's tools (WS7, 9)

'Better tools from the same experience' means one level further per generation; on levels its ancestor reached a descendant finds the same. Only the memory changes between generations. The search (one stored computation inside another) was written by Claude and mirrors how the worlds are built: that an improver without the parts of one level cannot reach the level two above is close to certain by construction. What was tested is whether the chain of own discoveries holds over four levels.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| descendants discover what the frozen ancestor cannot | SUPPORTED | +0.938 [+0.865, +1.010] | 8 |
| improvement goes on after the first generation | SUPPORTED | +0.984 [+0.947, +1.021] | 8 |
| need their own ladder's discoveries | SUPPORTED | +0.938 [+0.888, +0.987] | 8 |
| nothing to gain without reusable parts | SUPPORTED | +0.000 [+0.000, +0.000] | 8 |
| every generation makes better tools from the same experience | SUPPORTED | +0.781 [+0.647, +0.915] | 8 |
| learners with the last tools beat all others on level 4 | SUPPORTED | +2.598 [+2.474, +2.722] | 8 |
| tools serve combinations of level 4 never practised | SUPPORTED | +2.560 [+2.379, +2.742] | 8 |

## A judge trained in one domain and used in another (real tables) (WS8)

All six seeds are examined on the same 16 held-out tables: the intervals hold for new trainings, not for new tables. 'The lessons must be true' rests on one table (datasets/quakes); without it false lessons are as good.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| practice in other domains helps before short practice on tables | SUPPORTED | +0.126 [+0.093, +0.159] | 6 |
| it is worth as much as equally long practice on tables | INCONCLUSIVE | +0.003 [-0.007, +0.014] | 6 |
| mixed practice is worth as much as practice on tables alone | UNSUPPORTED | +0.077 [+0.045, +0.109] | 6 |
| the lessons must be true | SUPPORTED | +0.050 [+0.015, +0.085] | 6 |
| the trained judge beats the best rule without practice | UNSUPPORTED | +0.002 [-0.007, +0.012] | 6 |

## Improvers that edit their own search procedure (WS6, 9)

The settings, their ranges, the permutation test among them and the way of learning from outcomes are written by Claude; the learner only chooses. New worlds: mean of 48 and 24 rows. Nearly all of the gain comes from one setting (store a discovery after one task instead of two).

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| the descendant beats its frozen ancestor on new worlds | SUPPORTED | +0.907 [+0.404, +1.409] | 8 |
| accumulating edits beats as many edits of the ancestor | INCONCLUSIVE | +0.056 [-0.035, +0.148] | 8 |
| choosing by results matters | INCONCLUSIVE | +0.221 [-0.153, +0.595] | 8 |
| learning from the outcomes of its own edits beats blind edits | INCONCLUSIVE | +0.273 [-0.032, +0.577] | 8 |
| outcomes of earlier lives predict which edits help in a new world | SUPPORTED | +0.190 [+0.070, +0.309] | 8 |
| they tell more than the places where earlier lives ended | INCONCLUSIVE | +0.145 [-0.090, +0.381] | 8 |
| outcomes of edits in earlier lives help from the first generation | INCONCLUSIVE | +0.055 [-0.122, +0.233] | 8 |
| these outcomes must be true | INCONCLUSIVE | +0.020 [-0.029, +0.068] | 8 |
| knowing the outcomes beats inheriting the last procedure | UNSUPPORTED | -0.251 [-0.411, -0.092] | 8 |
| the experienced descendant also learns unfamiliar targets better | SUPPORTED | +0.125 [+0.100, +0.149] | 8 |
| it does no harm on any unfamiliar target | SUPPORTED | +0.041 [-0.015, +0.097] | 8 |

## Does learning from its own edits pay? 24 fresh lineages (WS6, 9)

Same eight settings, written by Claude. Informed by the family above; only fresh lineages count.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| learning from their outcomes beats blind edits | NOT TESTED | outcomes_2017 does not exist |  |
| the outcomes must be true | NOT TESTED | outcomes_2017 does not exist |  |
| choosing by results matters | NOT TESTED | outcomes_2017 does not exist |  |
| accumulating beats as many edits of the ancestor | NOT TESTED | outcomes_2017 does not exist |  |
| every generation improves on the one before | NOT TESTED | outcomes_2017 does not exist |  |

## Rejecting knowledge that does not apply (WS4)

'Rejects' means costs less than 0.1 log loss: tools of the wrong memory are still taken up, less often and for little.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| a memory from another world harms the usual rule | SUPPORTED | +0.152 [+0.091, +0.214] | 8 |
| scrambled search rejects that memory without experience | SUPPORTED | +0.024 [-0.015, +0.064] | 8 |
| scrambled search still uses the right memory | SUPPORTED | +2.975 [+2.854, +3.097] | 8 |
| learned trust is lost after a move | UNSUPPORTED | -0.024 [-0.053, +0.005] | 8 |
| thresholds tuned on experience elsewhere reject it as well | SUPPORTED | +0.015 [-0.020, +0.050] | 8 |
| learned trust beats thresholds tuned on the same rehearsals | UNSUPPORTED | -0.025 [-0.073, +0.024] | 8 |

## Experiments whose value shows later (WS5)

All six networks take the safe small reading; such a learner also passes 'does not gamble' (ledger V30). In 'one head gambles' the arms also differ in who finishes the training branches.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| learned plan beats the best one-step plan | UNSUPPORTED | -0.016 [-0.026, -0.007] | 6 |
| does not gamble when the sign is missing | SUPPORTED | -0.001 [-0.003, +0.000] | 6 |
| needs complete returns | UNSUPPORTED | +0.001 [-0.002, +0.004] | 6 |
| one head for exploring and deciding gambles | SUPPORTED | +0.467 [+0.423, +0.511] | 6 |
| needs true outcomes | SUPPORTED | +0.433 [+0.215, +0.652] | 6 |

## Learned judge of new computations (WS4, 6)

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| learned judge beats tuned greedy search | NOT TESTED | building_second_all_1 does not exist |  |
| needs true outcomes | NOT TESTED | building_second_wrong_1 does not exist |  |
| needs the rows | NOT TESTED | building_second_summary_1 does not exist |  |

## Memory of discovered computations (WS7)

Every mechanism of these worlds is in the list of 80 computations that the exhaustive search tries, and all worlds share a family of 14 mechanisms (V19): the claims are about new combinations. The learner looks two steps ahead, except in 'selection and combination', where it does not; with lookahead that claim would fail at 24 rows (V25).

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| nested, better than every search without memory | UNSUPPORTED | -0.111 [-0.183, -0.039] | 12 |
| nested, as good as the exhaustive pair search with fewer computations | SUPPORTED |  | 12 |
| sums of mechanisms from few rows | UNSUPPORTED | -0.107 [-0.219, +0.006] | 12 |
| sums of mechanisms from more rows | UNSUPPORTED | -0.166 [-0.287, -0.044] | 12 |
| beats memories without the mechanisms | SUPPORTED | +2.857 [+2.751, +2.963] | 12 |
| sums need selection and combination | SUPPORTED | +0.453 [+0.347, +0.560] | 12 |
| each stored computation is needed | SUPPORTED | +1.880 [+1.711, +2.049] | 12 |
| experience accumulates | SUPPORTED | +2.039 [+1.635, +2.444] | 12 |

## Operations made by the learner itself (WS6, 7, 9)

How operations are found, pooled, merged and revised was written by Claude; the operations are the learner's.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| later levels need them | NOT TESTED | forming_pool_1001 does not exist |  |
| serve combinations never practised | NOT TESTED | forming_pool_1001 does not exist |  |
| solves more every day | NOT TESTED | forming_pool_1001 does not exist |  |
| each day opens functions the learner of the day before cannot learn | NOT TESTED | forming_pool_1001 does not exist |  |
| later experience still improves how new functions are learned | NOT TESTED | forming_pool_1001 does not exist |  |
| learns on as well as by living through everything again, five times cheaper | NOT TESTED | forming_pool_1001 does not exist |  |
| the operations matter, not only the stored quantities | NOT TESTED | forming_pool_1001 does not exist |  |
| leaves tasks alone that it cannot solve | NOT TESTED | forming_pool_1001 does not exist |  |
| no harm where nothing earlier helps | NOT TESTED | forming_pool_1001 does not exist |  |
| nothing to gain without reusable functions | NOT TESTED | forming_pool_1001 does not exist |  |
| revising old ones by later evidence helps | NOT TESTED | forming_pool_1001 does not exist |  |
| nothing is made of nothing | NOT TESTED | forming_pool_1001 does not exist |  |

## Real purchases of information (WS1, 5)

Credit rule, actions and costs were written by Claude. Interval over training seeds; a claim also needs the one over 43 sources of problems. The two plans without trials are buying three blind and stopping by the own checked loss; a better one found afterwards is 0.009 [0.004, 0.014] behind the learner (V35).

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| later returns teach it to try first | INCONCLUSIVE | +0.008 [+0.003, +0.013] | 6 seeds |
| the outcomes must be true | SUPPORTED | +0.025 [+0.018, +0.033] | 6 seeds |
| beats the two registered plans without trials | SUPPORTED | +0.015 [+0.010, +0.020] | 6 seeds |
| as good as the best fixed plan with trials | INCONCLUSIVE | -0.011 [-0.016, -0.006] | 6 seeds |
| better than the best fixed plan with trials | UNSUPPORTED | -0.011 [-0.016, -0.006] | 6 seeds |

