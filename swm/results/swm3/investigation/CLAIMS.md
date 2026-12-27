# Claims

Rebuilt from saved records by `experiments/swm3/handoff/claims.py`, 2026-12-27 16:32 UTC. The decision rules are in `swm2.investigation.evidence` and in the `PREREG_*.md`.

1 CONTAMINATED, 7 INCONCLUSIVE, 41 NOT TESTED, 21 SUPPORTED, 7 UNSUPPORTED.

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

Only the memory changes between generations.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| descendants discover what the frozen ancestor cannot | SUPPORTED | +0.938 [+0.865, +1.010] | 8 |
| improvement goes on after the first generation | SUPPORTED | +0.984 [+0.947, +1.021] | 8 |
| need their own ladder's discoveries | SUPPORTED | +0.938 [+0.888, +0.987] | 8 |
| nothing to gain without reusable parts | SUPPORTED | +0.000 [+0.000, +0.000] | 8 |
| every generation makes better tools from the same experience | CONTAMINATED | Contaminated: 1001: an improver looked at more candidates than the one before it |  |
| learners with the last tools beat all others on level 4 | SUPPORTED | +2.598 [+2.474, +2.722] | 8 |
| tools serve combinations of level 4 never practised | SUPPORTED | +2.560 [+2.379, +2.742] | 8 |

## A judge trained in one domain and used in another (real tables) (WS8)

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| practice in other domains helps before short practice on tables | SUPPORTED | +0.126 [+0.093, +0.159] | 6 |
| it is worth as much as equally long practice on tables | INCONCLUSIVE | +0.003 [-0.007, +0.014] | 6 |
| mixed practice is worth as much as practice on tables alone | UNSUPPORTED | +0.077 [+0.045, +0.109] | 6 |
| the lessons must be true | SUPPORTED | +0.050 [+0.015, +0.085] | 6 |
| the trained judge beats the best rule without practice | UNSUPPORTED | +0.002 [-0.007, +0.012] | 6 |

## Improvers that edit their own search procedure (WS6, 9)

The settings and their ranges are written by Claude; the learner only chooses among them.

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

## Rejecting knowledge that does not apply (WS4)

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| a memory from another world harms the usual rule | NOT TESTED | doubting_1002 does not exist |  |
| scrambled search rejects that memory without experience | NOT TESTED | doubting_1002 does not exist |  |
| scrambled search still uses the right memory | NOT TESTED | doubting_1002 does not exist |  |
| learned trust is lost after a move | NOT TESTED | doubting_1002 does not exist |  |
| thresholds tuned on experience elsewhere reject it as well | NOT TESTED | doubting_1002 does not exist |  |
| learned trust beats thresholds tuned on the same rehearsals | NOT TESTED | doubting_1002 does not exist |  |

## Experiments whose value shows later (WS5)

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| learned plan beats the best one-step plan | NOT TESTED | twins_full7_5 does not exist |  |
| does not gamble when the sign is missing | NOT TESTED | twins_noclue7_5 does not exist |  |
| needs complete returns | NOT TESTED | twins_full7_5 does not exist |  |
| one head for exploring and deciding gambles | NOT TESTED | twins_noclue7_5 does not exist |  |
| needs true outcomes | NOT TESTED | twins_full7_5 does not exist |  |

## Learned judge of new computations (WS4, 6)

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| learned judge beats tuned greedy search | NOT TESTED | building_second_all_1 does not exist |  |
| needs true outcomes | NOT TESTED | building_second_wrong_1 does not exist |  |
| needs the rows | NOT TESTED | building_second_all_1 does not exist |  |

## Memory of discovered computations (WS7)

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

