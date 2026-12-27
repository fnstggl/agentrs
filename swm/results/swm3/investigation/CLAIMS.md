# Claims

Rebuilt from saved records by `experiments/swm3/handoff/claims.py`, 2026-12-27 13:55 UTC. The decision rules are in `swm2.investigation.evidence` and in the `PREREG_*.md`.

58 NOT TESTED, 9 SUPPORTED, 4 UNSUPPORTED.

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
| descendants discover what the frozen ancestor cannot | NOT TESTED | climbing_1006 does not exist |  |
| improvement goes on after the first generation | NOT TESTED | climbing_1006 does not exist |  |
| need their own ladder's discoveries | NOT TESTED | climbing_1006 does not exist |  |
| nothing to gain without reusable parts | NOT TESTED | climbing_1006 does not exist |  |
| every generation makes better tools from the same experience | NOT TESTED | climbing_1006 does not exist |  |
| learners with the last tools beat all others on level 4 | NOT TESTED | climbing_1006 does not exist |  |
| tools serve combinations of level 4 never practised | NOT TESTED | climbing_1006 does not exist |  |

## A judge trained in one domain and used in another (real tables) (WS8)

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| practice in other domains helps before short practice on tables | NOT TESTED | crossing_run_4 does not exist |  |
| it is worth as much as equally long practice on tables | NOT TESTED | crossing_run_4 does not exist |  |
| mixed practice is worth as much as practice on tables alone | NOT TESTED | crossing_run_4 does not exist |  |
| the lessons must be true | NOT TESTED | crossing_run_4 does not exist |  |
| the trained judge beats the best rule without practice | NOT TESTED | crossing_run_4 does not exist |  |

## Improvers that edit their own search procedure (WS6, 9)

The settings and their ranges are written by Claude; the learner only chooses among them.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| the descendant beats its frozen ancestor on new worlds | NOT TESTED | procedures_1005 does not exist |  |
| accumulating edits beats as many edits of the ancestor | NOT TESTED | procedures_1005 does not exist |  |
| choosing by results matters | NOT TESTED | procedures_1005 does not exist |  |
| learning from the outcomes of its own edits beats blind edits | NOT TESTED | procedures_1005 does not exist |  |
| outcomes of earlier lives predict which edits help in a new world | NOT TESTED | procedures_1005 does not exist |  |
| they tell more than the places where earlier lives ended | NOT TESTED | procedures_1005 does not exist |  |
| outcomes of edits in earlier lives help from the first generation | NOT TESTED | procedures_1005 does not exist |  |
| these outcomes must be true | NOT TESTED | procedures_1005 does not exist |  |
| knowing the outcomes beats inheriting the last procedure | NOT TESTED | procedures_1005 does not exist |  |
| the experienced descendant also learns unfamiliar targets better | NOT TESTED | procedures_1005 does not exist |  |
| it does no harm on any unfamiliar target | NOT TESTED | procedures_1005 does not exist |  |

## Rejecting knowledge that does not apply (WS4)

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| a memory from another world harms the usual rule | NOT TESTED | doubting_1001 does not exist |  |
| scrambled search rejects that memory without experience | NOT TESTED | doubting_1001 does not exist |  |
| scrambled search still uses the right memory | NOT TESTED | doubting_1001 does not exist |  |
| learned trust is lost after a move | NOT TESTED | doubting_1001 does not exist |  |
| thresholds tuned on experience elsewhere reject it as well | NOT TESTED | doubting_1001 does not exist |  |
| learned trust beats thresholds tuned on the same rehearsals | NOT TESTED | doubting_1001 does not exist |  |

## Experiments whose value shows later (WS5)

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| learned plan beats the best one-step plan | NOT TESTED | twins_full7_3 does not exist |  |
| does not gamble when the sign is missing | NOT TESTED | twins_noclue7_3 does not exist |  |
| needs complete returns | NOT TESTED | twins_full7_3 does not exist |  |
| one head for exploring and deciding gambles | NOT TESTED | twins_noclue7_3 does not exist |  |
| needs true outcomes | NOT TESTED | twins_full7_3 does not exist |  |

## Learned judge of new computations (WS4, 6)

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| learned judge beats tuned greedy search | NOT TESTED | building_second_all_1 does not exist |  |
| needs true outcomes | NOT TESTED | building_second_all_1 does not exist |  |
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

