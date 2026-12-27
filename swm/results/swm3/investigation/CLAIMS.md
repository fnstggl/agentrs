# Claims

Rebuilt from saved records by `experiments/swm3/handoff/claims.py`, 2026-12-27 09:17 UTC. The decision rules are in `swm2.investigation.evidence` and in the `PREREG_*.md`.

38 NOT TESTED, 2 SUPPORTED, 1 UNSUPPORTED.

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
| beats random programs at equal evaluations | NOT TESTED | inventor_random_4 does not exist |  |
| beats greedy screening at equal validations | UNSUPPORTED | -0.703 [-0.855, -0.550] | 4 |
| failure information is needed | SUPPORTED | +0.852 [+0.812, +0.893] | 4 |
| seeing where the program fails helps | SUPPORTED | +0.324 [+0.300, +0.348] | 4 |
| needs its own failure | NOT TESTED | inventor_shuffled_4 does not exist |  |

## Improvers whose discoveries are the next improver's tools (WS7, 9)

Only the memory changes between generations.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| descendants discover what the frozen ancestor cannot | NOT TESTED | climbing_1001 does not exist |  |
| improvement goes on after the first generation | NOT TESTED | climbing_1001 does not exist |  |
| need their own ladder's discoveries | NOT TESTED | climbing_1001 does not exist |  |
| nothing to gain without reusable parts | NOT TESTED | climbing_1001 does not exist |  |
| every generation makes better tools from the same experience | NOT TESTED | climbing_1001 does not exist |  |
| learners with the last tools beat all others on levels 3 and 4 | NOT TESTED | climbing_1001 does not exist |  |
| tools serve combinations never practised | NOT TESTED | climbing_1001 does not exist |  |

## Rejecting knowledge that does not apply (WS4)

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| a memory from another world harms the usual rule | NOT TESTED | doubting_1001 does not exist |  |
| scrambled search rejects that memory without experience | NOT TESTED | doubting_1001 does not exist |  |
| scrambled search still uses the right memory | NOT TESTED | doubting_1001 does not exist |  |
| learned trust is lost after a move | NOT TESTED | doubting_1001 does not exist |  |
| learned trust beats thresholds tuned on the same rehearsals | NOT TESTED | doubting_1001 does not exist |  |

## Experiments whose value shows later (WS5)

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| learned plan beats the best one-step plan | NOT TESTED | twins_full7_2 does not exist |  |
| does not gamble when the sign is missing | NOT TESTED | twins_noclue7_1 does not exist |  |
| needs complete returns | NOT TESTED | twins_full7_2 does not exist |  |
| one head for exploring and deciding gambles | NOT TESTED | twins_noclue7_1 does not exist |  |
| needs true outcomes | NOT TESTED | twins_full7_2 does not exist |  |

## Learned judge of new computations (WS4, 6)

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| learned judge beats tuned greedy search | NOT TESTED | building_second_all_1 does not exist |  |
| needs true outcomes | NOT TESTED | building_second_wrong_1 does not exist |  |
| needs the rows | NOT TESTED | building_second_summary_1 does not exist |  |

## Memory of discovered computations (WS7)

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| nested, better than every search without memory | NOT TESTED | remembering_1001 does not exist |  |
| nested, as good as the exhaustive pair search with fewer computations | NOT TESTED | remembering_1001 does not exist |  |
| sums of mechanisms from few rows | NOT TESTED | remembering_1001 does not exist |  |
| sums of mechanisms from more rows | NOT TESTED | remembering_1001 does not exist |  |
| beats memories without the mechanisms | NOT TESTED | remembering_1001 does not exist |  |
| sums need selection and combination | NOT TESTED | remembering_1001 does not exist |  |
| each stored computation is needed | NOT TESTED | remembering_1001 does not exist |  |
| experience accumulates | NOT TESTED | remembering_1001 does not exist |  |

