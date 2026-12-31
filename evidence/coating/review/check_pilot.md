# Independent audit of the paired coating diagnostics

Run from the evidence directory. The coating checks use the standard library. The separate [width adapter](check_width_tape.md) uses NumPy.

```
python -B -m unittest coating.review.test_check_meter coating.review.test_check_pilot
python -B -m coating.review.check_pilot | cmp - coating/review/check_pilot.json
python -B -m coating.review.check_pilot --isolated | cmp - coating/review/check_isolated.json
python -B -m coating.review.check_summary | cmp - coating/review/check_summary.json
```

The two archives are separate. As described in [the isolation note](../isolation.md), 71500 through 71507 passed a generation key into the randomization path. Those results are an exposed fault record. The 71600 through 71607 comparison uses a fixed public tape of 5791 for purchasing. Source inspection finds the independent fit input 990447001 plus the cap and copies of just the paid words and values. The audit regenerates the acquisition tape and checks the visible model evidence. It does not replay native random search, authenticate execution order or enforce a process boundary around the Python callable.

## Replay

Verify the compressed chunks, full archive digest, expected member set, grouping, record signatures and costs. For every prefix independently invert the integer rounding interval by a ceiling, enumerate scale and baseline combinations and check the implied profile filters, repeated-token bounds, logged calls and work. For each retained forecast model recompute its integer squared loss and every signed forecast. Enumerate all 128 offers again. Rank them by the sum of squared differences over unordered predictor pairs with original order breaking ties. Compare menu and full prediction digests, selected readings, logged choices and actual purchases. For the pair buyer check the first 29 of 33 nonzero displacement orbits and the reply-dependent line length. The uniform and active first lines also reproduce. Regenerate every purchased outcome and independent or walk goal from the separate bit-set host.

For each locked and reopened model reconstruct its canonical program, verify byte length and digest and evaluate its full trajectory against the independent recurrence. Reuse identical bytes only within one case. Fit the intercept and slope from scratch by rational arithmetic on the corresponding public prefix. Compare to the recorded coefficients with absolute tolerance 10⁻⁹ and relative tolerance 10⁻¹². Compare ranks, signed integer prediction digests, paid grades and fresh grades exactly. Compare both deadlines against the same 16-purchase artifact for a frozen fit. The summary reader independently recomputes both reports including translated and reflected matches, billed work, grouped contrasts and simultaneous intervals. Received times and peak memory are summed or maximized from records.

Both panels reproduced exactly in about 32 CPU seconds each. Each contains 3,840 purchases, 240 adaptive batches, 240 selected loss records, 1,920 artifact declarations and 2,880 head fits. The original and fresh panels gave 91,520 and 98,688 checked forecasts respectively. All 144 control batches per panel had zero dispersion across the entire menu. Every fitted design had rank two. Both reports matched byte for byte.

## Fixed public tape panel

The table gives acceptable counts out of 1,024 for the pooled local fit. The middle column applies the fresh 32-purchase head to the 16-purchase artifact.

| Buyer | Law | 16 | Frozen at 32 | Reopened at 32 |
|---|---|---:|---:|---:|
| Uniform | Single | 292 | 290 | 298 |
| Uniform | Double | 152 | 134 | 136 |
| Pair | Single | 317 | 188 | 279 |
| Pair | Double | 186 | 173 | 259 |
| Active | Single | 300 | 232 | 298 |
| Active | Double | 143 | 130 | 229 |

Of 96 changed selections across both caps, eight matched all integer targets and none matched the true translated stamp. The correct stamp would have yielded all 1,024 acceptable decisions at the frozen 32 assessment for each changed law and buyer. The pooled controls always had the correct count function. Pair acquisition for Offset still yielded only 606 acceptable decisions at 32, including at least one group with zero. This is a calibration failure despite full rank. The [separate control calculation](check_meter.md) shows the dependence on the calibration lines. The 315 paired contrasts over eight groups have a simultaneous half-width of 153.63 percentage points, which supplies no positive margin. All reported comparisons are conditional on this development design and its tape.

## Limits

The reader recomputes every recorded winning loss and shortlist loss. It checks control priority, the fixed candidate, selected model legality and the implied lower bounds on visible rival costs across compatible profiles. Nonwinning rival assignments do not all retain their selected profile or own objective value. Unrecorded rejected proposals, exact ordering beyond the retained list, acceptance decisions, full optimizer commitments except when only cheap controls exist, and optimality of the search remain outside this replay. The tests mutate a menu, forecasts, choices, a loss, rational coefficients, predictions, ranks and grades. The timings are recorded accounting only. No additional meter calls were sent to a buyer.
