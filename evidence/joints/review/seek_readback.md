# Independent acquisition and grade readback

Run from the evidence root using the same Python and NumPy runtime as the [earlier checks](joint_check.md).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest joints.review.test_seek
for stage in choices rates grades panel
do
    python -B -m "joints.review.seek_${stage}"
done
```

Each reader prints its matching JSON receipt. The first three accept an evidence directory and an optional buyer list, for example `joints seeker`. The four checks used about four single-thread CPU minutes in total here. Their costs are separate from the measured trajectories.

## Choices and uncertainty

The menu reconstruction expands the original 432 probes, then adds 480 combinations with anchored endpoints. Keep the first occurrence of each distinct vector of clean replies. This yields 556 probes over 2,147 programs. The 21-coordinate basis separates these programs. The first bit tests shifted clamps, and each of the remaining twenty directly reads one local mask bit.

For each program the clean and observed bit counts determine an integer likelihood numerator for each of 18 calibrations. Marginalize these to compute the joint masses for the history and the history followed by each possible reply. The same structural sufficient statistics work under the four practice priors. For a clean target vector Z and noisy reply Y, let u and v be the conditional means of Z given Y=1 and Y=0. The variance reduction is p(1−p) times the mean squared difference between u and v. This gives an independent numerical check against the covariance formula. A second replay follows the binary64 operation order for commitments and 13-place ranking. Exact byte matching depends on the numeric runtime.

All 5,120 acquired replies and commitments matched. Across 20,480 own and counterfactual rankings, 11,386,880 values were checked with maximum discrepancies below 1.6e−14 for reply probability, 3.4e−15 for gain and 4e−15 for current risk. No rounded choice changed. Both mandatory purchases are included and follow their fixed order. Each cell below gives the number of changed choices through 16 and through 32 when substituting a prior on the original history before each answer. The denominators are 640 and 1,280 per row.

| Actual trajectory | Seeker | Flat | Scramble | Known |
| --- | ---: | ---: | ---: | ---: |
| Seeker | — | 372 / 798 | 286 / 584 | 160 / 396 |
| Flat | 330 / 623 | — | 299 / 590 | 349 / 689 |
| Scramble | 288 / 552 | 318 / 701 | — | 343 / 675 |
| Known | 192 / 575 | 405 / 958 | 340 / 836 | — |

These substitutions are one-step comparisons on a fixed history. No simulated continuation was scored. The terminal risk is the average marginal variance of the 21 clean coordinates. The sum of expected gains in an adaptive trajectory need not equal its realized change in risk. Aliases are counted against the true clean history only after the choices are fixed, across the full grammar. Sensor noise gives positive likelihood even to programs with a different clean history.

## Separate retrospective calibration check

The two targets here are the displayed probabilities F and H given the terminal bit is zero and one, including orientation uncertainty. A probe with clean bit A has conditional reply probability F + A(H−F). The reader computes the second moments of F and H from the same integer likelihoods. For each of the 4,800 discretionary purchases it finds the largest expected one-step reduction in mean posterior squared error of F and H among all 556 probes. No true rates or future replies enter this diagnostic. The tests use explicit branching to check both variance criteria.

On Seeker prefixes from purchases 3–16, the selected gain averaged 0.001615 against a maximum averaging 0.003748. At 17–32 the corresponding means were 0.000202 and 0.000469. Another probe exceeded the chosen gain by more than 1e−12 at 527 of 560 and 590 of 640 opportunities respectively. These are conditional calibration comparisons. They provide no estimate of quality along a different trajectory or of the attainable gain from refitting the deployed head.

## Deployments and comparison family

The original independent readers recover the observation and goal laws, interpret each stored D01 program and verify the restricted head, edits, control semantics, replay source and logged charges. Earlier scope limits apply, including the native competitor's internal search and learned numerical optimization. Clocks and memory are checked from receipts only. No new order overlapped a held word. For the four added schedules, all 6,080 graph exports and 9,120 applications passed, covering 2,334,720 held bit positions. Maximum head discrepancy was below 4.45e−16 and grade discrepancy below 3.34e−16. No budget failures were observed.

On the original 64 changed exposures at 16, uniform ranking alone changes 34 winning programs and uniform nomination alone changes seven. On the added exposures these counts are 33 and three.

Seeker improves the mean live 16-purchase grade over Flat on Mesh (0.966179 vs 0.935814) and Stop (0.926855 vs 0.911316). The conventional Challenge solver on the same Seeker histories reaches 0.970139 and 0.927896. On Seeker–Stop, ambiguity drops from eight groups with a clean alias to three. In six groups the cold 32 score increases and in two it decreases despite fewer aliases.

The panel recomputes 2,280 cells, each paired across eight groups. Arrays run in order 16, frozen 32, cold 32. The comparison receipt commits the means, paired win counts and clipped bounds on both orientations of every comparison. The family includes 69,920 method contrasts within buyer and 26,600 buyer contrasts within method. At budget 32 both frozen and cold readouts are included in both families. The 95% simultaneous radius 1.947202 yields [−1,1] on all 96,520 contrasts. This is a reused development panel.
