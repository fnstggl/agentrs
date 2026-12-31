# Practice evidence and repeated-update readback

Run from the evidence directory on one CPU. The reader imports NumPy and the standard library. It requires the eight public practice and trained archives and no local weights.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest assortment.review.test_read_distribution
python -B -m assortment.review.read_distribution | cmp - assortment/review/read_distribution.json
```

## Information flow

An independent generator draws a fresh ranking for each of four voters and uses item-wise priorities to select natural tops. Retention is a membership test on the earlier chosen item. Only the public menus and displayed tally bytes survive into the replay. These are checked against every stored order. Recover the rotation from the first answer and the law from the two different forced starts followed by the full menu. Resolve the 512 independently sampled candidates using a factorial representation of the permutation index. Repeats in the draw remain in the mixture.

Of 24 purchased orders, four separate the law and code, twelve condition the mixture and eight supply the scored future feedback. A candidate's natural responses to the future offers may enter the comparison with the forecast. Neither the new tallies nor the actual voter identities enter the repeated update that forms candidate weights. Changing the future answers leaves contemporaneous predictions unchanged in the test. The exchanged control shifts all eight target histograms together by one installation. Inputs, rankings, initial parameters and paid tape are unchanged between treatments. Equal tallies can still occur by chance. The receipt counts them as well as shifts between different laws. Validation uses the original unshifted feedback for both treatments.

## Derivative and checks

The readback computes four successive normalized mixtures using the shared hidden layer, the residual message, the fixed quarter-log-ratio correction and the sum of selected messages divided by the square root of twelve. A second, loop-based implementation on a small fixture directly computes the forecasts and central differences. The loss is mean squared Euclidean error of eight-bin proportions per order. The objective includes the full path through all four iterations.

For mixture probabilities p and incoming derivatives v, the logit derivative is p times (v minus the p-weighted mean of v). Reverse the additive updates retaining that logit gradient, sum the paths entering each selected message, and add any derivative through the following step's message input. The ratio derivative with respect to a current bin mass z is −1/(z+.02). The initial mass is fixed by a uniform distribution, so its feature sends no gradient into the learned parameters. The replay also probes directional derivatives before the first and final update of each trajectory.

Each checkpoint hash is reconstructed from the regenerated paired Adam states, recorded clocks, logs, validation losses and preceding digest. States never leave memory. Exact float64 matches use the same numerical libraries and accumulation order where relevant. A separate test interrupts and restores an update sequence. The checks establish data consistency and chronology of this computation. They do not authenticate clocks, prove process isolation or test six-voter deployment.

The recorded total includes a single setup and all chunk measurements. If a history restarts, setup is recomputed before reading its first stored checkpoint. This repeat setup and outer checkpoint I/O fall outside the stored sum. The receipt sums the archived meters only.

## Observed replay

The 215.7 CPU-second replay matched 80,000 training and 800 validation installations, 1,939,200 orders and 9,696,000 moves. Of the training installations 39,860 were Sticky. Cyclic exchange changed the source law for 39,930 of 80,000 examples. There were 2,580 identical target histograms among 640,000 shifted order comparisons.

Both treatments matched all 8,000 update records including prediction, gradient and parameter digests, all validation losses, and the 96-checkpoint chain through its final digests. The maximum directional derivative discrepancy was 9.55 × 10⁻¹² over 32 checks. Four synthetic tests passed.

| Prior training examples per history | Real loss | Exchanged loss |
|---:|---:|---:|
| 0 | .071906 | .071906 |
| 100 | .066888 | .081423 |
| 1,000 | .055889 | .173328 |
| 10,000 | .055348 | .162613 |

The fixed damped log-ratio rule with all learned coefficients set to zero averaged .072349. The learned reduction on this four-consumer practice objective can coexist with worse choices of six-consumer programs.
