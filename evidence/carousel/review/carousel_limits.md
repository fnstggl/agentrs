# What can a moving four-site counter identify?

## Calibration and memory

The two blank orders have true readings 2 and 1. The first already identifies the display offset modulo seven. After one isolated nonzero tick, let xₑ be signed clockwise flow across the edge from e−1 to e. The four-site count at p minus its initial count equals xₚ−xₚ₊₄. Each edge initially touches at most one mover, with x₁₂ = 0 across the empty gap. Following edges by +4 modulo 13 recovers all flows using twelve choices of p. The shift of the mover at site i is xᵢ+xᵢ₊₁. Hence a complete one-tick profile identifies every Direct and Dwell motion binding and the effective Yield displacement.

One example uses [+1,−1,0,0,0,0] on a command x. Direct and Dwell put two movers at 1. Yield cancels both moves. The Dwell prefixes [0,x] and [x,0] finish at the same six locations with opposite holds on the colliding pair. Append x. The counter at 1 reads 3 and 2. Pad the histories on the left with zeros. This requires a history distinction even with all six current positions. Among the 729 possible columns 352 collide immediately. For every such column two successive pulses separate Direct and Dwell somewhere on the ring. Independent columns give probability .990108 of at least one immediate collision.

## Calibration budgets

The finite decision calculation splits the still-possible distinct signatures by each legal probe. It accepts a depth exactly when a probe leaves every branch solvable at one smaller depth. It excludes constant tests and branches too large for the remaining maximum alphabet, and memoizes equivalent subproblems. The minimum worst-case number of calibrated one-tick probes on a known column is 12 for Direct or Dwell and 10 for the 377 effective Yield classes. Here the command is specified and its response is unknown. Allowing up to five repetitions of the same command reduces the Direct worst case to six. Idle ticks do not affect Direct. In this restricted design a worst-case adversary can maintain each independent column's hard branch, so 30 discretionary probes cannot guarantee complete Direct recovery. Under Yield, even the complete five-repeat data separate just 577 signatures.

A known Direct or Dwell table has 3^42 equally likely possibilities. Distinct isolated responses remain distinguishable on longer jobs by padding with zeros. At 16 any adaptive decision tree has at most 7^14 leaves, giving probability at most 6.20 × 10⁻⁹ of perfect recovery of the response function. For Yield the script sums the heaviest 7^14 masses of effective one-tick tables, giving at most .000923. This upper bound grants success on every hidden table with the same effective one-tick columns. With all 30 discretionary readings confined to one isolated nonzero tick, each has at most three possible outcomes, since each boundary has at most one crossing. The analogous bounds are .00000189 and .03257.

For 32 fixed orders even Direct encounters a stronger obstruction. Enumerate positive multiplicity partitions of up to five command uses. Conditional on a fixed probe, the six hit indicators are independent. Convolution gives the count entropy. All but ten repetition and position pairs per command carry at most 2.205818 bits. The exceptions carry at most 2.230066 each, and a second exception for that command contributes at most 2.151654 conditional bits. The chain rule therefore bounds any fixed design by 66.344276 bits, below the 66.568425 bits required. This calculation allows mixed commands. It does not apply after choosing probes from earlier responses.

## Exact long-job ambiguity

* There are 13 one-command Yield columns whose nonzero shifts consist of disjoint opposed neighboring pairs. Any of the 13⁷ combinations leaves every mover stationary forever.
* Set every nonzero command to [−1,−1,−1,+1,+1,+1]. All three rules agree on every legal five-tick request. Opposite-moving groups first collide on the eighth active tick as twice eight is 3 modulo 13. A counter at 1 distinguishes Direct and Yield at eight uninterrupted pulses, and Direct and Dwell at nine.
* Within Yield itself, compare [−1,−1,0,0,0,1] and [−1,−1,1,−1,0,1] on every nonzero command. All positions as multisets agree for every word through length six. Seven active pulses give counts 1 and 0 at p=0.

Each indistinguishable pair has the same transcript under any adaptive legal buyer when offsets agree. The receipt integrates the exact disagreement over the two goal lengths by enumerating idle/active patterns with multiplicities and all sensors. For an equal prior on the named alternatives, even an unrestricted predictor loses half the disagreement. The resulting accuracy ceilings are .88284 for Direct versus Yield, .91508 for Direct versus Dwell and .93350 for the two Yield tables. These are sparse counterexamples. None of the exact-recovery limits is a typical mean accuracy bound under the full prior.

## Reproduce

Only finite synthetic calculations are used, with no external records. The receipt took about 11.3 CPU seconds for the mathematical census. This is separate from the five-second decision budget. From the evidence root run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest carousel.review.test_carousel_limits
python -B -m carousel.review.carousel_limits | cmp - carousel/review/carousel_limits.json
```
