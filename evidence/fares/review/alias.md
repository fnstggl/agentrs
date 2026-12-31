# What uncertainty remains after the paid prefix?

This retrospective calculation uses the five existing purchase archives and their existing held words. It evaluates **conditional expected quality** under a stated prior. It gives the estimator extra observations and allows it to act separately on every future journey. It does not fit anything or send results back to an investigator.

## The conditioning matters

Take one acquisition policy at a time. Assume a uniform route permutation independent of the inquiry randomness, held words and independent reply errors. Give the estimator the sign, law, and membership of the first route of the first group plus the first two of each of the other three groups in original permutation order. This disclosure was chosen for the diagnostic. It leaves 17!/(5!4!³) = 214,414,200 equally likely allocations. Each has the same number of completions to a permutation. Condition further on that buyer's first 16 orders and signed observations. Every allocation has positive likelihood. Its posterior weight is 72^h where h is the count of agreement with the observed magnitudes, since 0.9/(0.1/8) = 72. A zero is one magnitude, regardless of sign. A policy with only public evidence makes the same choices given the same reply history and random tape, so adaptive selection needs no extra allocation weight. No information from other buyers or matched devices is pooled.

The measured groups, noise tapes, and test journeys provide conditioning examples. They do not make a random sample from each of the resulting posteriors. The model assumes independent draws, **not knowledge of finite simulator seeds**. It is not a ceiling on realized grades, a full-prior average, the conditional score given public evidence alone, or an impossibility claim for the development panel. A fitted release can score higher on the realized installation. A more favorable grade after a further purchase also needs its own analysis.

## Counting and utility

The native scanner splits the 17 unassigned routes into 9 and 8 and partitions each side. There are 24,310 × 126 × 70 decompositions. Tickets of different groups never interact. For each possible group the reader precomputes its charge contributions, then compares the residual after two contributions with the other two. All 16 comparisons and all counts are exact. A separate monitor counts allocations giving the **same clean prefix** as the recorded installation. It has no effect on the posterior calculation.

For every match count keep up to 196,608 allocations in enumeration order. Extremely small contributions can be skipped. The denominator W includes all allocations. For each of the 512 independent held inputs, compute the minimum weighted sum of capped absolute errors **on the retained subset** across integer actions 0..16, granting the correct sign. Integer breakpoints suffice even if real predictions are allowed. Dropping nonnegative losses can only decrease this minimum. If L is the sum of these minima, then 1−L/(2,048 W) bounds the full conditional mean score from above. The certificate stores exact W, L and retained mass. The gap between the bound and the unrestricted conditional optimum is no greater than the omitted posterior fraction. Allowing any positive-magnitude action with the correct sign includes any possible benefit of refitting only the sign on later observations. Conditioning on the held input words never supplies their labels to a trained rule.

## Results

The columns give the mean upper bound, the mean discarded probability, and the actual fresh 32-order score of the prespecified alternative solver on each schedule. They average eight conditional cells per law. Actual scores are descriptive contrasts.

| Buyer | Issue bound | Omitted | Fresh | Extend bound | Omitted | Fresh |
|---|---:|---:|---:|---:|---:|---:|
| Plain | .85736 | .00758 | .85114 | .81482 | .00272 | .95905 |
| Pairs | .87216 | .06196 | .87958 | .82411 | .06196 | .81000 |
| Star | .86784 | .00727 | .92133 | .84646 | .00365 | .92035 |
| Active | .86631 | .00277 | .97504 | .85180 | .00335 | .98676 |
| Rival | .87760 | .00264 | .98383 | .88697 | .00012 | 1.00000 |

All 80 observed changed prefixes are distinct. Nevertheless, 74 have another disclosed-consistent allocation producing identical clean first 16 replies. For each such cell the receipt includes an explicit allocation, first differing order on the stored later sequence if any, and a two-point upper bound. Matching the errors preserves all early observations. Equal weight on the displayed pair gives score at most 1 minus the sum of the pair's capped discrepancies divided by 4,096, by the triangle inequality. The two-point bound applies only within the pair. The full mixture is treated above. After a disagreement the recorded suffix need not be the adaptive continuation of the alternative.

The reader verifies recorded responses, prefix links and score arithmetic on stored signed forecasts for the alternative solver at 16, frozen 32 and fresh 32. It uses its stored prediction bytes and eligibility, without verifying solver internals, compiler or clocks.

## Does any later information help?

For the two feedback policies the separate value calculation examines just the 17th request, committed before the 17th answer. It recomputes the retained posterior and checks its minimum losses against the first calculation. For each possible next magnitude r, multiply every weight by 1 plus 71 times the indicator that its predicted bill equals r. Compute the minimum capped loss under those updated weights for each held input, then sum over inputs and all nine possible r to obtain L17. Divide by 80 to integrate the future noise. For omitted worlds charge the entire cost of failure. This gives the lower bound

```
Q17 >= (80 * 2048 * retained_weight - L17) / (80 * 2048 * W).
```

This rule evaluates a new input by comparing predictions of the retained groupings, then choosing the action of least posterior loss. The rule never sees the input's correct bill. It requires the same disclosed memberships and is computationally unrestricted. It could ignore any later evidence through 32. Thus there is a strict information advantage in this conditional problem when the lower bound exceeds the upper bound at 16.

| Buyer and law | Q17 lower | Lower minus Q16 upper in percentage points | Positive cells |
|---|---:|---:|---:|
| Active Issue | .87016 | .385 | 8/8 |
| Active Extend | .86683 | 1.503 | 7/8 |
| Rival Issue | .88447 | .687 | 7/8 |
| Rival Extend | .91356 | 2.659 | 8/8 |

The two inconclusive cells may still benefit. Neither calculation proves a particular D01 program can realize the conditional optimum or that the observed 32-order strategy has this expected score.

## Reproduction

From the evidence root on x86-64 with POPCNT, use one CPU thread.

```
d=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export FARE_CENSUS="$d/alias_count.so"
g++ -std=c++17 -O3 -mpopcnt -shared -fPIC fares/review/alias_count.cpp -o "$FARE_CENSUS"
python -B -m unittest fares.review.test_alias
python -B -m fares.review.alias > "$d/alias.json"
python -B -m fares.review.alias_value "$d/alias.json" > "$d/alias_value.json"
```

The two receipts include environment-dependent CPU and peak memory. The first run used 116.72 CPU seconds with 149,648 KiB peak RSS, the additional information calculation 58.03 CPU seconds with 145,748 KiB peak RSS. Four unit tests cover a known split count, group additivity, clipped penalties, damaged rows and the one-question benchmark. No new observations were purchased.
