# Noisy queue identification and forecast limits

These are calculations on the mathematical prior and independent synthetic histories. A solver sees one installation's stream. No study or reserved layouts enter the checks. The bounds concern population means at each separate deadline. A 16-order comparison here uses those 16 orders alone, excluding a later bit of sign information.

## Observable assignments

Write β_j = h g_j. Then β_0 is zero, β_1 is either −2 or 2, and the remaining twelve β_j are independent uniform elements of {−2,−1,1,2}, independent of β_1. The choice of coordinates does not discard the orientation. The sign of β_1 recovers it.

Given the rule and a recorded prefix, replay the queue with signed **type identifiers**. Push on every acceptance, including a zero. On denial either retain or remove the newest. Each predicted signed level is a known linear form in β, with coefficients equal to the request direction times sums of the stored directions weighted 2,1,1. A binary outcome y contributes likelihood factor 10 + y times this level, divided by 20. The current response only updates later rows. Treating feedback as an independent label on a precomputed queue would give the wrong likelihood.

The first request separates the structural models from the 28 memoryless behaviors in distribution. After accepting type j, two positive directions expose β_j via probability .5 + β_j/10 at tick two. The same choices with j = 1 and a denial at tick two expose the rule at tick three. Hold retains the nonzero level and Undo has zero. These lengths are necessary because a gain cannot influence its own insertion and removing an empty load changes nothing. All 4 × 4¹² structural behaviors differ in distribution. Every conditional probability lies in [.1,.9], so even adaptive finite experiments leave positive posterior mass on every model of positive prior mass. Exact recovery cannot be guaranteed.

## Exact same-type calculation

Repeat uses the mandatory openings followed by types 1 through 13 cyclically, one all-positive order per type. Grant the correct rule and orientation. For each unknown type enumerate the 4,096 outcome paths, updating occupancy and multiplying the four integer likelihoods. Independent resets give products of per-type factors. Maximum posterior mass optimizes exact recovery, and medians optimize absolute error. Through 16 the twelve unknown types appear once each. Through 32 three appear three times and nine appear twice.

| Rule and orders | All gains correct | Mean absolute error per unknown |
|---|---:|---:|
| Hold 16 | .011370 | .383415 |
| Hold 32 | .092795 | .202343 |
| Undo 16 | .001151 | .625232 |
| Undo 32 | .012445 | .378989 |

The native census checks every 12-direction pattern for a single previously unmeasured type. Negating all directions preserves the likelihood. Fix the first direction positive, then encode a negative direction as a one in descending bit order. Under either rule the unique optimizing codes are 0 and 1 for both exact and absolute error. Thus all-positive is optimal up to flipping the last direction and global reversal for this one-order criterion. This leaves adaptive multi-order acquisition and mixed types open.

## Uniform information

For uniform discretionary tokens, a fixed type lands and is accepted with conditional probability 1/28 on each tick, after averaging its random direction. If it never lands accepted during the first eleven ticks of any order, no load from it can affect a report. Its posterior stays uniform. This event has probability (27/28)^(11m) with m free orders.

For a stronger information bound, condition on the population counts n_i of the fourteen effective gains. At signal z before multiplying by the current direction, denial has mass 280/560. Insertion of load i has mass [n_i(10+z)+n_(−i)(10−z)]/560. Apply these transitions to triples of signed loads and average over the exact population multiplicities. At each tick the information about the twelve unknowns is bounded by the expected divergence to a fair bit, 1 minus the binary entropy of .5+z/20, in bits. This is valid conditional on previous feedback since the fair reference is fixed. The sum over a free order is at most 1.009317 bits for Hold and .640773 bits for Undo.

If total information is bounded by I, Fano gives all-gain success at most (I+1)/24. For any λ>0 the conditional entropy of one gain is at most λ times its conditional absolute error plus log₂(1+2^(−λ)+2^(−2λ)+2^(−3λ)). Compare to the normalized weights 2^(−λ times distance to the median). The normalizer is largest for a median ±1, and an optimal median may always be chosen from the support. Sum over coordinates, use at least 24−I bits of joint posterior entropy and maximize the lower bound over λ on a .01 grid. At 16 the resulting absolute-error lower bounds are .21734 Hold and .43268 Undo. At 32 this calculation is weak. These are assignment bounds only.

## Expected fresh forecast quality

Grant the rule and orientation. At each tick, enumerate the conditional distribution of the upcoming level after all available earlier responses. A weighted median is optimal for quality. The largest level mass separately optimizes exact-level accuracy. Both calculations permit unrestricted computation.

* Repeat has a factorized paid posterior. For each fresh prefix attach the four values of a type to the joint distribution at its first use, multiply observed likelihoods and sum out a type after its last use **within that prefix**. This exactly marginalizes all assignments, up to floating-point arithmetic. The comparison called online gain is relative to keeping the paid beliefs fixed while still applying the observed queue updates. It compares medians of aggregate levels.
* Uniform additionally grants all gains outside the current nonzero coefficients, leaving at most three unknowns per forecast. Recompute each likelihood for the remaining alternatives, including all prior fresh feedback. Grants are separate per tick and never retained. This gives an optimistic ceiling for that schedule.

| Schedule | Rule | Orders | Quality | Simultaneous 95% interval | Level accuracy | Online gain |
|---|---|---:|---:|---:|---:|---:|
| Repeat | Hold | 16 | .94783 | .94689–.94878 | .54809 | .00240 |
| Repeat | Undo | 16 | .94775 | .94662–.94888 | .65535 | .00258 |
| Repeat | Hold | 32 | .96961 | .96872–.97049 | .70462 | .00093 |
| Repeat | Undo | 32 | .96667 | .96571–.96763 | .73678 | .00096 |
| Uniform | Hold | 16 | .91744 | .91634–.91854 | .42002 | — |
| Uniform | Undo | 16 | .93492 | .93370–.93613 | .60874 | — |
| Uniform | Hold | 32 | .94207 | .94109–.94306 | .51265 | — |
| Uniform | Undo | 32 | .95239 | .95130–.95347 | .66343 | — |

There are 16,384 independent synthetic histories with one fresh 24-request word each. Rules, schedules and deadlines share draws within a history. Each full purchase sequence costs 448 moves. The JSON has two-sided empirical Bernstein bounds for 28 means. The radius uses sample variance v, sample size n and range R, giving sqrt(2v log(2240)/n) + 7R log(2240)/(3(n−1)). The range is .5 for conditional optimal quality because zero is available, and one for level accuracy and gain.

At 16, even the favorable Repeat calculation falls just below .95. At 32 the calculation leaves substantial room for strong conventional results despite low exact assignment success. None of these observations bounds every adaptive design. No deployment feasibility, timing or actual-panel performance is inferred. The forecast arithmetic uses double precision and median ties can be numerically sensitive. The tests compare it to integer likelihoods for all assignments on a reduced fixture and change current and later responses.

## Replay

From the evidence root, run on one CPU. The two calculations together take about two minutes. Floating results may vary slightly across machines.

```sh
g++ -std=c++17 -O3 backlog/review/directions.cpp -o /tmp/backlog_directions
g++ -std=c++17 -O3 -fPIC -shared -ffp-contract=off backlog/review/local_queue.cpp -o /tmp/backlog_queue.so
QUEUE_LIB=/tmp/backlog_queue.so python -B -m unittest backlog.review.test_queue_math
python -B -m backlog.review.queue_info /tmp/backlog_directions | cmp - backlog/review/queue_info.json
python -B -m backlog.review.queue_risk /tmp/backlog_queue.so | cmp - backlog/review/queue_risk.json
```
