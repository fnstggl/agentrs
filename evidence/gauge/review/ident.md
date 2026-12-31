# Independent prospective checks on monitor inference

From the evidence root, use the project Python with one numerical thread.

```sh
python -B -m unittest gauge.review.test_ident
python -B -m gauge.review.ident | cmp - gauge/review/ident.json
```

The checks use no installation draws, goal samples, replies or learned fits.
All losses below are absolute probability errors. The results concern
expectations, so a particular panel can violate any of these averages.

## What perfect measurements could disclose

Summing over both signs of the old and new binary variables reproduces
the indicated nearest-integer updates in all 1,560 local cases, including
the memoryless convention. A change-only tick cannot increase the absolute
previous mean. The largest multiplier magnitude is 40/41. It can amplify
relative to the prediction without a report. Reset Flux followed by 35
gives zero. After 32 or 33, 35 gives −25 or +25, respectively, for either
persistence. Replacing 35 with 34 gives +10 or −10 for r=3 and zero for
r=4. Pad to eight with any legal suffix. The paired words expose
dependence on the earlier report and the special reset.

If probabilities were directly visible, the two openings identify
a and b from opposite first states ±26. Their second magnitudes 26, 30,
31 distinguish memoryless, r=3 and r=4. Then a single purchase
[1,7,9,13,17,21,25,29] identifies all predictive behavior. The second
token follows a known state ±13 or ±26. For each such state the eight
current/change and gain possibilities have distinct outputs. Every
other gain is recoverable because the current map is strictly increasing
on the four gains even after rounding. Memoryless uses the same decoding
at zero. Openings alone cannot identify any nonreference gain. Rewire
with all gains +4 is physically identical to Keep or Invert for the
matching slope. Its probability of this gain draw is 1/65,536.

Actual replies have positive likelihood under every hypothesis, even on
adaptive transcripts. There is no forced exact identification. A finite
candidate set suffices for exact Bayesian inference under any specified
mixture prior. Merge memoryless aliases by adding prior mass. There are
5 × 65,536 predictive graphs, each with six heads. The common factor
1600 per tick cancels, leaving integer likelihood factors 1600a ± 17z
or their complements. A posterior median of the probability separately
for each future tick minimizes absolute error with unconstrained output.
The required posterior-mean head on the true graph can itself miss
this decision optimum. Neither calculation proves runtime eligibility
or exhausts possible D01 algorithms. On an externally known unchanged
unit with **known calibration**, issue its literal prediction and stop.
With only purchased readings both calibration and structure remain
uncertain. This free-information control cannot be credited as paid.

## Pressure from history and report format

For uniform future tokens, signed evidence has symmetric mass at each
magnitude. Every time marginal of z is symmetric. Even granting the
entire true graph and calibration, a rule seeing only time and current
token minimizes absolute loss by updating from z=0. This is a median by
monotonicity in the previous state, including decreasing change maps.
Any rule missing just the current format, even knowing the true past,
incurs at least half the absolute separation of the two outputs.
Integer counts over all 36^24 paths give these respective losses.

For every configuration of strong gains, the memoryless error on Filter
is at least .06044 for r=3 and .08956 for r=4. Ignoring the current
format on Flux costs at least .07292 and .06918, respectively. Hence
the starting representation cannot average .95 on either. This need
for state and format does not separate the learner from a bank
containing both rules.

## Calibration uncertainty under adaptive acquisition

Give an oracle the graph and slope, then allow arbitrary states within
the reachable range after the openings, with feedback after every bit.
The reachable maxima are 26, 30 and 31 as above. Testing adjacent offsets
with equal prior reduces to success probabilities p and p+.1. Randomly
choosing the extremes of the state range and hiding which one generates
any intermediate experiment. Thus adaptive visible extreme choices
are at least as informative. The optimal binary testing risk is concave
in the prior as an infimum of affine functions. Starting at min(t,1−t)
for prior t on the larger offset, take a backward expectation over the
two possible replies and minimize over the two extremes. Linear
interpolation on the 32,768-cell grid and rounding down to 2^−32
preserve lower bounds. The first 16 fixed bits are then integrated in
reverse order. All products fit signed int64 since K × 1600 × S < 2^63.
The other adjacent pair has the same bound by symmetry of the openings.

Integrate threshold-decision error over each interval of length .1
between consecutive candidate probabilities. On each, drop the third
hypothesis. This gives an MAE floor of 2 × .1 × (2/3) times the
equal-prior binary risk. At 16/32 it exceeds .00884/.00220 for
memoryless, .00597/.00106 for r=3 and .00516/.00080 for r=4. Average
over fresh independent offset and noise draws. Do not add these to
the other bounds without a joint argument.

## A controlled late comparison

Consider an equally likely pair, all gains +4 or the first four −4
and the rest +4, fixing mechanism, r, a=.5 and b=.34. Alternate all-32
and all-33 words through order 24. For orders 25 to 32 alternate all-0
and all-1 words. This deliberately postpones the distinction. Earlier
choices have identical reply laws, and can share their entire randomness.

On a uniform future tick let (i,j) be the two true states. For any
frozen scalar response and even two arbitrary fresh affine readouts,
eliminate the scalar using the readout with larger absolute slope.
The errors then have sum at least (17/1600) |j−c i−d| for some
|c|≤1, including the two-constant case. The pair distribution is
exchangeable by switching the four affected signs and centrally
symmetric by reversing current-evidence signs. Therefore either
elimination direction gives the same bound and d=0 minimizes the
expectation. Use a weighted median of j/i with masses proportional
to |i|, restricted to [−1,1]. Integer joint-state propagation gives
the following pair-average loss floors for any such frozen program.

|Mechanism|r=3|r=4|
|---|---:|---:|
|Filter|.11780|.11076|
|Flux|.09197|.07857|

A fresh pair-aware rival compares the sign of the display contrast on
the references with that for connector zero, selecting the second
graph on disagreement. Take a one for light on positive tokens or
dark on negative tokens. The mean distance from .5 is at least
δ=.34×26/32. Hoeffding bounds error by exp(−128δ²)+exp(−384δ²).
For the true graph, each incorrect head of likelihood L has posterior
weight at most 0.5 × √(L/Ltrue). Its expectation is bounded by half the product of
the per-bit Bhattacharyya coefficients. Sum these bounds times
|Δa|+max|z| |Δb|/32 and add the graph error probability. This gives
MAE below .00990 and .00867 for r=3 and 4 using the required fitted head.
The fresh rival requires this two-candidate promise. The obstruction
is conditional on the late design and says nothing about buyers
testing the four affected connectors sooner.
