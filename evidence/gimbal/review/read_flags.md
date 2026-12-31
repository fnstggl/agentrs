# What the flags alone can hide

This is an examiner-only calculation on development transcripts after
purchase. Use the evidence root and the same NumPy environment as the
campaign. The optional detail file contains one row per group, task,
unknown flag family and prefix.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m gimbal.review.read_flags | cmp - gimbal/review/read_flags.json
```

## Conditional experiment

Assume the stated randomized device law, independent uniform binary
flags and independent Gaussian noise. Reveal the mode, key matrices,
calibration and any other flag family. Hide all 12 side flags f or all
12 switch flags c. Condition on the actual paid orders and noisy replies
through the deadline. Goal commands are known at the time of prediction.
For an adaptive policy with randomness independent of these parameters
given its observations, the probability of its action given the history
is the same across hypotheses. The conditional likelihood therefore
uses each noisy reading once in chronological order.

The script evaluates 4,096 models. The log likelihood up to a common
constant is minus the sum of squared residuals divided by twice the
noise variance. Normalize after subtracting the largest log likelihood.
For each fresh command the target has three possible values. An unrestricted
scalar forecast maximizes conditional Q at one of them. Between target
values every clipped triangular payoff is convex or linear, so taking
an endpoint suffices. The reader computes the posterior mass in all three
classes and sums the pointwise maxima of their weighted payoffs.

The goal pass includes every hypothesis within 40 log units of the
leader, the realized assignment and each one-flag change. Omitting the
rest gives a lower estimate of this optimum. Adding back the omitted
posterior mass gives an upper estimate. That mass is less than
4,096 exp(−40), or 1.75e−14, apart from floating-point error. The
`oracle_q` field uses the upper estimate averaged over the eight groups.
`map` averages the largest posterior mass on a full assignment.
`alias` counts groups with at least two assignments producing exactly
the same paid clean outputs as the realized assignment.

The same computation also treats each flag separately, disclosing the
other 11. A new two-hypothesis posterior is formed per flag. Its optimum
is one minus the smaller posterior mass times the mean clipped loss
between the two targets. The optional detail field `pairs` gives, in
key order, the number of clean paid differences, the alternative minus
original log likelihood, the mean loss between the fresh predictions
and this two-way optimum. `pair_q` averages the 96 problems per cell.
`undetected` counts flags for which no paid clean output changes yet at
least one fresh prediction changes. Structural aliases contribute no
such loss.

## Measurements on the three fixed schedules

| Schedule | Orders | Frame, f hidden | Clutch, f hidden | Clutch, c hidden |
|---|---:|---:|---:|---:|
| Plain | 16 | .99972 | .98303 | 1.00000 |
| Plain | 32 | 1.00000 | .99692 | 1.00000 |
| Cover | 16 | .87260 | .87852 | .87404 |
| Cover | 32 | 1.00000 | 1.00000 | 1.00000 |
| Step | 16 | .95231 | .94456 | .92407 |
| Step | 32 | 1.00000 | 1.00000 | 1.00000 |

The numbers are rounded means of the conditional expected Q optima.
The largest measured omitted mass was below 4e−17. Under Cover at 16,
47 of 96 individual side flips for each changed law preserve all clean
paid readings while changing goal predictions. For Clutch switches
the count is 39 of 96. Cover leaves only two non-opening orders with
possible noncommuting products before 16. At 32 each of those three
counts becomes zero.

Each conditional optimum bounds the expected quality of any decision
evaluated under that same posterior. Averaging over the entire stated
prior would also bound the expected quality of a less informed rule.
The components condition on overlapping evidence. Adding their losses
or taking their casewise minimum has no such justification. The finite
means here describe eight repeated groups. A realized grade can exceed a
conditional expectation. The calculation assumes independent random
draws and hides the generating seed. It excludes exploiting an enumerated
list of possible seeds, or extra information from another paired tape.
It supplies no deployable rule and no population confidence interval.
