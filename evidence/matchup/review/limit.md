# Conditional decision limit for active comparisons

Use only each recipient's active purchased prefix and the marginal prior
conditioned on change. Start with equal probability on simultaneous and
handoff families. No family indicator, other twin's measurements, generator
alias, sampled true graph, reference labels or held scores enter prediction.
Both caps exclude the original score on every changed path.

A policy that depends on past responses and exogenous random choices assigns
the same action likelihood to every graph compatible with those responses.
This factor cancels when conditioning on the adaptive transcript. Thus with
D consistent simultaneous graphs and H consistent handoff graphs, the family
weights are 160D and H. A handoff graph includes one of 20 choices of delayed
positions and one of eight orientations. This marginal calculation would
change if both twins could be pooled, if actions used hidden state, or if
inference used the finite generator keys as a lookup table.

The reader uses the public exact-count sampler in a temporary directory,
checks its counts against the records and verifies every sampled graph
on all purchased comparisons. The count algorithm is a dependency. This
check independently calculates future predictions and information limits.
Each case and cap uses N = 32,768 independent with-replacement posterior
draws and M = 32,768 new independent uniform ten-shift pairs. Fixed separate
streams are keyed by the paid transcript. Comparisons use identical samples
across candidate decisions within a case and cap.

## Why the bound applies

For a future question x let p(x) be the conditional probability of an A win.
The smallest possible expected disagreement, even with arbitrary prediction
code, is the question average of min(p,1−p). This follows by choosing the
more likely response separately for every question. Randomization cannot
improve it. A legal graph may incur more error. Its best attainable risk
is bracketed below by this unrestricted bound and above by the lowest risk
among the six archived conventional proposals. Choosing the lowest risk
after comparing them is a diagnostic, not an additional deployment.

Estimate p by the fraction of posterior votes for A. Concavity makes the
empirical minority fraction downward biased in expectation. Its bias is at
most the mean absolute frequency error, at most 1/(2√N) by binomial variance.
For each case changing one sampled graph can move this statistic by at most
1/N, changing one question by at most 1/(2M). The sum of squared bounded
differences is therefore C = 1/N + 1/(4M). The NM votes are dependent.

Use the two-sided bounded-difference radius
`sqrt(C log(2 × 384 / 0.05) / (2k))` for a mean over k independent simulation
blocks. Add the bias allowance to the upper endpoint. The lower endpoint
is a conditional error floor for every predictor using the prefix alone.
A fixed candidate has no simulation bias and uses C = 1/N + 1/M. The
minimum over six estimated candidate errors has this same sensitivity
and downward bias at most `sqrt(C log(6)/2)` by the bounded-difference
moment bound for the maximum of six centered errors.

The pairwise mismatch estimate uses the fraction of disagreeing ordered
distinct sampled indices. It is unbiased under sampling with replacement,
with sensitivity sum `4/N + (N/(2N−2))²/M`. For within-block differences
use the sum of sensitivities of both statistics for each random variable,
then square. For independent simulation blocks at different caps, add
their squared sensitivities. The two empirical minority biases in a
difference can shift its expectation in either direction by at most
1/(2√N). These calculations presume independent ideal random draws for
the seeded generators. The simultaneous allocation covers at most 384
intervals including each individual cap, risk, group mean and contrast.
It covers Monte Carlo randomness only.

## Fixed transcript results

The entries in brackets are simultaneous 95% simulation ranges. For the
six-rule minimum the upper endpoint also uses the tightest upper endpoint
among individual candidates. All figures below are error percentages.

| Quantity | 16 paid comparisons | 32 paid comparisons |
| --- | ---: | ---: |
| Unrestricted Bayes error | 13.98 [13.64, 14.59] | 11.47 [11.13, 12.08] |
| Pairwise posterior mismatch | 19.55 [18.93, 20.18] | 16.06 [15.44, 16.69] |
| Archived inverse | 15.79 [15.36, 16.22] | 13.39 [12.96, 13.82] |
| Best of six per case | 15.63 [15.20, 16.22] | 13.30 [12.87, 13.82] |

At 16 the posterior accuracy ceiling for any rule using only the paid
prefix has an upper bound of approximately 86.36% on average at the stated simulation
confidence. The inverse has the lowest mean error among the six named
methods. Its gap to the unrestricted bound is 1.82 percentage points
[0.86, 2.50]. A single admissible graph need not realize that gap.

At 32, conditioning on the actual continuations, the archived frozen
inverse has mean error 14.53%. Its paired error exceeds the rebuilt
inverse by 1.14 points [0.29, 2.00]. Subtracting the 32-evidence inverse
error from the 16-evidence Bayes limit gives 0.59 points [0.04, 1.41].
This last contrast compares **different conditioning sets**. It does
not show that every possible frozen rule must lose on these realized
continuations. It also does not average over repeated future purchases.

For each pilot group, average the two separately conditioned risks.
Across eight groups, estimated Bayes error ranges from 12.38% to 15.46%
at 16 (sample SD 0.98 points) and from 10.56% to 12.15% at 32 (SD 0.58
points). This spread includes simulation variation. Twins share structure.
The group summaries are descriptive and support no population interval.

## Reading and reproducing

In `limit.json`, risk and contrast triples are estimate, lower endpoint
and upper endpoint in fractions. For individual rows subtract or add
the corresponding `per_case` allowances. Slots follow the digest order
of their first 16 rows within group. Work counters named frames count
graph–question predictions, including posterior compatibility checks.
The script uses NumPy, Python and the same g++ toolchain as the public
posterior implementation. From the evidence directory run

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python matchup/review/test_limit.py
python matchup/review/limit.py | cmp - matchup/review/limit.json
```
