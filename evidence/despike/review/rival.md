# Conditional completion of hidden groups

This supplied comparator uses the order-statistic prior, ordered public
measurements and fixed random streams. It has no access to the generating
installation. A complete release is one median tree or a single lag.

## Identifiability

On 0/7 stimuli, after choosing orientation, a median is a strict majority
gate. Each minimal set of sevens that forces output seven must supply
exactly a majority of children, each with a minimal majority of leaves.
Wide therefore has 300 minimal winning sets of size six. A pair of active
ages occurs together in 60 sets if in one group and 36 otherwise.
Deep has 270 sets, with the respective counts 54 and 36. This identifies
all active ages, the law and the partition, up to ordering. All 32 inputs
can be chosen arbitrarily at a measured tick. A single lag has singleton
winning sets instead. The two polarities already differ at constant zero.

For g outer children of width w the prior contains
32! / (17! (w!)^g g!) unordered partitions. Wide has 71,352,343,782,720
and Deep 792,803,819,808,000, excluding polarity. A fixed known law
therefore leaves about 46 or 49.5 bits of partition uncertainty.
Each noisy level communicates at most
3 + .95 log2(.95) + .05 log2(.05/7) bits, even given earlier replies.
All finite legal transcripts have positive probability given either
orientation of any possible partition, including with adaptive purchases
conditioned on a common random stream. Empirical saturation can coexist
with residual ambiguity. These observations give no quantitative
prediction guarantee on a held installation.

## Inversion

Both constant openings carry the same information for every possible
partition. Use the better supported polarity for proposal search unless
the opening match counts differ by less than three, in which case search
both. Every survivor is independently rerendered and both polarities
rescored on the entire paid prefix. Check every lag. Stop with the lag
candidates when the best fit after the openings has at most 20 percent
errors on at least 24 ticks. This is an economical heuristic and can
misclassify a structured source on uninformative orders.

For each informative measured tick and each proposed group, compare
the group median to the oriented target level. The two required
statistics are the numbers of selected leaves strictly below and above
the target. Each induces a group vote if it exceeds half the width.
All 201,376 quintets or 4,960 triples are enumerated without repetition.

For a partial partition with d groups, let n = 32 - wd be the number of
unassigned ages, t the number marked below the target, and a the number
of known below votes. Conditional on the partial partition, t marked
slots are uniform among n slots. For a remaining group the coefficient
of x^i is choose(w,i), times z if i exceeds w/2. Raise this polynomial to
the number of remaining groups and multiply by (1+x)^17 for the unused
ages. Among terms of x degree t count those with z degree plus a
exceeding g/2, then divide by choose(n,t). This gives the exact
one-tick chance of an output below the target. Apply the same count to
the marks above the target. Subtract both from one to obtain p, the
one-tick chance of a clean match.

The noisy likelihood in units of a mismatch is 1+132p. The native
proposal ranks by sums of log likelihoods scaled and rounded to
0..255 per tick. This is a composite score since the same remaining
groups must work at all ticks. It is exact per observation before
rounding. A beam prunes disjoint partial partitions after each added
group and suppresses multiple insertion orders of the same partition.
Boundary score ties keep the first admitted survivors. At the final
stage a violation is inevitable on ticks with an existing majority of
low or high votes. Otherwise, at most one additional group remains,
so intersect its low/high masks with the matching nearly decisive tick
masks. Count errors exactly by bit population counts. Openings are
excluded from this search since their agreement is constant for a
fixed polarity.

The fresh beam widths in order of added groups are 128, 256, 384 for
Wide and 512, 2048, 3072, 4096, 384 for Deep. All enumerated candidate groups
are counted, including overlaps, with additional counters for early
node cuts and duplicates tested for beam admission. Duplicate counts
cover only entries above the current admission floor. The disjointness
counters refer to overlap with a previously assigned age. A fit never
certifies full prior coverage. The AVX-512 VBMI path evaluates the
same byte tables as the scalar fallback, 64 candidate groups per block.
Runtime measurements below use the vector path.

Peak returns a least-error candidate from this support. The primary
decision assigns each retained partition its public prior probability
and multiplies by 133^(-errors) for each orientation. If one oriented
candidate has at least half the normalized mass and that orientation
wins the paid head fit, this candidate is optimal on the retained
mixture at every tick. Otherwise select among the survivors with refit
heads by exact agreement against that mixture on 32 independent and
32 stepped synthetic streams. The reported pointwise score then uses
an unrestricted prediction per simulated tick. Neither statistic gives
a population ceiling. Truncation, stopping and conditioning on a bank
selected with the same data may distort probabilities considerably.

## Adaptive measurement

Commit predictions for all eight noisy levels, the selected question,
the prefix digest and the menu identity before asking. After the two
mandatory probes take eight independently shuffled balanced windows,
wrapped by three samples so all four measured windows have the same
level histogram. The initial forecast gives the correct aggregate prior
mass to each family with 48 representative random partitions per
structural law. At paid lengths 10, 13, 18 and 25 refresh both beams
with smaller widths 24, 56, 64 and 80, 224, 384, 640, 64. Between those
updates refit support masses on the entire observed prefix.

When structural alternatives survive, score 64 fresh balanced or
endpoint-heavy questions. For exploration, mix equal parts of the
retained distribution and its renormalized .35 power. Accumulate the
clean probabilities in the 4,096 possible four-level reply bins.
Convolve each digit with the independent eight-level noise channel.
Choose the maximum noisy joint entropy less conditional noise entropy.
This computes mutual information for the design distribution. Report
the forecast under the untempered retained distribution. With only
lags retained, keep buying balanced probes through the fixed deadline.
The buyer shares no mutable state with the release solver.

## Reproduction

Build from the evidence directory with a single CPU thread.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/despike
g++ -O3 -std=c++17 -march=native -fPIC -shared despike/review/rival.cpp -o work/.cache/despike/rival.so
g++ -O3 -std=c++17 -march=native -fPIC -shared despike/review/rival_check.cpp -o work/.cache/despike/rival_check.so
python -B -m unittest despike.review.test_rival
python -B -m despike.review.rival_fixtures | cmp - despike/review/rival_fixtures.json
```

Library overrides are DESPIKE_RIVAL_LIB and DESPIKE_CHECK_LIB. The
test-only bridge need not be loaded during estimation. The fixture
command sends variable timing observations to stderr. The fixed build
of the main library took 3.53 CPU seconds once. Exact digests use the
same numerical environment.

## Engineering results

The [initial known-law smoke checks](rival_initial.txt) used the correct
law and reversal, for debugging the inverse kernel alone. Run
`python -B -m despike.review.rival_initial` to repeat. The columns
give schedule, seed, group count, budget, actual disturbances after the
openings, smallest mismatch count, index of the generating partition
or a dash, first nominee agreement on the 32 noiseless input orders,
and CPU seconds. A few first-case counters follow. These preliminary
figures use smaller beams and supplied law information. They are
excluded from the joint evidence.

The [cold fixtures](rival_fixtures.json) check the public interface
on separate engineering seeds without supplying the law or reversal.
A seed recurs across laws, deadlines and some schedules. The goal
counts, stored in release and Peak order, have denominator 2,048 for
each of the independent and stepped columns. The chosen program and
Peak had identical hit counts on these small checks.

| Purchase design | Structural fits per deadline | Exact partitions at 16 | Fresh 32 |
|---|---:|---:|---:|
| Each level repeated four times per window | 16 | 16 | 16 |
| Six singleton middle levels with extreme padding | 4 | 4 | 4 |
| Independent uniform commands | 4 | 3 | 4 |
| Feedback | 8 | 8 | 8 |

All three extra control cases were exact. The uniform Wide case at
seed 1100 had two retained candidates with four errors each at 16.
The released program got 1,686 independent and 1,700 stepped hits,
also after the sign refit. Its frozen score was .82666. Rebuilding
from 32 recovered the exact program. The finite fixtures demonstrate
substantial conventional recovery potential and preserve this miss.
They cannot establish universal recovery, performance on other seeds
or superiority of the adaptive policy.

The [fixture clocks](rival_clock.json) include 11 complete feedback
purchases and 35 fits per deadline. Maximum CPU seconds were 2.195
for purchase including callback, 1.131 for 16, 1.637 for 32. Peak
process size was 63,812 KiB. Final release clocks must separately
include graph lowering and head fitting. The measurements here give
no general deadline guarantee. The test suite checks the conditional
counts against enumeration of every marked subset up to 15 active
slots, terminal scoring against explicit medians, the noise channel
against all possible replies, control replay and the winning sets.
These are internal algorithm tests by the contributor.
