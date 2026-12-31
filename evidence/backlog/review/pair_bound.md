# A late global sign cannot close the expected gap on Repeat

This check is restricted to the mathematical prior, the fixed Repeat schedule
and one installation at a time. It uses no study or reserved layouts. It concerns
mean fresh quality, with a 16-order graph allowed to fit its sign at 32.
There is no restriction on its pre-sign computation beyond causal public inputs,
integer levels in −8..8, and the 16-order freeze.

| Dynamic law | Free sign per use | One shared sign for two uses | Blind cold 32 | Cold advantage over shared, simultaneous 95% |
|---|---:|---:|---:|---:|
| Hold | .956824 | .951295 | .966618 | .014911 to .015735 |
| Undo | .964247 | .957256 | .963466 | .005775 to .006645 |
| Equal mixture | .960535 | .954275 | .965042 | .010343 to .011190 |

The two sign columns are estimates of **upper bounds** on any frozen method.
A larger true disadvantage is possible. The first relaxation alone does not
separate Undo. The pair argument does. Its deterministic inequality holds
for each first-16 transcript in expectation over the conditional world and
fresh queries. The table integrates that inequality by Monte Carlo. It is
not a guarantee about a specific installation, a finite scored panel,
changing the acquisition policy, further refitting or an additional data path.

## Giving the frozen predictor extra information

Measure the expectation by drawing two independent 24-request trajectories
from one installation and scoring a uniform random tick on each. The mean of
their two errors has the desired expectation. Each query includes all earlier
requests and responses through its preceding tick, then its current request.
Dividing out the known current direction preserves absolute error.

Grant the law, effective gain of type one and both fresh prefixes. Under that
law the public actions and earlier responses determine a queue of signed type
identifiers. The current level is a linear form in effective gains. Let U be
the union of the two sets of unknown types with nonzero coefficients, at most
six in total. Grant every gain outside U. The set is computed entirely from
the granted law and public prefixes. It conveys no additional selection event.

For each of the at most 4^6 assignments to U, multiply the independent gain
likelihoods from the first 16 Repeat orders. Only one nonzero type is used
per order, so these factors are exact. Also multiply the response likelihoods
on both fresh prefixes at every tick **before** its scored tick. The signed
level z before multiplying by its current direction d contributes a factor
10 + y d z for the observed sign y. Factors constant across alternatives
cancel. This conditional distribution uses neither later paid responses nor
the current fresh responses. The simulator computes a base level at the
drawn assignment and adds the difference for each candidate. Changing the
drawn values inside U leaves the resulting conditional law unchanged.

Before the remaining uncertainty is revealed, let the predictor emit any
two jointly chosen integers. Then disclose both true levels and give it the
better of the two simultaneous signs. This dominates an actual frozen
program because both of its raw predictions were possible choices, and any
single fitted sign from later paid data is one of those signs. No independence
between a real fitted sign and the hidden gains is assumed.

For true levels X,Y and chosen magnitudes a,b, start with

```text
L = ||X| − a| + ||Y| − b|.
```

The two arbitrary signs of the predictions impose one relative sign. If
that sign disagrees with the sign of XY, one output must pay an additional
2 min(a,b,|X|,|Y|) after the better global flip. Zero entries incur no
surcharge. Thus with V = min(a,b,|X|,|Y|) the minimum expected error at
these magnitudes under the grant is

```text
E[L] + 2 min(E[V 1{XY<0}], E[V 1{XY>=0}]).
```

Minimize over the 81 magnitude pairs, divide by 32 for the two uses and
subtract from one. Omitting the surcharge gives the weaker separate-sign
bound. The argument allows a new optimal sign for each hypothetical pair,
already more information than is actually available.

## Affordable 32 reconstruction

`pair_cold.solve(x,y)` accepts Repeat only at either cap. It does not receive the
law, orientation, prior fit or hidden gains. It compares class likelihoods for
Hold and Undo by summing out the gain at each nonzero type and multiplying
over types. Effective type one is equally likely ±2. The other twelve effective
gains have independent uniform priors on −2,−1,1,2. Two constant likelihoods
and the mean of 26 signed Stripe likelihoods enter the same comparison.
If a control class wins, the highest-weight signed control supplies a key.
Otherwise choose the higher-likelihood dynamic law, Hold on ties, and its
lower posterior gain medians. Use the law's canonical writes and 2,1,1
readout. The sign is fit separately by likelihood, positive on ties. This
solver needs only 100 scalar gain likelihoods, each on at most three 12-tick
orders, and the 28 control alternatives. It is a constructive comparator,
with no claim that it solves the optimal queue decision.

The native checker uses this same estimator and a separate calibrated head.
Static ties use integer response agreement. The dynamic head compares products
via prime exponents, treating equal products exactly and checking a numerical
margin otherwise. The constructor for the first-16 grant takes the correct law.
The cold solver receives the full paid responses only. The comparison includes
its wrong class and wrong gain choices.

## Sampling, verification and failure record

See `bound_plan.md` for the prospective calculation. There are 262,144
independent synthetic draws per dynamic law under the simulation model.
Each draw receives fresh random effective gains, a fair type-one sign and
a complete set of Repeat answers. Uniform integers 0..19 implement the
specified response probabilities exactly. Each pair shares its hidden
assignment and paid history. We use the sample variance v over installations,
range length R and n draws per law. The simultaneous two-sided empirical
Bernstein radius for each of ten means is

```text
sqrt(2 v log(800) / n) + 7 R log(800) / (3 (n−1)).
```

Here R is .5 for either grant because zero is available, one for cold and
1.5 for paired differences. A union bound covers all ten means. Averaging
the endpoints gives valid equal-law intervals on the same event. These
simulation intervals assume the specified independent random draws and do
not include floating-point error.

The earlier `pair_smoke.cpp` explored a separate-sign grant on a single
trajectory without a full calibrated cold head or controls. The first paired
implementation then produced identical relaxed and shared values under
optimization. A two-world case with equal weights on (2,2) and (2,−2)
exposed a wrong index in the opposite-sign histogram. In this case the
correct two normalized costs are zero and .0625. `pair_failed.patch`
records the original source difference and `pair_failed.txt` the invalid
output, excluded from the table. The final code uses an explicit magnitude
index and branch. Repeating the original seeded calculation kept all
separate-sign and cold results unchanged. Explicit static ties and a guard
against near-zero nontrivial log odds were then added without changing any
corrected aggregates.

Tests compare the shortcut to all 289 signed output pairs, compare the
conditional calculation with direct likelihood enumeration, modify all
later responses, and change every ungranted active gain. Separate synthetic
fixtures check Python/native fit parity and the paid head against integer
products at both deadlines.

From the evidence directory on one CPU, run

```sh
mkdir -p work/.cache/backlog
g++ -std=c++17 -O3 -march=native -ffp-contract=off backlog/review/pair_bound.cpp -o work/.cache/backlog/pair_bound
work/.cache/backlog/pair_bound | python -B -m backlog.review.pair_summary | cmp - backlog/review/pair_summary.json
g++ -std=c++17 -O3 -march=native -ffp-contract=off -fPIC -shared backlog/review/pair_test.cpp -o work/.cache/backlog/pair_test.so
python -B -m unittest backlog.review.test_pair
```

`PAIR_TEST_LIB` overrides the test library. To read only the aggregate
receipt, pipe `pair_counts.txt` into the summary module. The native random
integer sequence and floating-point outputs can be implementation dependent.
No goal labels, feedback between installations, external review or timing
attestation enter this analysis.
