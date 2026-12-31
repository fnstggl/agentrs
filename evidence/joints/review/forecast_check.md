# Independent reconstruction of the head forecast study

From evidence set a single BLAS thread and run

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m joints.review.second_selection_check
python -m unittest joints.review.test_forecast_check
python -m joints.review.forecast_check
```

The [four additional Live replays](second_selection_check.json) use the
published [selection reader](selection_check.md). All 3,520 decisions,
4,480 graph records, 320 repeated-fit checks and 7,680 pre-answer
records including repeated prefixes agree. The largest discrepancy in
the numeric comparisons is below 5.3 × 10^-14. There were no recorded
overages for those fits. The reader wrote the earlier conventional
challenger. This independent audit of the learned procedures neither
verifies that challenger's search nor provides gate approval.

## Reconstruction

Use all eight paid designs. The mathematical reconstruction of scenario
sampling, candidate risk and choice preceded inspection of the planner
source. The auxiliary serialization check follows the source's binary64
operation order for matching hashes. Neither reader invokes a production
solver, planner, graph compiler, grader or simulator.

The learned computation accepts exactly 16 purchases and the paired
practice priors. Recompute its joint posterior by counting feasible
and infeasible observations split by reply. Independently construct
the 21 cheap designs in order and verify they distinguish all 2,147
candidates. Each of the 256 strata gives a joint program and sensor
draw by right-insertion cumulative inversion, with the same PCG64
offsets, designs and coins in every comparison. For the repetition
policy every occurrence has a distinct index, including repeated words.
The reader's fitted-head lookup uses only possible ordered count tables.
An unused impossible tuple is left undefined.

The hypothetical questions are encoded as bitsets. Intersect with the
bitset of positive replies and the bitset of questions feasible for
each candidate. Population counts give the three additional sufficient
statistics for each refit, even when the actual suffix differs. At
each branch let a and b be the early and hypothetical refitted heads,
Z the chosen program indicator, T the sampled installation probability
on a new design, and z either output bin. The integrated loss change is

    sum_z (b_z - a_z) ((b_z + a_z) P(Z=z) - 2 E[T 1{Z=z}]).

Compute the two moments from the empirical frequencies and intersections
of the public integration indicators. The independent reader computes
the early target by integrating the count posterior and measures direct
squared loss on each of the 2,048 designs. The ranking adds half or all
of the simulated mean change. The reader checks the 12-place rule and
ties, the original decision and nomination, and the forecast spread.
A possibly negative score omits a term common to all candidates. It is
an ordering statistic. In particular it does not certify negative
probability loss. Nothing in the reader treats the common scenario
noise or repeated policies as independent replications.

For every mode separately, bind the posterior, sampled installation
and reply hash, eligible candidate list, complete score vector and
selected continuation heads. Check the numerical scoring and all
candidate corrections against a second arithmetic path. For a synthetic
history the unit tests additionally evaluate the future loss directly,
using all integration designs and all 256 scenarios for each of three
candidate slots per mode. The tests also check every reachable 16- and
32-question head table, detect altered commitments and reject later
inputs at the decision boundary.

## Deployment and limitations

Before evaluating grades, reconstruct all forecasts using 16-word
copies. Memoize identical paid prefixes and assigned prior profiles.
Afterward verify the real buyer record, grants, all charged fields,
accepted measurements and full-tape lock. Recreate the held pool,
test for additional exact overlaps and check each assignment's true
displayed probability. Check and bind every D01 instruction and raw
digest via the earlier independent selection checker. Derive each
program's answer from a bitset of still possible global settings.
Refit the two-bin sensor head from scratch by direct products on the
actual measured prefix. Verify the same program is used at both caps,
the per-design outputs, held and long scores, sham behavior, restoration
bytes, execution prices and eligibility. The original Live winner and
its actual grades are checked again for the contrasts.

The audit tests consistency with a decision procedure restricted to
the permitted prefix. It cannot attest to process isolation, hardware
clocks or the absence of other influences during development. Timings
are archived observations. This is a post-pilot replay on known
purchase and evaluation distributions. Simulated questions are not
the actual later schedules. Several methods on the same installation
reuse the same hardware model and measurement draws. Counts below
are descriptive and provide no new independent sample.

## Findings

The [forecast receipt](forecast_check.json) covers 320 paired records,
1,920 planner choices, 2,880 program records and 5,760 grades. The
recorded planners used 491,520 hypothetical branches containing
7,864,320 simulated replies. There were 601,795,072 candidate head
refits across 2,350,762 nominated candidates. No recorded installation
exceeded the buyer, fitting or grade limits. The total across prior
buyer records is 61,175 actions, with 104,139 field settings. The
largest reported discrepancy between independent and serialized
planning arithmetic was below 8.2 × 10^-15. All continued-head, score
vector, scenario, posterior and eligibility hashes agreed.

There are 301 distinct combinations of paired practice priors and
16-purchase prefixes. Eight have multiple distinct measured suffixes.
The same prefix-only calculation reproduces every choice in these
groups. All four synthetic tests pass. Of 1,920 ranking scores, 1,039
are negative because candidate-independent terms were dropped.

| Plan versus Live, eight schedules | Mesh | Stop |
| --- | ---: | ---: |
| Installation and buyer pairs | 64 | 64 |
| Changes of frozen program | 19 | 24 |
| Better / worse / tied among changes at 16 | 6 / 13 / 0 | 10 / 13 / 1 |
| Better / worse / tied among changes at frozen 32 | 13 / 6 / 0 | 14 / 10 / 0 |
| Changed heads at 16 | 18 | 21 |
| Changed heads at frozen 32 | 19 | 23 |
| Mean quality change at 16 | −.002137 | −.001318 |
| Mean quality change at frozen 32 | +.012175 | +.006630 |
| Mean long-design change at frozen 32 | +.013690 | +.001686 |

Means include all 64 pairs in each column. None of the 192 controls
changed program under Plan. The larger late point estimates coincide
with a reduction in the early estimates. These comparisons isolate
planning against the original learned decision on the same evidence.
They do not establish superiority over a supplied-prior method or
a fresh program fit after all 32 purchases.
