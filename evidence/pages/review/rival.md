# Conditional search over partial partitions

This conventional solver uses only the ordered public measurements
and the supplied family. It does not carry state between fits. The
buyer does not see a reply while composing a word.

## Evidence and lower bounds

For a fixed mode and polarity each order has a likelihood table on
at most six distinct styles. Enumerate the at most 4^6 assignments
and simulate the six placements from an empty page. Record e, the
number of noisy display mismatches, for every assignment. Likelihood
relative to perfect agreement is 19^(-e).

Order styles for assignment by the strength of their links to each
other and to styles already assigned. Within each order use the
absolute log odds shift for the two styles being equal, starting from
independent uniform labels. Use several fixed randomized variants.
Assign styles in this order, introducing new labels in order of first
appearance. Reject full groups. Each legal unordered partition of
28 styles into four sets of seven has exactly one labeling along
any such order, for a total of 19,688,264,481,600 partitions.

For each factor and each prefix of its variables tabulate the mean
likelihood over missing labels, assigning those labels independently
and uniformly. Also tabulate its minimum possible error count. During
beam expansion extract just the label digits used in a factor and
apply the increments for its next assigned style. The ordering
criterion sums negative log means, with a balance term favoring
prefixes with many admissible completions and a deterministic small
perturbation in some restarts. This is a proposal heuristic. It
relaxes both shared unknown labels and group capacities in the local
averages. No rounding or balance preference enters the error bound.

For a partial assignment the sum of the local minima is a lower
bound on errors of every extension. Keep the smallest such bound
among discarded nodes, including at the terminal cutoff. Complete
leaf scores equal the actual mismatch counts. Across repeated
orderings use the maximum discard bound because an omitted model
must have been discarded on every ordering. Union retained
partitions across both laws, rerun each with each law and examine
both polarities against all paid replies. This union can only shrink
the set of missed models.

All control alternatives are tested exactly. Skip the structural
search if a simple fit makes at most ten percent errors. Use both
orientations in structural search if the mismatch totals on common
positions differ by less than five, otherwise only the better one.
Both constant openings and every initial placement have identical
raw predictions for every legal law. For skipped orientations and
skipped searches count those unavoidable errors as the lower bound.
The reported `outside_lb` is the minimum of the bounds across all
possible branches. When `least_complete` is true, strictly more
errors are required outside the bank than at its measured minimum.
All best paid fits in the prior are then retained. The `ties` field
counts models with that error after sign fitting, counting each
underlying program once. The bound says nothing about the total
likelihood of missed programs. Observational noise allows a unique
best fit to be wrong.

Fresh fits take four orderings per law, or two per orientation if
using both, keeping at most 49,152 nodes per intermediate level and
256 per final level. The work log counts forced-position errors,
local assignments, marginalized rows, partial parents, factor
lookups, attempted branches, full-group rejections, beam drops and
terminal paths before removing duplicate partitions. The lower
bound is a statistic rather than a work count.

## Prediction

Use prior mass .2 for each orientation of Keep, .1/27 for each
signed Marker, and .1 divided by the partition count for each signed
configuration of either structural law. Normalize the likelihoods
on retained support only. Peak selects a minimum-error model. The
medoid maximizes mean posterior agreement on 32 independent and
32 persistent synthetic streams, each of length 24 excluding the
first tick when scoring. Each candidate again receives its best
paid reversal. If one oriented model has at least half the mass and
the fitted orientation, it is pointwise optimal on this mixture and
the synthetic comparison is skipped.

The primary release can improve on this score by exchanging pairs
of styles in different groups. Starting at a leading candidate of
each structural law, try up to three sweeps of all 294 exchanges,
refitting the sign before scoring. Keep improvements on the same
synthetic streams only. In the nontrivial branch `forecast` lists
the medoid, projected and unrestricted per-tick agreement with this
empirical mixture. The actual release is one program. These values
do not bound fresh performance.

## Purchases

Alternating heights 1,8,1,8,1,8 give direct different-group bits on
the second, third and fifth placements. On the fourth and sixth they
give a direct comparison if the preceding placement broke, and a
forced break otherwise. At consecutive direct comparisons the gap
has either started a new page or confirmed that the two styles are in
one group. Thus the two structural rules coincide on these words.
The tests check this over all 4^6 assignments. A sequence with styles
a,b,b and heights 1,1,6 where a and b differ can distinguish them.
Header requires the second gap and breaks at the third placement,
where Neighbor remains on the same page.

After the two openings take two common direct tests. Up to order
eight favor broad direct coverage unless the current simple-family
mass exceeds .65. For a likely simple source, positions two to four
in a word of heights 8,1,1,2,8,3 test three Marker candidates, each
differing from the no-gap pattern in three bits when the six styles
are distinct. Use these fixed tests through order eleven while the
mass condition holds. A finite sample of 384 balanced layouts per
law and all simple models supplies early forecasts.

Starting at prefix eight regenerate candidates by the same solver
with two orderings per law and widths 2,048 and 48. Add all exchanges
of a leading partition under both laws. The forecast is the noisy
break probability under the retained mixture. For question choice,
temper probabilities by the .4 power and limit the leading weight to
the mass of the remaining alternatives, with a small numerical floor.
Above 320 models use systematic resampling of 320 representatives.
Choose by mutual information using all 64 possible replies and the
six independent binary noise channels. Screen 160 proposed words
then sweep each placement in random order over every style and
height. The forecast is recorded before asking, alongside the menu
work and digest of the previous tape and proposed order. Broader
design weights can expose mistakes in a concentrated initial fit.
There is no guarantee that the retained alternatives include the
true mode or partition.

## Engineering checks

Run from the evidence directory under the same numerical environment.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/pages
g++ -O3 -std=c++17 -march=native -fPIC -shared pages/review/rival.cpp -o work/.cache/pages/rival.so
g++ -O3 -std=c++17 -march=native -fPIC -shared pages/review/rival_check.cpp -o work/.cache/pages/rival_check.so
python -B -m unittest pages.review.test_rival
python -B -m pages.review.rival_fixtures | cmp - pages/review/rival_fixtures.json
```

Overrides are PAGES_RIVAL_LIB and PAGES_CHECK_LIB. The additional
bridge is for testing only. The tests check local-factor marginal
costs and bounds along entire assignments against enumeration,
direct probes, the noise-channel information against all realized
replies, incomplete evidence and replay. The [first smoke checks](rival_initial.txt) used the correct law and polarity to test the
native search separately. They contain seed, stimulus, order count,
law, true errors, least retained errors, ties, truth membership,
discard bound, CPU seconds and peak KiB. Run
`python -B -m pages.review.rival_initial` to regenerate the
comparisons. No supplied labels enter the joint solver.

In the [joint fixtures](rival_fixtures.json) labels -1, 0, 1, 2, 3
denote Reverse, Keep, Marker, Neighbor and Header. Each hit vector
counts independent and persistent ticks out of 2,944 per column.
The programs are projection, medoid and Peak in that order.
Group seeds recur across laws and schedules. These are synthetic
engineering checks by the contributor.

| Adaptive rule | Projection at 16 | Medoid at 16 | Peak at 16 | All three fresh at 32 |
|---|---:|---:|---:|---:|
| Neighbor | .87035 | .86819 | .87893 | 1 |
| Header | .88037 | .88105 | .86351 | 1 |

Each of 16 adaptive structural cases at 16 orders had multiple best
paid models with a strict lower bound on discarded candidates.
The observed ties ranged from 2 to 66. None of the primary structural
specs at 16 equaled the generating program. At 32 the same check
left exactly one minimum in each case, always the generating one.
The 24 adaptive controls were perfect but the early stop did not
certify all competing minima. Refitting only polarity left all frozen
scores unchanged. The smaller fixed random and direct checks also
preserve failed recovery. A random Neighbor run had a unique certified
minimum after 32 and a wrong partition. This does not establish
general recovery or a bound on another schedule.

[CPU measurements](rival_clock.json) include synthetic replies and
exclude D01 compilation and head deployment. Maxima were 1.901 CPU
seconds per complete purchase, 1.278 per first fit and 1.303 per final
fit. Peak process residence was 106,580 KiB. The clock summary goes
to stderr. Runtime is not guaranteed on other draws or hosts.
