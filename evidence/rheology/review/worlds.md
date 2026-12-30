# Independent check of the last pressure-memory revision

Run from evidence with the training checkpoints, Python 3.12 and a single
BLAS and Torch thread. Enable pipefail for the comparison.

```sh
python rheology/review/worlds.py | cmp - rheology/review/worlds.json
python rheology/review/test_worlds.py
```

The first command takes about 80 CPU seconds here. The reader uses
independent neural, projection and deployment review modules. It maps
the switch meter back to possible numerator and denominator pairs by
tabulating all rounded fractions. It replays the declared branch order
with an explicit stack, computes gain counts by inclusion-exclusion,
reconstructs both sampling streams, scores via sorted interval counts
and checks substitute laws directly. It compares every graph hash,
both scalar calibrations, VM steps, goal predictions, costs, endpoint,
alias and cut from the recorded proposals. No campaign imports.

## What the samples mean

Under the specified switch sampling law, every unordered subset of eight
distinct components with eight specified gains has the same probability.
There are equally many possible orderings for each such assignment.
Adaptive purchases do not change their relative probability once we
condition on the menu and the deterministic transcript they share.

Group equal columns of paid switch readings. For group g with size s,
total weight q and m occupied elements there are

    C(s,m) × [z^q] (z + ... + z^8)^m

assignments. Multiply the group polynomials in occupied count and take
degree eight. This counts the profile exactly. A draw chooses a profile
in proportion to that count, then each occupancy in proportion to its
count times the suffix count for all remaining groups. Conditional on
occupancy the m labels are a uniform subset. Each gain is drawn in
proportion to the number of valid completions of its sum. All factors
cancel to leave one over the number of assignments in the sampled set.
The test checks this cancellation as exact fractions on an enumerated
two-profile example. Another fixture forces a difference between search
exhaustion, stopping at a profile limit and timing out with no profile.

The argument applies to the recovered set only. A truncated search can
omit the generating law. A completed search covers the specified finite
switch family and says nothing about alternative physical families. The
512 and 256 draws can repeat laws, and the same seeds across devices
create paired comparisons. The ranking objective uses the public design
before deployment. A higher empirical value there need not improve
held-out performance after quantization and affine fitting.

## Results and limits

The reconstruction matches 4,399,729 visits across 576 fits. There are
133 selections from physical profiles, 155 conditional fallbacks and 288
static cases. Of the 58 censored searches, 56 occur at 16. Across all
1,344 deployments there are 925 verified aliases. Non-aliased programs
use 98,354,112 VM steps. The maximum charged acquisition plus both solver
budgets for a single method is 4,335,565. These are the declared word
and VM counters. Wall time, memory isolation and the historical execution
environment are outside this review.

On switch devices the 90,000-visit learned and original orders both
stop early in six of eight cases at 16. Comparing the profiles found
across all nine orders yields witnesses against unjustified completion
claims. In group 23 the learned search recovered 25 of at least 117
profiles. In group 22 it returned none, while the original ordering
returned seven and the union contained eleven. The generating law was
in the latter set. The archived field `missed` counts omissions relative
to the observed union only. The field `actual` checks the generating
profile after selection, never as an input.

At 16 the learned order scores 666 of 1,024 switch goals, versus 672
for the original order and 696 for the analytical prior. The differences
against the original order over groups 20–27 are 0, +13, −40, +26, −5,
0, 0, 0. Reversing non-anchor evidence gives identical quality in each
group. The entire gain over zero practice, 20 goals at 16 and 13 with
a frozen refit at 32, comes from group 22. Both searches there found
zero profiles and used the conditional fallback. This comparison gives
no positive evidence for the learned ordering itself.

At 32 all full switch searches complete and recover the same profile
sets within each case. Canonical sorting and fixed draws force equal
results of 946 goals after the full rebuild. In group 22 both shorter
searches find the same two profiles and still return censored. A matching
answer is insufficient proof of exhaustion. The no-substitution pool
gets 950 rebuilt. All statements concern exposed development evidence.
No approval or gate result is conferred.
