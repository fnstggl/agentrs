# Adaptive partition inference

This independent conventional method was designed from the public
specification on invented cases. Inputs are paid terminal prices and
recorded words. The buyer has no case key, future words or simulator state.
The fitter is specific to this buyer's commissioning and order of channel
introduction. It consumes each paid prefix again from scratch.

## Reproduction

From the evidence directory, use a private build directory for the binary.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export BITCOST_CHALLENGE_LIB="$(mktemp -d)/libbitcost_challenge.so"
g++ -std=c++17 -O3 -fPIC -shared bitcost/challenge.cpp -o "$BITCOST_CHALLENGE_LIB"
python -m unittest bitcost.test_challenge
python -m bitcost.challenge_synthetic
```

## Identification

Every record costs one plus twice the bit length of the absolute residual.
The mandatory first two readings are followed by [15, 0] repeated five
times on one channel. Delta gives 90 bits and Trend gives 108, while
the static library gives at most 80. Because scale can change, compare
least-squares fits over the full closed meter rectangle on these three
readings. Near-tied dynamic and static profiles, or near-tied leading
dynamic profiles, trigger a fourth same-channel reading of ten 15s.
Delta then gives 18 and Trend 26. On a static branch test all constant
levels by repeats. Display orientation is estimated from the empty reply.

Represent a partition prefix by labels in order of first appearance.
Given m introduced channels, remaining capacities r₁ through r₆ and u
unused groups, the number of full partitions extending this prefix is

    (36−m)! / (u! × product_j rⱼ!).

Temporarily distinguish the unused groups, count assignments to the
available slots by multinomial coefficients, then divide by the number
of labelings of the unused groups. After each constraint, introduce
another channel whenever **all** legal children fit in 120,000 rows.
The cap defers expansion. It never removes an individual child. A new
channel can use any non-full established group or the next unused one.
The initial ten channels have 108,598 canonical partitions. There is
no need to identify representatives in advance.

At each purchase draw 512 partial partitions by completion mass, or all
rows on a small fully introduced support. Estimate ambiguity in pairwise
membership. Generate legal ten-event words favoring high uncertainty,
recent channels, distinct hypothesized contexts and mixed values.
Rank by empirical Shannon entropy of the complete price. Mutate channels,
values and event order around the current best words. Rerank up to
16 survivors on the entire finite bank with completion weights. The
search is approximate. The weights and entropy computations use doubles.
Counts of final completions use Python integers. After exact collapse
alternate high and empty calibration probes. A short repeated horizon
can still make the fitted affine head unreliable on longer blocks.

Convert the observed price to the nearest attainable integer count under
the current meter. Keep **every** prefix producing that count. Refit
the affine head from all decoded values. The `worlds` field is exact
**conditional on the selected mechanism and decoded totals**. The
Gaussian has unbounded support. This hard decision discards alternatives
of positive likelihood and can eliminate the true partition. It makes
no claim of uniqueness in the noisy likelihood. All family profiles
and acquisitions are charged. No timing is used for stopping.

For an unresolved fit, use up to 1,024 completion samples or the exact
small full support. A fixed, separate design of 256 iid synthetic longer
words estimates future exact-count agreement. Choose a sample maximizing
mean agreement and try up to eight sweeps of balanced pair swaps. Reject
swaps that violate even one paid integer total. These surrogate evaluations
never call the port. Only one legal assignment leaves the solver. The
result need not be a global optimum. A singleton requires no sampling.

Buyer work includes all initial and mutated proposals, null mutations,
reranking predictions, pair tests, considered arcs, deferred expansions,
materialized rows, rejected rows and price updates. The duplicate-elite
counter only covers duplicate insertions seen during elite checks. All
mutants including repeated words pay the full prediction charge. Fit
work includes sampled rows, synthetic comparisons and all swaps, including
early rejected constraint tests. `tables` is the retained partition and
capacity arrays alone. It excludes runtime objects, temporary arrays,
native code and graph export. Use process peak memory and the outer
compiler bill for resource eligibility.

## A limit on this schedule at 16

There are P = 36!/(6!)⁷ = 3,708,580,189,773,818,399,040 equally likely
partitions. Different partitions disagree about some pair of channels
i and j. Use sixteen zero records followed by channel i with value 15
and channel j with value 0. The last record changes cost by eight bits
for Delta and ten for Trend depending on the pair. This is an allowed
long goal. Even at minimum rate a common quote cannot hit both prices.

Define half-fee as the bit length of the absolute residual, in 0..4
for Delta and 0..5 for Trend. For a fixed word, possible totals vary
only by the sum of half-fees after the first record.

* Delta has at most 35 distinct totals per reading. Shorter words have
  at most 33. A ten-record word with at least 36 totals would need
  the last nine half-fees to span at least 35 units. The first value
  must be nonzero or the second fee is fixed. Every introduction of
  another nonzero value costs at least one unit of span, as its fee
  cannot be zero. Thus there is at most one other nonzero value.
  Without it there are at most ten totals. With one, minimum 1 and
  maximum 36 are necessary. When the first value is at least eight,
  the new value must be one away from zero or the first value and
  also support a fee of four. The only available fees are then 0, 1
  and 4. Sum 35 is impossible. When the first value is below eight,
  the second record must introduce the new value to achieve four.
  The first two values must then be 7 and 8. Another 7 would prevent
  the maximum. A unit fee can occur at most once and sum 2 is
  impossible. This proves the bound. It is attained on distinct
  channels with values [8,0,8,8,8,9,9,1,0,1]. The tests verify all
  even totals from 22 through 90 with the real capacities.
* Trend has at most 45 totals. To have 46, the second and third
  half-fees would both have to be zero on one assignment and both
  five on another. At the second event that forces a first value
  of at least eight and a second value of zero. The zero-fee path
  can next predict zero or twice the first value. The third input
  must therefore be zero. On the other path the first two share a
  group, so the third prediction is zero or minus the first value.
  Neither permits a fee of five. The tests check all three-value
  triples and group relations.

Fix display parameters, path noise and any algorithmic randomness.
This buyer's first three measurements are independent of grouping.
The remaining 13 decisions have at most 35¹³ or 45¹³ distinct histories
under the respective laws, regardless of feedback. A given history
permits all-input correctness for at most one true partition. Averaging
over the fixed quantities gives upper bounds 35¹³/P ≈ 3.19% for Delta
and 45¹³/P ≈ 83.67% for Trend. These concern all-input correctness
with this commissioning schedule. They do not bound average held hits,
and the third reading is a deliberate design choice here.

## Invented checks

The [engineering receipt](challenge_synthetic.json) includes ten pairs
with independent seeds, sharing a partition, noise and test words within
each pair. At 16, Delta hit 134/1,280 and Trend 109/1,280. Each full
bank collapsed at readings 17 through 20. At 32 all twenty selected
partitions matched the simulator up to renaming and each law hit
1,280/1,280. All fifteen Level settings and the two static display
orientations were identified at both cuts. These fixtures establish
implementation behavior on that sample only. Private assessment and
independent review of this solver are outside this check.
