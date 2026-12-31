# Conventional inverse for interval differences

Build from evidence with a separate temporary output.

```sh
export INTERVAL_SEARCH_LIB="$(mktemp -d)/libsearch.so"
g++ -std=c++17 -O3 -march=native -fPIC -shared intervals/search.cpp -o "$INTERVAL_SEARCH_LIB"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v intervals.test_search
```

`search.fit(x,y,scale=1)` accepts integer arrays of shapes [n,8,6] and
[n,8] for 4 to 32 paid logs. It returns an unsigned tree and a receipt.
Use the first sign for deployment. `survivors` contains up to sixteen
trees with the selected one first. Both signs of every retained program
are evaluated by total absolute error. Positive wins a tie. The solver
also scores all six raw channels and falls back to them in error order
when it finds no consistent program. The search uses the supplied
noiseless prior. The compiler accepts additional programs beyond it.

## Exact search under work limits

There are 3,840 equally likely ordered descriptions of one expression.
For each triple of channels, compare the complete functions on all 343
input assignments. Keep one representative with its multiplicity for
each distinct function within that triple, yielding 1,020 expressions.
For the search, group these further by their complete paid traces.
Preserve the members of each group for prediction.

Fix the report orientation and denote the unsigned difference by d.
For each possible P, intersect sets of Q using the first tick of every
log, where Q = P − d. At subsequent ticks let a be a possible previous A.
Then b = a − d_prev is the corresponding previous B. The next A has
only two possibilities, P and P + a. Each fixes the required next B as
A − d. A Q survives that transition if its current value is either the
required B or that value minus b. Keep a bit set of possible Q traces
for each new A, taking unions at identical A values. There are at most
k distinct totals after k samples, one per possible last boundary.
Carry only the Q set across resets. This computes the exact set of
signal pairs assuming independently free boundary decisions. Every
solution with actual trigger expressions must pass that relaxation.

For each surviving pair traverse the paid ticks while retaining two
sets of legal trigger expressions. In each branch, intersect the first
set with the strict comparison or its complement according to whether
A resets. Do the same for B, comparing to the **new** A in Cascade and
the old A in Feedback. If an old total is zero, both choices have the
same effect. Leave that trigger unconstrained and take a single branch.
Reject any inconsistent report. The initial trigger sets persist across
resets. Each actual trigger pair follows exactly one trace. The surviving
products at the end are disjoint, so products of their multiplicities
give exact ordered counts. Products of their distinct expression counts
give the size after arithmetic folding.

For Feedback, exchanging the two complete assignments always exchanges
the two totals, hence negates their difference. With a nonzero report
somewhere, swapping the assignments and sign preserves every signed
prediction. Search the positive Feedback stratum, account for the
equally large negative stratum in the counts, and deploy the positive
representative with doubled mass. If every report is zero, retain both
assignment orders with the specified positive tie sign. A later sign
refit of an inconsistent frozen graph could also tie. Always refit the
actual selected orientation. Different canonical programs may still be
observationally equivalent.

The traversal stops at 12,000,000 prefix visits or 32,768 accepted
products per searched law and orientation, each multiplied by integer
`scale` from 1 to 10. `capped` counts interrupted searches.
`complete` certifies the count under the specified prior only.
`by_sign` gives compatible ordered counts by law in positive, negative
order. `counted` preserves partial tallies on interruption. `canonical`
gives the folded size when complete. Counts may be unavailable, for
example for many traces with identical totals and constant zero reports.

The receipt separates formula ticks, all signal pairs, first-row
survivors, relaxed transitions and pairs, actual searched pairs,
prefixes, branch failures, empty masks and final products. `expansions`
counts possible distinct programs on traversed products. `draws`,
`merged` and `rescored` measure insertion attempts, duplicates and
actual replays. `probes` counts 13-tick simulated rollouts and
`distances` counts 512-output profile comparisons. Initializing the
reused arithmetic library costs 3,840 × 343 expression evaluations
outside these per-call counters.

## Weights, decisions and scope

Assume a single device with equal prior probability for each of the
five cases, uniform ordered structured expressions and the stated
signs. For M = 3,840⁴, scale probabilities by 10 M. A signed ordered
structural description has mass one. Folded masses multiply the four
expression frequencies and include the Feedback symmetry where
applicable. Raw column zero has mass 2 M per sign, the other columns
M/5 each per sign. With all-zero evidence both signs fit. The counts
then use the positive tie convention, dropping a common factor of two
in mass. To predict under that statistical prior, split each compatible
mass equally between signs.

Materialize each searched stratum with at most 768 distinct candidates.
Otherwise draw 384 reproducible samples stratified in product mass and
weighted by expression frequencies. Merge duplicates. For selection,
simulate 512 separate uniform 13-tick logs and choose the program with
greatest estimated terminal agreement against the weighted bank, with
ties by mass then stable order. Keep diverse alternatives by greatest
distance to selected profiles. This approximate decision deploys one
program. `represented` assigns sampled mass to nearest selected profiles.
`masses` are the exact prior numerators of returned consistent trees.
`weights` normalizes them over that shortlist, with a uniform fallback
for an empty fit.

For separate assessment `search.support(x,y,scale=1,limit=4096)`
bypasses sampling and selection. It returns all canonical trees and
the aligned receipt, or `None` with the receipt on interruption or
expansion beyond the specified limit in 1..65,536. An empty list
means exhaustive inconsistency. `full_support` requires positive mass
and exhaustive return of the compatible classes. `posterior_complete`
also rules out the sign tie. A conditional statistical interpretation
requires this prior and acquisition based on exogenous designs and
the device's own replies. Sibling observations and post-selection
can change the inference.

Tests include an independent count under common-channel signals using
all 32⁴ choices of operations and associations, with exact binding
multiplicities. Other synthetic cases cover unequal-channel initial
differences, strict thresholds, Feedback aliasing, fully ambiguous
histories, raw controls, empty support, work limits and extremal totals.
