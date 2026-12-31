# Conditional writes from the public prior

Run from evidence with a temporary build path.

```sh
export CAPTURE_SEARCH_LIB="$(mktemp -d)/libsearch.so"
g++ -std=c++17 -O3 -march=native -fPIC -shared capture/search.cpp -o "$CAPTURE_SEARCH_LIB"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v capture.test_search
```

`search.fit(x, y, scale=1)` returns a single unsigned winner and a receipt.
Use the first sign in the receipt. The up to sixteen `survivors` start with
the winner. All six raw channels are always scored. An inconsistent history
falls back to the raw channels in order of total absolute error. The search
assumes a noiseless source from the prior in [plan](plan.md). Other allowed
compiler programs are outside the support.

## Why the counts can be exact

There are M = (3840 × 120)² ordered assignments per law. For each unordered
trigger triple, compare all expressions on every one of the 343 input
tuples and keep the frequency of each equal function. For each payload
pair, fold commutative variants. This leaves 1,020 triggers and 75 payloads.
Group them further on the paid traces for search only. Triggers may be
clipped to [−6, 7] since every reachable threshold lies in [−6, 6].

For each law and sign test unordered pairs of paid payload sequences.
After reset each report before sign must be zero or a payload already
available in that lot. Every strict increase from the previous maximum
requires an immediate matching load, including the increase from reset.
A change is impossible if both current payloads exceed the new maximum,
since both misses preserve the old maximum. Next enumerate all possible
pairs of states under arbitrary write decisions consistent with each
observed maximum. There are at most 25 pairs per tick. Scan backward to
keep transitions on complete relaxed paths. For each buffer and tick,
any surviving trigger must beat at least one possible hit threshold or
be at most one possible miss threshold. This projection only discards
impossible values. Correlations are resolved by the subsequent traversal.

Start with two sets of admissible triggers. At each tick split each set
by the strict test on the actual previous pair, unless the payload and
fallback coincide. Advance simultaneously, discard transitions giving a
wrong report, and reset values every eight ticks while retaining the
constraints. For fixed ordered payloads the surviving terminal products
are disjoint, since each gate pair has a unique execution. Their sizes
weighted by expression multiplicities count all ordered solutions. For
distinct paid payload buckets multiply by two for register exchange.
Within one paid bucket both orders were traversed. To count unordered
canonical programs in that bucket, average the ordered count and the
number fixed by exchange, using the intersection of the trigger sets
and identical canonical payloads for the latter. This quotient only
identifies the arithmetic symmetries above and register exchange.
Different representatives may compute the same observable behavior.

Per law and sign the traversal stops on reaching 12,000,000 prefix visits
or 32,768 accepted products, each multiplied by integer `scale` in 1..10.
`capped` counts interrupted strata. `complete` means the count is exhaustive.
`counted` records progress and `by_sign` gives exact [positive, negative]
ordered counts when complete. `canonical` is the number of representatives.
Counters include paid expression evaluations, pair screens, relaxed edges,
traversal, pruning, products, expansion, duplicate merging, rescoring and
diagnostic rollouts. `ordered_expansions` counts potential expansions before
exchange within identical paid buckets. `draws` counts actual insertions
attempted. `probes` counts 13-tick candidate rollouts. `distances` counts
512-entry profile comparisons. One-time library construction evaluates
3,840 × 343 trigger values, outside the per-call counters.

## Search decision and assessment

The mass convention assumes one device drawn from equally weighted guard,
copy, channel zero positive, channel zero negative and signed alternative
channel cases. Multiply probabilities by 10 M. An ordered structural
description with sign has mass 1. A canonical structural program receives
the product of its four expression frequencies, doubled for unequal
register assignments. Channel zero has mass 2 M per sign. Other channels
have M/5 per sign. Under all-zero replies both signs fit each consistent
unsigned program. The positive tie rule folds this into the positive
column and drops a common factor two from total mass. To predict under
the statistical prior in this case, split each retained weight equally
between both signs.

For fitting, materialize each stratum up to 768 potential expansions.
Above that threshold take 384 deterministic seeded stratified samples in
integer mass over the products and draw operands by multiplicity. Merge
canonical duplicates. Choose the candidate maximizing estimated posterior
agreement on 512 separate random uniform 13-tick logs, breaking ties by
mass and stable order. Fill the rest by greatest distance to the selected
profiles. This is an approximate decision even when counting is exact.
Only one program is deployed. `represented` assigns retained sample mass
to nearest selected profiles. `agreement` records estimated agreement.
`masses` gives the true prior numerators of the exact returned solutions,
and `weights` renormalizes those numerators within that list. Empty
support gives zero numerators and a uniform fallback for raw alternatives.

For a separate assessment after freezing decisions, use
`trees, receipt = search.support(x, y, scale=1, limit=4096)` on paid history
alone. It bypasses selection and sampling. The expansion limit is 1..65536.
An incomplete count or excess canonical size returns `None`. Inconsistent
evidence returns an empty list. A nonempty list is exhaustive, ordered by
canonical identifiers, with aligned `costs`, `signs`, `masses` and `weights`.
`total_mass` includes all compatible solutions on complete searches.
`materialized` records full expansion before any shortlist restriction.
`full_support` requires the returned bank itself to cover all positive
mass. `posterior_complete` also requires no folded sign tie.

An unrestricted prediction reference may average the largest total
normalized vote on each independent goal, accounting for ties in sign.
This is conditional expected accuracy on those goal inputs under the
assumed prior, with sampling error for a finite set of goal inputs.
It requires genuinely complete support and acquisition conditioned on
this device's own public history or exogenous designs. Joint conditioning
on coupled cases, selections informed by other devices or a different
prior can change the weights. No conclusion about the whole compiler
language or attainable performance of one graph follows from that average.

The synthetic tests include a direct first-tick distribution calculation
and a complete separate 128 × 128 ordered program grid for common input
channels, where every binding of a given expression has the same values.
They also exercise full ambiguity, sign ties, inconsistent histories,
shortlists, limits, paid scores and full-bank membership.
