# Conditional search for a two-pulse voting network

The buyer and fresh solver use the public majority grammar. No fitted
state or candidate bank survives a call. This method is a conventional
competitor.

## Eliminate impossible links

The two openings identify the common display reversal. Remove it. Over
the paid masks let Xᵢ denote an input site vector and Yᵢ the observed
output. For each of 220 triples t form the first-round majority Zₜ.
Excluding self leaves 165 choices per site. Lag additionally designates
one source as older. Its first pulse gives the same Zₜ.

Three signals vote to produce a target Y exactly when their mismatch
sets with Y are pairwise disjoint. A wrong bit requires two wrong
voters at that bit. For Relay the three signals are the Z vectors
assigned to the three selected parents. For Lag the older parent a
contributes Xₐ and the other two contribute their Z vectors.

Store domains as 220-bit sets. Per output compute the pairs admitting
a third compatible signal. For Lag also record the meanings that can
occur with each older input. Repeated meanings are allowed. Bind one site
at a time, preferring small domains, sites already needed as parents and
outputs with sparse local support. Shuffle alternatives reproducibly.

* A new row intersects its latent parents' domains with supported
  meanings, including compatibility with the selected older input.
  Whenever a parent becomes fixed intersect the remaining parents with
  its allowed neighbors. Check already fixed parents immediately.
* For an unbound output eliminate triples that require an impossible
  assigned parent or pair. A pair survives in Lag if both can be latent
  together or if either could be old with the other's latent meaning.
* Every removal is necessary for that branch. All compatibility pairs
  have been checked by the time every site is assigned. Each complete
  graph is checked on the full tape. In an exhausted traversal the next
  site was fixed at every branch and every remaining row and older role
  was tried once. This counts canonical graphs, including behaviorally
  identical ones. The [ambiguity check](ambiguity.md) gives collisions.

Hold requires equality with the inputs after correcting the display.
Once counts are products of independent matching row counts.
`census(x,y)` returns all compatible graphs plus a log, replacing the
graph list by `None` on incomplete coverage.

## Decision and scope

In Hold, Once, Relay, Lag order, compatible assignments have relative
masses 2 × 495^12, 3^12, 3^12, 1. The literal case fixes the display code.
Each equally weighted changed case has a fair code, with 165 row choices
for Once and Relay or 495 for Lag. Actions chosen only from the prefix
and independent randomness add no likelihood factor.

Complementing an input complements every pulse by induction through
majority, including the older state. Use all 2,048 high-bit-clear masks
to cover agreement on all 4,096. For each site at horizons three and
five form the weighted conditional frequency p of a one. A zero scores
1−p and a one scores p. Choose the first compatible graph with maximum
mean score. Mean max(p,1−p) permits independent choices of every bit.
The binary64 `conditional_mean` and `conditional_upper` describe the
uniform fresh law given this prefix only when `complete` is true.

Per dynamic law the first pass stops at five million attempted extensions
or 2,048 leaves. `counts` gives first-pass counts in the order above.
A false `by_mode_complete` flag makes the corresponding count a lower
bound. `counts_complete` requires all four counts. Large Once supports
are sampled down to 2,048. Incomplete dynamic searches may diversify
through 48 restarts with 40,000 attempts and 32 leaves apiece. At least
128 restart leaves replace the original sample. An incomplete law's
sample weight uses the larger of the first-pass count and retained size.
It can have repeated entries and severely biased mass. Those scores
describe retained proposals only and supply no posterior bound.

If no graph is found, nested shorter prefixes supply emergency proposals.
Keep full-prefix error minimizers with equal weights. The log retains
each fallback. The external grader always refits the head.

## Buyer

Represent each complement pair once. On balanced masks estimate
one-site forecasts from all 220³ ordered Relay signatures and 11 × 220²
Lag signatures, sampling 160 survivors per output and mode where
possible. Include exact Once matches. Mix by square roots of products
of local compatibility fractions. This heuristic ignores literal cases,
shared row constraints and some site exclusions. From 12 purchases also
try joint inference on nonidentity prefixes, up to 384 leaves and 310,000
attempts per law. Blend incomplete joint forecasts at weight .35.

Use .88 times mean bit entropy plus .12 times the fraction of latent
signature pairs separated, weighting each pair by .2 raised to its
current Hamming distance. With a complete joint forecast and unresolved
answers use all 2,048 representatives and mean bit entropy alone. When
all answers agree keep separating similar triples. Pre-reply records
commit to the prefix and action. Forecasts are displayed bit probabilities
in units of 1/1024. Billing includes 192 paid moves and 384 fields each
way, attempted search extensions, support and menu work. Counters track
algorithm operations. Timing includes rejected work.

## Synthetic checks

`rival_examples.json` retains eight active Relay and Lag groups and three
Once and literal examples each. At 16, 21 of 22 supports were singletons.
One Lag case had 18 graphs and some prediction errors. Mean fresh bit
accuracy over all masks was .998159 on Lag and one on Relay. All 22
rebuilt 32-order supports were singletons. Plain, sparse and repeated
stress fixtures include misses, down to .5 accuracy. These small examples
give no general guarantee. Four tests cover buyer replay, a block
collision, visible truncation, all one-row changes on two fixtures and
independent full-mask utility.

Peaks in the example run were .712 CPU seconds per buyer, 1.161 per fit,
214,800 KiB process resident memory and 15,691 JSON bytes per buyer.
Fit timing excludes separate census checks, graph export and external
grading. Timings and memory vary. From the evidence root run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/quorum
g++ -O3 -march=native -std=c++17 -fPIC -shared quorum/review/rival.cpp -o work/.cache/quorum/rival.so
python -B -m unittest quorum.review.test_rival
python -B -m quorum.review.rival_examples
```

`QUORUM_RIVAL_LIB` optionally supplies the library path. Keep it outside
the Python package so it cannot shadow the wrapper.
