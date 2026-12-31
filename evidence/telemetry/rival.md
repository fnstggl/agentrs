# Noisy pair search, pressure test and retained failure

The [base plan](rival_plan.md) covers active experiments, a point
estimate and calibrated projection. The [additional cold solver](stable_plan.md)
rebuilds shorter-history candidates. Only the public problem definition,
the specified sensor priors and invented off-panel exercises were
available to this author. This is a supplied conventional rival.
Independent reviews of live records are separate.

## Reproduce

From evidence, using one CPU thread and NumPy threads fixed for any
surrounding runner, build the two shared libraries separately. The
second includes the first source file.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TELEM_RIVAL_LIB=/tmp/libtelem_rival.so
export TELEM_STABLE_LIB=/tmp/libtelem_stable.so
g++ -std=c++17 -O3 -march=native -fPIC -shared telemetry/rival.cpp -o "$TELEM_RIVAL_LIB"
g++ -std=c++17 -O3 -march=native -fPIC -shared telemetry/stable.cpp -o "$TELEM_STABLE_LIB"
g++ -std=c++17 -O3 -march=native telemetry/test_rival_native.cpp -o /tmp/test_telem_native
/tmp/test_telem_native
python -m unittest telemetry.test_rival
python -m telemetry.rival_fixture
```

Each solver's `setup()` initializes the immutable incidence of changed
channel pairs. There is no per-case state across calls. `rival.buy_report(x,y)`
expects the two opening traces to have been purchased already. It emits
one complete word and a pre-reply receipt containing forecasts for all
eight frames. `solve_report(x,y)` on either module returns one projected
graph and the bill including the best explored point graph. `map_report`
omits the projection. The `buy` and `solve` helpers give the choices
alone. Input validation and native arithmetic require ordinary Python
integer records as specified. Bit 0 has weight one. The implementation
uses C++17 on GCC with 128-bit unsigned integer support.

## Inference

Combine the two controls into one graph with mass .4 and a fair display
bit. All other single edges together have mass .2. The two 16-edge
models each have mass .2, uniform over the distinct sets of 16 pairs.
Every candidate including edited graphs receives the actual head fit
to all its measured frames, marginalizing the 18 fixed sensor options.
It suffices to count positive and negative observed bits on the graph's
predicted events. The remaining two counts follow from frame totals.
Compute the log likelihood by summing out the sensor options before
annealing. A reference write depends only on the clean event in Posted.
The simulation uses OR of precomputed edge signatures on Adjacent,
and an explicit path through the possible last posted indexes on
Posted. Repeated states in a fixed-size cache are checked by exact
graph equality.

For each large law separately, anneal from uniform 16-edge sets to
the full integrated likelihood. Use two independent batches of
224 particles and 17 proposed moves per temperature for the buyer.
The cold fit uses three batches of 512 with 27 moves. Choose the
largest inverse-temperature increment with importance effective sample
size at least .62 of the population by 14 bisections, with a minimum
step of 1/32 or the remaining distance. Thus 32 stages suffice. Each
stage systematically resamples, then uses independent Metropolis
updates. Swaps remove a uniformly active edge and add a uniformly
inactive one. The proposal weights for one, two and four successive
swaps and a fresh prior draw are .83, .13, .03 and .01. These kernels
are symmetric. Multiply estimated normalizers over stages, then mix
replicates by their estimated masses.

From high-likelihood proposals and the final population, search all
1,664 one-swap neighbors from each of at most two buyer starts or six
fit starts. Use Hamming separation six and at most three or eight
rounds respectively. Record the likelihood mass on the distinct
resulting support, including the final particles and champions. This
is a lower bound on full evidence. Set the working evidence to the
larger of this mass and the sampled normalizer. Blend the local
conditional distribution and empirical annealed distribution in the
ratio of the lower bound to that working mass. For the local part omit
entries over 45 natural log units below its summed mass. There can be
overlap. This is a heuristic mixture. Neither evidence calibration
nor posterior coverage is certified. The point decision uses the
largest explored likelihood times the graph prior. All 120 single
edges are evaluated. Both 16-edge classes are approximate.

## Questions

Represent the working distribution by 448 stratified draws. For every
next frame retain each hypothesis's own reference and its entire
within-query prediction pattern. Starting from no replies on this
query, greedily maximize entropy of the noisy joint pattern. The
ranking surrogate uses the more likely display polarity and an
independent symmetric channel with error .06. Each additional bit
is convolved through the pattern histogram. The reported marginal
forecasts instead use the conditional mean probabilities under the
actual measurement model, averaged over the bank.

Offer the modal reference and its complement, all single-pair changes
from that reference, 190 sampled changes of sizes three through five,
and 70 of sizes two through thirteen. The sampled references are
drawn from the particles. Try up to three one-bit improvement passes.
When one graph reaches approximate weight .90, use a quota for the
number of positive outputs it should produce. Choose it by summing the
binomial counts in both bins under its current rate posterior, maximizing
expected squared posterior means weighted by an independent synthetic
event frequency estimate. Reference or complement always supplies a
feasible continuation. Among feasible choices add .015 times an
under-tested edge sensitivity score. For a quiet frame every pair
in the change mask could trigger an extra event. For a positive frame
removing its only witness could suppress it. Discount each proposed
test by one over one plus its prior exposures on the modal trajectory,
normalizing by the corresponding number of inactive or active pairs.
This check does not prove the reference policy or the graph.

## Projection and extra starts

Stratify 512 draws from the cold bank and estimate the mean displayed
probability at every frame of 768 synthetic independent 24-frame
recordings, alternating walks and sparse presentations. The seed
2904731001 is a solver constant unrelated to any trial stream.
Minimizing squared distance to this mean minimizes estimated posterior
loss up to an additive constant. Start with the point graph, the most
frequent graph, up to 32 leaders and the 1 through 32 most frequent
edges at each cardinality under both write policies. Screen on the
first 96 recordings. From the best candidate under each policy try
all legal additions, deletions and exchanges for up to six rounds.
Rerank the initial candidates and high scoring alternatives, up to
192 distinct finalists, using all 768 recordings. Keep the point
estimate on a tie. All edited candidates deploy as a single graph
of 1 through 32 actual pairs.

The stable solver adds hypotheses from cold reconstruction of the
buy-time distributions at floor(n/2), floor(3n/4) and n−1 purchases.
Ignore duplicate or unavailable prefixes. Full-data candidates include
the initial leaders, retained prefix leaders and point estimates.
Within each update rule, search at most four starts at Hamming separation
four, with six swap rounds per start. Update the best posterior point
only for a better full-data likelihood times prior. Compute a separate
exact finite evidence lower bound and replace the old class distribution
only if it exceeds the old entire estimate by at least 1e-8 log units
in one class. If replacement is triggered, each class clearing this
threshold receives its corresponding new finite distribution and
its old estimated mass times the exponential of the log gain. Retain
the other particles and re-stratify. No overlapping lower bounds
are added together. All this computation is charged to the fresh fit.
The refreshed particle mixture can still miss modes. On the stable
path, inherited leaders for projection are retained as alternative
starting graphs; the updated point is always a finalist.

## Counters and limitations

The native bills distinguish annealing proposals, rejections and
self moves, temperature levels, resamples, full graph evaluations,
cache hits, exhaustive neighbor visits, finite support sizes, tested
frame candidates including quota exclusions, particle evaluations in
the scoring loop, scored histogram bins, calibration diagnostics,
projection trials and simulated frame counts. Repeated queries are
charged. Prefix work is included in the stable totals. The counters
measure these operations, not instruction counts or an exhaustive
deduplication of every proposal. Setup, graph export, service latency
and measurement costs require separate metering in the caller. Neither
an estimated posterior close to one nor exact synthetic fit proves
uniqueness. All sensor options have positive error probabilities.

## Invented stress exercise

The [receipt](rival_fixture.json) preserves every synthetic purchase,
reply, pre-answer marginal, final work report and the base failure at
the long cap. One deliberately shared 16-edge draw, displayed
probabilities .95 at rest and .10 at an event, and identical uniform
noise streams are used with both reference policies. Each independently
generated solver history is scored using 192 further 24-frame designs
from a third stream, with the display head refitted using only the
ordered paid answers. The example guided engineering, so these are
diagnostics and not unbiased estimates of solver quality.

| Policy and cap | Base projection Q | Added starts Q | Correct structure Q |
| --- | ---: | ---: | ---: |
| Adjacent 16 | .974376 | .974376 | .999039 |
| Adjacent 32 | .999829 | .999829 | .999829 |
| Posted 16 | .922546 | .911105 | .999963 |
| Posted 32 | .607328 | .999928 | .999928 |

The base 32 Posted projection and point solver both chose a single
always-updating pair, mask 264, despite the high inferred Posted mass
in the preceding buyer. The prefix-assisted graph recovered all 16
edges at 32 but worsened Posted at 16. Even a large inferred mode
probability cannot certify search completeness. Both variants remain
eligible competitors. An earlier engineering version with one buyer
batch recovered five Adjacent and thirteen Posted edges at 16 and
sixteen for each at 32. It predates the frozen buyer's two batches
and sensitivity term. The new result at 32 illustrates why a single
engineering trajectory cannot justify dropping the weaker run.

Buyer CPU for these final traces was 4.34 and 6.24 seconds. Maximum
separate inference CPU was 3.58 seconds rounded up. Peak fixture
memory was 25,456 KiB. Costs can vary, and these measurements exclude
the caller's graph compilation. The independent direct native reference
checks all 7,864,320 mask/pair incidences, 504 complete reduced graph
and sensor likelihoods and 32,256 ordered two-frame cases on every
nonempty graph of four channels under both policies. Three Python
tests also check malformed inputs, deterministic buyer replay, exact
opening masses and point/projection coherence.
