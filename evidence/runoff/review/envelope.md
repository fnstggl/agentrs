# Full profile search and a posterior decision

Independent conventional challenge for the [runoff screen](../plan.md).
The two core files were written and frozen on synthetic inputs before
access to the paid pilot records. The public acquisition schedules,
candidate decisions and scores were separate. The experiment runner
supplied only the paid words and signed noisy replies up to each cap.
Each call starts fresh. The separate [deployment protocol](../pooled.md)
records a profile winner and a posterior decision, each with one graph.
The graph head is always fitted afresh by the public evaluator. No
solver routine reads a key, true graph, noise seed or evaluation goal.

## Profile coverage

For an ordered source and sink with two given capacities, compute its
terminal contribution to every paid line for each law. The two members
are disjoint from every other link. The total count vector M is therefore
the sum of four edge vectors. For each of the 56 possible ordered edges
per law, group the 25 capacity pairs by exact equality of these integer
vectors. Keep all aliases within each group. No equality on this finite
prefix implies equality on longer runs.

The 1,680 matchings per law come from pairing the smallest remaining
index with each other index in either direction. Capacity assignment
adds 5^8 possibilities, giving 656,250,000 structures per law. A cell
is one matching and four groups of capacity pairs. Its multiplicity
is the product of their sizes. The sufficient statistics for every
member of the cell are

    H = M·M          Y = M·y          Q = y·y
    R(g,s) = Q + g²H − 2gsY

where s is the sign, g in [0.85,1.15]. Compute H using four norms
and six precomputed cross terms. Choose the sign maximizing sY and
clamp |Y|/H to the permitted gain interval, with any gain valid
for H = 0. Keep one minimum per law across all cells. The ordinary
mass laws share a graph with both signs. Local has one fixed graph.
The minimum scores are likelihood fits to observations. The deployed
head may have a smaller magnitude and uses the specified convention
when unidentified.

### Lower bound for skipping cells

Fix the two edges with the fewest distinct signatures and one group
on each. The remaining two edges have alternatives k and l. Their
interaction is C(k,l) = twice their inner product. Let v(l) be the
column mean and u(k) the minimum over l of C(k,l) − v(l). Thus
C(k,l) ≥ u(k)+v(l). Add u and v to the two remaining edge norms and
their interactions with the fixed edges to obtain h₃(k) and h₄(l).
If H₀,Y₀ describe the fixed pair, the following holds for every member
and either sign.

    (R − Q) / g  ≥  gH₀ − 2|Y₀|
                     + min_k (g h₃(k) − 2|Y₃(k)|)
                     + min_l (g h₄(l) − 2|Y₄(l)|)

The right side is concave in g. Its secants between 0.85, 1 and
1.15 give lower bounds. Multiply each by positive g, add Q and
minimize the resulting quadratics. The code subtracts 1e−6 for
numerical margin. It skips a block only if the bound exceeds the
current minimum for that law and the best overall residual plus 84.
The second condition makes sampling more efficient by requiring a
substantial likelihood gap. The block retains proposal mass for
sampling. No likelihood cutoff removes a hypothesis.

This gives global profile coverage in exact arithmetic. The
implementation uses binary64 values, a finite numerical margin and
deterministic scan order. Near ties can change the selected witness.
It is not a machine-verified exact-real certificate.

## Posterior computation

Use equal prior probabilities for Keep, Flip, Local, Direct and
Transit. Gain is uniform on the published interval, signs are fair
on Local and the two structural cases. Combine the two mass laws by
giving their common unsigned graph twice the prior and a fair sign.
Gaussian noise has standard deviation σ = 1.25. The likelihood is
proportional to exp(−R/(2σ²)). Every finite profile has positive
likelihood.

For a cell, round an upper bound on the peak likelihood upward to a
binary power. The exponent is capped at 1,000 in magnitude, enlarging
the bound on the smallest values. If the peak bound is U and B is
the gain interval width, an upper bound on the average likelihood
for either sign is

    U w(H),   w(H) = min(1, sqrt(2π) σ / (B sqrt(H)))

with w(0) = 1. Completing the square around the constrained best gain
leaves a nonpositive contribution from the endpoint derivative. A
common lower bound for H in each block gives a common upper bound
for w. Sum the multiplicity-weighted bounds in that block. A skipped
block uses the coarser U from its residual bound and width one.
Sample a block in proportion to the resulting bound times its prior,
then a cell according to its contribution. Draw aliased capacities
uniformly. Thin by the ratio of actual w to its block bound.

For a fair proposed sign, sample gain uniformly if w = 1 and accept
with likelihood divided by U. Otherwise propose an unrestricted
Gaussian centered at the constrained optimum for that sign with
standard deviation σ/sqrt(H), rejecting values outside the interval.
Multiply the likelihood ratio by exp(z²/2), where z is the standard
normal variate. These steps cancel the proposal factors, giving the
conditional law in exact arithmetic. There is no posterior probability
attached to a single retained program.

The code uses a long-double cumulative distribution over blocks,
binary64 arithmetic within blocks, a fixed pseudorandom tape and at
most 300,000 proposals for 3,072 accepted draws. Very small positive
increments can round away. The recorded number of such cumulative
additions measures frequency, not discarded probability. Each lost
increment is at most about one unit of rounding at that cumulative
mass. Sampling is numerical, and the sample is finite. If the cap is
reached the code uses the shorter sample. Below 96 accepted draws it
falls back to the profile winner.

## Single-program decision

The first 768 sampled worlds and all four profile witnesses supply
candidate structures. The next 768 sampled worlds supply conditional
targets on 384 practice histories from the public long-line distribution.
Each candidate's signed slope is fitted to its paid responses. Rank
by estimated fraction of predictions within two units of the sampled
noise-free means, breaking ties by paid squared error. In three rounds
try switching timing, swapping two roles, and changing one link's
two capacities together on the five best structural candidates. Keep
the leading alternatives and all profile winners. Rerank these on
640 separate practice histories and the final 1,536 posterior draws.
The winning estimate is an in-search quantity. It gives neither a
Bayes bound nor a held assessment. Selection is approximate. The
deployment uses a single graph and a fitted scalar.

## Work and checks

Use `solve_with_stats(words,replies)` for a choice and bill,
`solve(words,replies)` for just the choice, or
`batch([(words,replies), ...])` for sequential independent fits.
See [the build and run commands](../pooled.md). The counters report
profile cells, bounded cells, exact input-signature multiplicities,
table operations, posterior attempts, accepted draws and selection
costs. They do not count every machine instruction. SIMD here is
single-threaded. The compiler, math library and CPU can affect draw
and tie identities.

The 320 fits represented 420 billion structural assignments. Aliasing
left 396,353,693,120 cells, of which 372,462,764,215 were covered
by block bounds. There were 861,116,363 cell replays during proposals
and witness recovery. The sampler accepted 983,040 draws from
3,073,590 proposals without a cap or fallback. The run took 380.076
solver process seconds in aggregate. Seventeen calls exceeded three
seconds, with a maximum of 9.886 seconds. The largest reported process
high-water mark was 199,232 KiB. These are machine-specific costs.

Five synthetic tests check all 2,800 edge variants, a completely
uninformative transcript, direct witness evaluation, validation and
a one-inlet problem. In that problem marginalizing unused links gives
an independent mixture over the two orientations and 25 capacity
assignments per structural law. Midpoint integration over gain gave
Local, Direct and Transit probabilities 0.372, 0.315 and 0.313.
A separate 12,288-draw run gave 0.362, 0.316 and 0.322. All four
minimum residuals agreed to 1e−8. A further exploratory two-inlet
test stopped at its incorrect expectation that a coarse skip must
occur. It observed zero skips. It established no two-inlet optimality
result and is excluded from the five passing tests.

## Receipt replay

The separate reader uses the existing independent
`check_flows` and `check_panel` arithmetic and VM, plus a new vectorized
capacity-signature counter. It imports no production inference,
simulator or evaluator. It verifies purchases, noise and charge binding,
all 320 signed prefix locks, all 1,280 profile witnesses and the
profile winner, and compares each corresponding law's cost to 2,720
earlier candidates and 320 source graphs. It reconstructs counts of
distinct signatures, matchings, blocks and cross products, and checks
the budget and sampling accounting identities. It independently
reassembles the programs and compares all executed steps against water
conservation. It verifies all 1,440 refits, including the oracle and
the late refit on frozen bytes. The largest head difference from
rational arithmetic was 2.23e−16 or smaller. Hits in the receipt
are totals over eight whole groups in fresh 16, frozen 32 and fresh 32
order.

The reader does not reoptimize the full search, regenerate posterior
draws, reselect programs, authenticate timings or prove that the
reported minima have no better unobserved witness. The challenger
author wrote this extra receipt check, so it carries no independent
approval of the search. The new corruption tests reject altered
costs, commitments and grades. The commands below use the public
archives from the evidence directory. The synthetic tests require
the compiled library. Receipt replay does not require it.

```sh
python -m unittest runoff.review.test_envelope
python -m unittest runoff.review.test_envelope_check
python -m runoff.review.envelope_check runoff > /tmp/envelope_check.json
cmp /tmp/envelope_check.json runoff/review/envelope_check.json
```
