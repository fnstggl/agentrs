# Conditional squared-error control

The buyer and cold fit use only completed orders. There is no training or shared
posterior state. The native solver reconstructs the full prior from each prefix.
From the evidence directory, on one CPU, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/beacons
g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC beacons/review/rival.cpp -o work/.cache/beacons/rival.so
python -B -m unittest beacons.review.test_rival
python -B -m beacons.review.rival_check
```

`BEACONS_RIVAL_LIB` overrides the library location. The synthetic receipt includes
machine-dependent CPU seconds and Linux maximum RSS. No decision uses a clock.

## Exact inference and conditional decision

Enumerate cycles once per call by fixing address zero first and choosing one
reflection. There are 181,440 distinct cycles, two laws and two signs, plus 22
signed controls. In units of one signed structural hypothesis, a signed Stripe
key has prior weight 18,144 and each signed constant 362,880. For each target
and proposed input pair, accumulate active ticks and signed agreements using
the actual earlier visible responses. For n active ticks and k correct predictions
the likelihood relative to independent fair outputs is 3^k / 2^n. Multiply
along the observed path even when the responses affect later predictions.
Replay neither adds observations nor changes their price. The adaptive design
contributes no factor depending on the hidden world conditional on its public
past. Every world has positive likelihood.

The fresh addresses are iid. Marginalizing the independent fair test polarity
makes the next displayed value fair conditional on all earlier variables and
the full address path, for every world. Thus, averaging over fresh past
polarities, the visible signs at distinct seen neighbors are independent fair
bits. The common current polarity cancels in the squared loss. These facts
apply to fresh expectation. They would be wrong as a likelihood for the paid
polls, where all polarities are observed.

Let P(k) be the average of 1−(1−k/10)^t for t from 0 through 23. The squared
norms of one-site, Recent and Agreement signals are P(1), P(2) and
2P(1)−P(2), respectively. Distinct Agreement products are orthogonal to
each other and to the one-site and Recent functions. Distinct one-site
signals are orthogonal. A one-site signal has inner product P(2)/2 with
each Recent pair containing it. Distinct Recent pairs sharing one neighbor
have inner product P(3)/3 since that shared neighbor must be latest among
the three. Disjoint pairs have zero inner product. History-independent
constants are orthogonal to all these centered functions.

For each target, form the posterior signed means of the Recent and Agreement
pair coefficients. For any prospective row f use the inner products above
to compute 2 E[f·truth]−E[f²]. There are 163 distinct row actions including
neutral, both signs of 36 Recent and 36 Agreement pairs and both signs of
nine one-site signals. Maximize additively across rows. Any deployed local
forecast can be expressed with its calibrated sign absorbed in the rows
and total paid correlation nonnegative. Conversely every such local graph
keeps the positive head, including ties. If the unconstrained optimum
has negative paid correlation, solve a multiple-choice knapsack over
integer total correlations from −384 through 384. Compare the resulting
optimum to all eleven separately calibrated static keys. Only one graph is
returned.

`solve(x,y)` returns the spec and a receipt. Its score is
`q = 1 − (truth_second − gain) / 4`. It is a conditional fresh
population optimum within this declared graph class, up to floating arithmetic.
It does not optimize a later sign refit with additional observations, the
particular finite goal set, a graph with other instructions, or the acquisition
policy. A population optimum can underperform another point estimate on an
individual installation.

## Heuristic adaptive acquisition

After the two compulsory purchases, recompute the posterior and take 128
stratified draws with a deterministic seed specific to prefix length. Coalesce
duplicate draws with multiplicity. Compare 30 words. Eight start from shuffled
coverage and improve a marginal variance surrogate by substitutions and swaps.
This surrogate averages over randomized polarities, discounts repeated sites
and ignores belief changes within an order. Six other words shuffle coverage,
five target a possible Stripe or a sampled neighbor pair, and eleven alter
the current best word. All twelve tokens are fixed before purchase.

For each candidate propagate the empirical posterior through all 4,096 reply
sequences. Branch weights use the actual previous bits in the branch. The
conditional entropy given a sampled world uses the exact number of active
polls, since activity depends only on earlier addresses. Compute information
in bits as mixture entropy minus that average conditional entropy. Then use
32 stratified posterior-predictive response quantiles to estimate two gains.
The first is squared movement of the fresh conditional mean. The second is
the improvement in the row optimization relative to retaining the initial
decision, allowing either sign in this planning calculation. Both sum over ten
addresses. Maximize information plus 0.7 times the sum of those two gains.
The coefficient is a design choice. Particle reduction, response quadrature,
the sign relaxation and the short proposal menu all limit policy optimality.

`active(ask)` records each commitment as the SHA-256 of compact JSON
containing the preceding words, preceding response vectors and chosen word.
The candidate digest covers the 30 ordered words with their three score
components and totals. `choose(x,y)` replays an individual purchase. Counters
include rescoring, hypotheses, local tests, attempts, predictive tree nodes,
response scenarios and repeated actions. All 32 requests cost 448 moves.

## Checks and scope

A separate test integrates direct per-tick likelihood products using the
opposite cycle orientation and an independent dictionary knapsack. It
checks the posterior, peak and decision score to nine decimal places on
a synthetic transcript. A second reduction checks the buyer's information
against a binomial experiment with one unseen Stripe. The independent
`quality` reader integrates the occupied subset, its recency order and all
visible signs on the union of at most four inputs per target.

The receipt uses four synthetic paired layouts (modes 1 Recent, 2 Agreement)
and one each of Keep (0), Flip (−1) and Stripe (3). The exact population
quality reached one on 4/4 Recent and 1/4 Agreement at 16 orders and 4/4
and 3/4 at 32. One final Agreement forecast abstained on every row, scoring
about .890. One early Agreement case lost to calibrated MAP. All controls
reached one. None triggered the conditional knapsack branch in the native
code. Peak process RSS was 26,144 KiB. The largest recorded CPU times were
1.516 seconds per buyer and .057 per fit when rounded up to milliseconds.
These are engineering checks by the rival author, with no deployment or
statistical approval claim.
