# How much predictive information is missing at freeze?

## Active purchases with both walks unknown

For each changed active tape, take the public two-walk prior, equal odds
of dose and recovery, and the observed first 16 question and reply pairs.
Condition separately on each of these histories. The objective is the
probability of an exactly correct reading on 48 independent uniform sites.

Across the 16 histories, the mean **upper bound for every frozen rule
is 90.204226%**. A rule that can use all 32 replies has mean conditional
accuracy of **at least 99.146349%**. It selects one physical program
after seeing the later replies. The improvement in optimal expected
accuracy is between 8.942124 and 13.118912 percentage points. Equivalently,
the optimal conditional error at freeze lies between 9.795774% and
13.712605%, compared with 0.593693% to 0.853651% after the later questions.

All 16 prefixes are distinct. Seven leave more than one behavior. The
16 later questions separate every possible behavior on 15 histories.
For group 0 recovery they partition 20 behaviors into six possible reply
vectors. These results use the complete support reported for both modes
by the [bounded search](exact.py). The [active reader](active_bound.py)
checks the completion and stopping records, matches each prefix digest,
replays every witness and independently recomputes its prior multiplicity.
The bound depends on exhaustiveness of that search. This reader does
not independently exclude omitted behaviors.

## What the comparison conditions on

The blank opening gives the head exactly. Recalibrating on the same
blank reveals nothing new. The changed active histories all reject the
original straight band. Unchanged and reversed controls fall outside this
two-walk conditioning experiment.

Each initial height and each proposed increment has equal probability
within its draw. Count labeled proposal histories, including crossings,
clipping, hidden overlap and both possible walk orders. For an observed
union, propagate counts over ordered height pairs. Start with every pair
covering the first column. At each step sum all nine ordered increment
pairs after clipping, keeping those giving the required next union. A
stationary move on a boundary has two preimages. Sum the final counts.
The common prior denominator including the mode is
`2 × (12 × 3^15)^2`. Merge by union and mode. Retain every compatible
behavior with its full multiplicity.

With exogenous proposals fixed, any alternative giving the observed
answers induces the same adaptive questions by induction. Its likelihood
factor for the acquisition actions is therefore identical. Neither the
group label nor the other twin's observations inform the posterior.
The reader checks that duplicate paid histories would have the same
posterior. It verifies the 16 later **questions** against their public
schedule and computes the distribution of every possible reply vector,
without conditioning on the actual later answers. It uses no evaluation
words or scores. This assumes independent material, query and test draws
as specified by the generative prior. It excludes reconstruction from a
known simulation seed or information from other cases.

## Exact word probabilities and bounds

For behaviors i and j let Rᵢⱼ be the number of words among D = 192^48
with equal readings. Count sites of each joint hit pattern 00, 10, 01,
11. Starting with two preceding misses, extend the integer counts by
each possible pattern with its site multiplicity. Remember the current
pattern and cumulative reading difference. A hit increments the count
unless recovery suppresses a repeated hit. Sum the states with final
difference zero. The implementation packs polynomial coefficients with
exponent equal to elapsed pulses plus the difference. Each coefficient
is at most D, below the radix 2^368, so there are no carries.

Divide positive posterior integer weights wᵢ by their common divisor.
Write N for their sum. One achievable decision is the supported program
maximizing the weighted agreement sum over its row of R, divided by ND.
It can be selected before the fresh word is known.

For an unrestricted decision, each possible reading y on a fresh word
gets integer vote Vᵧ equal to the total weight of programs predicting
it. Let K be the largest vote. The Bayes accuracy is E[K]/N. This upper
bounds even randomized or nonphysical detectors with this information.
The mean sum of squared votes equals

    E[Σᵧ Vᵧ²] = Σᵢⱼ wᵢ wⱼ Rᵢⱼ / D.

Take m to be the smaller of the number of behaviors and the number of
possible readings, at most 49, or 25 for recovery only. If any behavior
has at least half the mass its answer always ties for or wins the
largest vote, so the achievable decision is optimal. Otherwise, for
K = k distribute the remaining N−k votes as evenly as possible among
m−1 readings. With (q,r) the quotient and remainder of (N−k)/(m−1),

    Σᵧ Vᵧ² ≥ g(k) = k² + (m−1)q² + r(2q+1).

On integers from ceil(N/m) to N the successive differences of g are
positive and nondecreasing. Thus linear interpolation is increasing
and convex. Jensen's inequality gives g(E[K]) ≤ E[Σᵧ Vᵧ²]. Invert by
integer search and rational interpolation. This bounds accuracy even
if predicting the winning vote would exceed the deployment budget.

For later decisions repeat both bounds in each cell of identical later
replies. Average over cells by their original posterior masses. Subtract
the early upper bound from the achievable later lower bound to bound
the advantage from below. The optimal value cannot decrease since a
decision may ignore the later replies. The opposite endpoints give
the upper bound on improvement.

## Separate check with a revealed walk

A different conditional experiment gives both decisions the entire
first generated walk. This choice was fixed before checking ambiguity.
Only the evaluator reconstructs this side information. The aggregation
mode and the second walk remain latent. Enumerate the second walk as two
halves, join on the seven opening sums, enforce the crossing transition
and include all clipping multiplicities. The opening pulses are isolated,
so their contributions are additive for both modes. Filter by each
remaining paid answer. Apply the same integer calculations. This
[reader](conditional.py) needs no supplied search results.

| Buyer | Optimal accuracy at 16 | Optimal accuracy at 32 | Possible gain |
| --- | ---: | ---: | ---: |
| Active | 94.093211–95.602020% | 99.145962–99.406034% | 3.543943–5.312823 pp |
| Passive | 86.139162–90.048675% | 97.129715–97.554742% | 7.081041–11.415579 pp |
| Coded | 62.900713–73.923315% | 94.051711–94.985947% | 20.128396–32.085233 pp |

These intervals apply only conditional on the particular revealed walks.
Averaging over the full conditional distribution of the first walk
would be required to turn this side-information experiment into a
marginal upper bound. The active comparison above instead uses the full
two-walk support directly.

## Scope and replay

The means weight each recorded changed history equally, including
singletons. They summarize separate conditional decision problems.
They neither estimate a population effect over new materials nor bound
realized scores on a fixed set of 512 words. Matched twins and buyer
histories need not be independent. The bounds quantify information
remaining after the stated acquisition choices. Other choices can change
them. Exact arithmetic precedes outward rounding of each reported
endpoint to eight decimal places. No inference uses the structured
scan distribution.

Run from the evidence directory with assertions enabled.

```sh
python -m unittest strata.test_conditional
python -m strata.active_bound
python -m strata.conditional
```

The default inputs are the sibling pilot archives. Passing a directory
of acquisition and exact-fit records instead reproduces the same output.
The [active results](active_bound.json) and [revealed-walk results](conditional.json)
list endpoints per history. The tests exhaust labeled clipped proposals
on small strips, check every allowed split in a four-column fixture,
compare the packed recurrence with direct integer counting, and exercise
dominant weights, disambiguation and rejection of incomplete records.
