# Independent resolver pilot checks

The pilot has 160 tapes from four buyers, 960 refits of the true executable
and 2,560 exports at the two locks. Both competing engines were assessed
on all buyers. All 491,520 long predictions agree with separate D01 execution
and rule interpretation. No eligibility failures appeared. Maximum pilot
graph size was 1,756 bytes, 90 nodes and 12 cells. Frozen results stay equal
to those at 16 because the head only rereads the empty reply.

The challenge buyer and challenge projection earned Q of 0.95074 and 0.96501
on Choose at 16 and cold 32. Revise reached 0.94301 and 0.95858. Of eight
groups, zero passed the 104-hit threshold by 16 on either law. At 32, six
passed on Choose and three on Revise. The oracle achieved perfect scores
throughout. These comparisons are development results.

## What was checked

* The readback verifies group order, random supports, shared routes, initial
  coding, exact fixed orders, prefix hashes, bills and paired histories through
  first divergence. It independently emits canonical nodes, executes them with
  the earlier `aliases.review.reference` interpreter and compares flags with
  the first eligible key and its last appearance. This covers the two stopped
  schedules' full semantic histories. There is no separate machine snapshot
  comparison. The earlier `bitcost.review.meter` utilities check recorded costs.
* The integer reader treats a triple of mismatch bitsets as impossible if
  their intersection is nonempty. Otherwise their parity identifies precisely
  the observations with one mismatch. Multiply by two per one-mismatch,
  three per zero-mismatch and the number of label permutations. Accumulate
  position pairs and diagonal counts separately with 128-bit integers.
  At 32 the largest possible joint numerator is at most
  9 × 5 × 120³ × 3³², well within range. The resulting four-family mass,
  evidence, MAP ties, positive counts and 241 by 241 moment hashes agree.
  The prior conditions only on orientation and each case's own observations.
  Repeated questions each supply a fresh draw. A policy adapted to those
  replies introduces no further likelihood factor about the hidden support.
* All 1,240 information decisions match when rebuilding 317,440 offers and
  their rankings. Divided mass is 9/2 times the posterior probability of
  a positive then negative vote from independently drawn positions. All
  forecast and work checks pass. The challenge buyer was checked separately
  at 1,240 orders by scoring all 2,447 permissible nonzero flag patterns
  for the recorded format order and comparing with the expected change in
  risk across the two updated means. The largest gap is below 2e−16.
  Generation and ranking of other format orders were not replayed.
* The Gram reader counts format sequences with neither, left, right or both
  choices made. A subset of the last state still refers to the same token.
  In a mixed pair this equality disappears on any later occurrence of the
  common format. Otherwise both always refer to the same token once they
  agree on a format. Conditional on the sequence, the product of the two
  selected independent fair flags has expectation 1/4 for different positions
  and 1/2 for the same one. This gives exact integer numerators for all 2,048
  by 2,048 Gram entries before division. Tests exhaust lengths 1..3 for three
  formats with every flag combination.
* All seven original choices, profiles and charges agree. A secondary
  calculation preserving the specified binary64 operation order recovers
  all 1,280 coordinate traces. Computing the Gram by integer counting before
  division changes tie decisions in 82 traces and one individual start's
  objective by over 1e−10. No winning risk changes by over 1e−10. The
  challenger has 320 converged programs. Each was checked against all
  replacements of any pair of its votes within 2e−12 using a separate lower
  bound by support size, verified against every dictionary entry. This
  covers single replacements as well. It gives a local optimality check.
  The eight start trajectories and pruning counts were not regenerated.
  All timings and memory figures use recorded measurements.

## Ambiguity

The unrestricted Bayes forecast for the population prior is the posterior
mean. Its expected excess squared loss against the unknown clean probability
is the posterior variance, integrated by the Gram. This excludes independent
noise in a realized response. The increase from deploying a particular graph
is the squared distance from that mean. The following are means of those
conditional quantities across the eight recorded prefixes in each changed
law on challenge purchases. The prior supplied to prediction still pools
all legal laws. The range counts positive explanations after merging
permutations of versions, preserving separate family labels.

| Law | Prefix | Positive range | Mean variance | Added challenge loss |
|---|---:|---:|---:|---:|
| Choose | 16 | 3,690–104,941 | 0.04310 | 0.00786 |
| Choose | 32 | 202–11,768 | 0.02747 | 0.00578 |
| Revise | 16 | 21,108–154,812 | 0.04775 | 0.00878 |
| Revise | 32 | 1,716–18,291 | 0.03204 | 0.00619 |

The receipt distinguishes analytic goal risk, conditional risk on the fixed
128 words and realized error of the mean. These estimates require neither
hidden route inference nor validation to select a graph. They do not bound
realized scores, another buyer's evidence or a law-conditioned prior.

## Reproduce from the evidence directory

Use a single CPU thread. The binary is temporary. Omit `-mpopcnt` on platforms
without that CPU instruction. Byte comparisons depend on the numerical stack.
The second readback invocation yields `readback_extra.json`, and each other
reader prints JSON named after its module.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export RESOLVER_REVIEW="$(mktemp -d)/counts.so"
g++ -std=c++17 -O3 -mpopcnt -shared -fPIC resolver/review/disagreements.cpp -o "$RESOLVER_REVIEW"
python -B -m unittest resolver.review.test_resolver_read
python -B -m resolver.review.readback
python -B -m resolver.review.readback resolver search-challenge challenge-passive challenge-info challenge-coverage challenge-challenge
python -B -m resolver.review.belief_read "$RESOLVER_REVIEW"
python -B -m resolver.review.geometry_read "$RESOLVER_REVIEW"
python -B -m resolver.review.order_read "$RESOLVER_REVIEW"
```
