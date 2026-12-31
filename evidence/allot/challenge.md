# Conditional integer search for allocation comparisons

This independent conventional rival was developed on synthetic examples.
Its public inputs are ordered byte pairs and measured displays. It receives
no key, rule, hidden count, learner predictions or evaluation examples.
It uses the stated mechanism families, support of the integer prior, price
and noise laws, deployment head and distribution of future lists.

```sh
g++ -O3 -std=c++17 -shared -fPIC allot/challenge.cpp -o /tmp/allot-challenge.so
export ALLOT_CHALLENGE_LIB=/tmp/allot-challenge.so
python -m unittest allot.test_challenge
g++ -O2 -std=c++17 allot/test_challenge.cpp -o /tmp/check-tallies
/tmp/check-tallies
```

`probe(ask)` purchases the two required openings and 30 new probes.
`fit(x,y)` uses only the supplied chronological 16 or 32 observations and
returns one law and two integer vectors plus its work. This fitter targets
the buyer's structured tapes. A general pair of lists outside this form is
rejected. Use one CPU thread and the same compiler and C++ library for
deterministic replay. The final calibration is performed externally.

## Experimental design

After commissioning, repeat one request six times. Split the slots into
three runs of distinct types with multiplicities one, two and three in any
order. All four count mechanisms return the weighted sum of the three
compatibility bits. With fair independent bits there are seven possible
results and 2.75 bits of entropy. Only count three is ambiguous. The two
possibilities are complementary. Conversely one repeated slot with three
request runs gives the same sum under Flexible and both static mechanisms.
Under Queue it gives the length through the last run before the first
incompatibility. This reveals direction, using an ordered prefix even
when the other measurements have the same sums. An intervention is useful
only to the extent that the participating latent comparisons are uncertain.

A single comparison for byte pair (r,s) is the nonnegative sign of a
16-term integer sum. Its signs are the complemented request bits and
the unchanged slot bits. Given ordered compatibility, the numerical
weight vectors need not be unique. Positive integer rescaling within
bounds is one exact equivalence. Even a noiseless oracle with prices and
changed law supplied can distinguish at most 2 times 7^(n−2) response
paths in n purchases, against 129^16 integer vectors. The same bound
applies conditional on a fixed random tape under feedback. This is a
limit on exact vector identification only. It says little about success
on longer orders. If a slot distinguishes requests, a blocked request
followed by a feasible one separates Queue and Flexible with that one
slot. If all requests have identical feasibility at each slot, those two
laws agree on every list.

## Posterior approximation and buying

* Orient by the empty display. Conditional prior weights are 2 for its
  matching aligned control and 1 each for Binding, Queue and Flexible.
  This drops the extreme tail in which noise reverses the empty sign.
  Include all 49 binding combinations. Draw 4,096 integer vectors per
  changed law, every coordinate uniform from −64 to 64.
* Maintain each vector's implied count history. Use Gaussian regression
  sufficient statistics for the offset and slope, eliminating the offset
  and integrating the slope with the stated bounds. The intercept bound
  enters approximately through a marginal Gaussian factor. The all-zero
  design ignores that factor. Resample separately within each changed
  law by incremental likelihood, retaining an estimated mixture weight
  for each law. Resample the static options only when drawing predictions.
  Counts remain latent and are never provided by a setup.
* A conditional move changes one coordinate or two coordinates together
  by an integer distance along a signed line. The box and unambiguous
  literals intersect that line in an interval. Each required failure
  means integer margin at most −1. For a stopped prefix leave later bits
  free. For an ambiguous sum allow either complementary triple. Draw from
  the interval and reject if any ambiguous triple fails, staying in place
  after six failed attempts. Every starting point on a feasible line has
  the same proposal interval and feasible subset, so this capped transition
  preserves its conditional uniform distribution. The probe uses 32 line
  updates per resampled vector and a fresh fit uses 44, with independent
  random seeds. Finite resampling can lose feasible count histories.
  Line updates can also mix slowly across disconnected regions.
* For each anchor on either side, propose five triples from random bytes
  or near the current mean boundary. Use 256 joint draws to rank them,
  refine single choices in the top twelve, and score up to 96 distinct
  finalists with 1,536 draws including the first 256. The score is natural
  count entropy, plus 3.2 times information about the mechanism class,
  plus 1.8 times the fraction of variance in unit weight directions
  explained by the result. A tiny endpoint bonus favors calibration after
  uncertainty collapses. The entropy calculation ignores overlap between
  noisy prices. Initial synthetic runs using entropy and a weaker law
  bonus alone often left Queue poorly localized. The angular term and
  more sampling were added during engineering.

## Selection and limitations

The fitter draws 1,024 joint hypotheses and uses 1,280 synthetic future
lists for a planning calculation. Bounded Gaussian draws for prices use
up to twelve attempts then a clipped fallback. Evaluate every static
choice and include changed laws with estimated mass at least one part
per million. Try sampled weights, rounded directional means at multiple
scales, shrinkage toward the ordinary mean and five rounds of coordinate
edits around the best dynamic candidates while a dynamic leader remains.
Each candidate receives its own paid-data ridge fit. Maximize the number
of predicted clean totals within 0.9 using sorted planning values and
binary searches. Break ties by paid squared error, then model order.
A selected vector can disagree with some individual paid counts.
Only that single vector pair and count law are deployed.

Work fields include likelihood updates, resampling and parent counts,
line steps and rejected proposals, offered and skipped probes, entropy
and prediction counts, candidate duplicates, synthetic planning work,
edits and fresh heads. The recorded hits and total are internal planning
quantities. `complete` stays false. No exact posterior, timing or gate
claim follows from these checks.

Four Python tests cover framing, active purchases, control calibration,
the tally identities, fresh fits and counters on invented records.
The native test compares the optimized bit recurrence and queue logic
against a separate two-dimensional dynamic program on 12,000 synthetic
goal tallies. It checks 102,400 preserved conditional counts and 3,216
ambiguous constraints, including rejection and motion on the integer box.
