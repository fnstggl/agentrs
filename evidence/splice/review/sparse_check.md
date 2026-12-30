# What the sparse purchases establish

This internal review covers the sparse arm of [measurement](../measurement.md).
It directly invokes the submitted learner. It reconstructs its choices from
the paid stream using reset columns as packed integers, a bit for each
deviation from reset and forward simulation of every terminal in parallel.
The reader regenerates the public mechanisms and probes. Its rotating
instrument uses an explicit one-step probe flag. It checks the complete
sparse rows of [paid.json](../paid.json), including ordered purchase hashes,
all accounting, first failing capacity, repairs, calibration, graph bytes
by digest and final judgments. The published repair count includes a
refutation that led to a failed rebuild. Here `repairs` counts completed
rebuilds only.

From the evidence directory run

```sh
python -m unittest splice.review.test_sparse_check
python -m splice.review.sparse_check | cmp - splice/review/sparse_check.json
```

The 46 cases cost 52,505 fresh scalar calls and 1,353,284 events.
There were 296 completed repairs. Ten runs hit the register cap, seven hit
the slot cap, 28 were exact and one returned an incorrect model. This is
a method check. It does not verify the other acquisition arms or compare
training efficiency.

## A progress guarantee

At the chosen adjacent disagreement, the substituted test must disagree
with its old literal or signed representative on the new history and
terminal. That pair could not be present already. The history is nonempty
because the reset column for **every** terminal was measured. Bisection
only needs endpoints that disagree. The intervening sequence can change
sign many times.

For a test q, normalize its reset column by its first bit. Append one
bit per sampled history and terminal indicating whether that terminal
disagrees with its own reset value for q. This signature agrees exactly
for tests equal up to a common sign on the sampled coordinates. An
all-zero deviation part is a measured literal. After refuting a literal,
the new test differs from every old nonconstant representative on at
least one old deviation and now differs from its own reset. After refuting
an alias, it already had a nonzero deviation and now differs from its
only possible old partner. The old tests remain distinct because all
coordinates are preserved. The refuted test is proposed again as an
extension of a retained test or of the empty tail. Every successful
refinement therefore increases the register count by at least one. This
requires deterministic reset responses, no noise and unchanged past
readings. The number of repairs is bounded by the number of true
nonconstant signed suffix classes. A capacity stop can occur earlier.

## Checking all inputs

For each terminal separately, traverse reachable triples of actual
instrument state, register number and decoded bit. A distinguished wire
carrying zero supplies literals. The traversal goes **forward** from
reset. Each output or update on a fixed event depends on at most one
old wire, so every propagated triple has a concrete reaching history.
Conversely every actual wire value on every history enters the closure
by induction. This proves the output check without assuming independence
of registers. The [symbolic D01 checker](suffix_check.md) verifies that
the reloaded instructions implement these unary dependencies. Tests
compare this projection to the full state product for all 256 two-state
tables and decoders on three events, including inverted calibrations.

There is also a finite sufficient validation bound for these learned
graphs. Every retained test q has every nonempty tail retained. At each
tail the corresponding rule selects its own unsigned register. Thus a
model response to hq is exactly the decoded value of that register after
h. A false local rule on terminal i is witnessed in a reachable instrument
state. With at most n states, some history h reaching it has length at
most n−1. The true responses on hxq and on the implied test hq′ (or
a calibrated literal) violate the rule, while the predictions obey it.
At least one prediction must be wrong. Consequently testing all positive
words through length n plus the longest retained test suffices, taking
that maximum as zero with no registers. This can be prohibitively costly.
The actual 128 probes do not guarantee such coverage.

## Two indistinguishable purchase streams

Generic 10 fits all 470 purchases after three repairs. On terminal 2 the
model predicts zero on `202` and the source answers one. Exact closure on
the actual source requires seven registers and four slots. The learner
used five and four.

As a post hoc check replace only terminal 2 with a four-state responder
whose state-major destinations are `[1,0,3,1,1,1,3,0,3,2,3,1]` and labels
are `[1,1,0,0]`. The reader observes the same ordered purchases and answers,
work counts, edits and graph. This alternative answers zero on `202`.
Both named graphs have the same probability under the specified generator.
Their behavioral classes need not have equal posterior mass. No method
using only this transcript can guarantee the correct answer on both.

A second isolated witness accepts only `00` and otherwise rejects. The
128 public probes miss it. The learner spends 129 calls including the
one-letter closure and returns constant zero. Supplying the missing
probe in a separate test repairs the model. Both extra checks are
excluded from the 46-case totals.
