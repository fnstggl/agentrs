# Finite worksheet decision bounds

`frontier.solve(bank, masses=None, height=24, cap=300000)` accepts a
sequence of (law, comparisons, leaves) triples, optionally followed
by a coding bit. Its outputs always describe **only the supplied
bank**. The default gives each entry one vote, including repeated
names. Positive integer masses specify other relative probabilities.
A complete result certifies the decision calculation on that bank.
It does not establish completeness of a search or representativeness
of an inverse sample. On a resource stop quality is unknown.

## What can improve on a compatible tree?

For fixed paid observations and a new row let p(v) be the posterior
mass of all programs giving value v. For expected cell accuracy, any
predictor scores at most the expectation of max p(v). This is attained
by taking a most probable reply separately on each input when prediction
is unrestricted. Among the supplied programs the optimal choice instead
maximizes the expectation of p evaluated at its own reply. The difference
is the largest possible improvement over that choice, including by a
learner with independent training samples from the same known prior.
It need not be attainable under a size or representation constraint.
These quantities do not optimize whole-workbook success.

A behavior with mass at least one half is always pointwise optimal,
so in particular a complete support with one or two behaviors has
zero gap. Aggregate the probability of aliases before applying this
test. Three or more behaviors can leave a gap even if one chooses
the best compatible tree with exact knowledge of its future mean.
The same logic applies under interventions, provided that the test
input distribution and available observations are respected. An
intervention can change which behavior is optimal. With more purchases,
one can also change the posterior itself.

## Conditioning

Adaptive questions chosen by the visible past and independent coins
give the same likelihood factor for every compatible deterministic
program, conditional on the recorded questions and replies. Only
passive observation of those records is assumed. A side channel about
a source or a query directed by private knowledge changes this argument.
For the primary equal-weight current and history law, give one unit
to each named compatible tree if the full support is available.
For the equal five-class prior after decoding, write N = 56P7 × 8!
for the number of ordered trees per law. A compatible single-column
name has relative mass N/8 plus another 2N if its index is zero,
representing the matching fixed sentinel. A partial search or a
subsample with a known full count still requires a separate error
analysis. Exact evaluation of an unrepresentative subset cannot bound
what could be gained on the full prior.

## Calculation

At row t starting from zero, a given reference is zero with probability
4^(−t), otherwise uniform on 1, 2, 3. Conditional on t all eight
references are independent of each other and of the uniform current
row. Averaging the marginals before multiplying would introduce a
different joint law. Every reference vector is possible after one
preparation row. Therefore inequality of two current-plus-reference
functions gives a legal separating workbook. Equality proves agreement
for all worksheets of every length.

The reader builds ordered four-way decision diagrams for the sixteen
variables, sharing identical subfunctions and dropping redundant
queries. The same ordered diagram represents equal functions.
For each reachable tuple of diagram nodes, propagate a polynomial
counting partial assignments by their number of zero reference
coordinates. A skipped current variable multiplies by four and a
skipped reference by 3+z. If height is H, each complete assignment
with j reference zeros has integer weight

```text
sum over t = 0..H−1 of 4^(8(H−1−t)) × ((4^t−1)/3)^(8−j)
```

over the common denominator H × 4^(8H). Summing terminal votes gives
the optimal unrestricted and best single-bank fractions exactly,
including a check on total mass. The pair-disagreement output uses
two independent draws with replacement from the same weighted bank.
The work allowance counts input graphs, unique decision nodes, unique
conditional compositions and the number of coordinates in newly
reached joint tuples. This is a cap on abstract states. Input
validation, ordering, arithmetic and allocation have additional costs.

## Existence and collapse

`frontier_check.py` is an isolated synthetic demonstration. It
recreates two independently seeded current examples outside the
development schedule after a preliminary search for a positive gap.
No reported frequency or live predictor is inferred from these
fixtures. It enumerates all compatible named trees directly by
partitioning each remaining set of possible leaf columns between
children of each unused split. A partial subtree can be discarded
if some assigned row has no matching column in that subtree.
The complete current answer check then visits all 65,536 rows.

The first fixture has one compatible tree. The second has exactly
three, no compatible history or simple program, and expected correct
numerators 194,592, 195,360 and 195,456 over 196,608. The unrestricted
numerator is 195,504, a gain of 1/4,096. A single additional sheet
using two contrasting rows separates all three. The calculation is a
diagnostic and does not deploy a voting ensemble.

Run from the evidence directory, adjusting the package prefix if
installed elsewhere.

```sh
python -m unittest worksheet.review.test_frontier
python -m worksheet.review.frontier_check | cmp - worksheet/review/frontier_check.json
```
