# Structural information in the five-layer line

These are evaluator-side calculations on the mathematical prior. They use
no measured responses or goals. They assume uniform independent permutations
with no side information from seeds. In particular the finite public group
list and the public blind-schedule seeds tied to group index cannot be used
as keys to the device in this analysis. The results do not bound the realized
score on eight selected installations, authorize a gate or verify a solver.

## Equality and shortest probes

Normalize by the first silent bit, which identifies the global flip. Put
each minimal positive input in a pair of 30-bit masks (previous, current).
For Through the first is zero. For Staged split a route after layer two.
There are 3 × 2⁵ = 96 distinct routes. Each uses exactly five contacts.
No strict subset suffices. Delivery is the union of these conjunctions,
so equality on all reset words is exactly equality of these two-mask sets.

A missing term gives a separator using five contacts. Through timings can
be separated in one tick. Two Staged wirings require two because tick one
always gives zero. Different timings need one, using a Through route or all
contacts. For example with the identity permutation use masks 65 and
17043456 for consecutive parts of the straight route on track zero. Replacing
65 by zero changes Staged's second response on an identical current input.
Four total contacts never separate structural rules after normalization.

Each term witness also admits a certificate forcing the other rule to fail.
In that rule, ignore forced bits in the wrong time slot. If any layer is
empty, close its six contacts. Otherwise one edge occurs per layer, with
some adjacent mismatch. Close all four edges entering the two destinations
other than the earlier edge's destination, then both edges leaving that
destination in the next layer. This closes six disjoint from the witness.
No five closures suffice because the three straight and three all-offset
routes partition the edges. Enumerating the four internal reachable sets
gives 38 cuts of size six. Any blocking set includes such a boundary cut
of some size, as no edge leaving a reachable track toward an unreachable
one is open.

For checking already released structures use
`paths.separator(kind, p, other_kind, q)`, with timing names Through or
Staged and a sequence of 30 ordinary integer bit indices in layer, source,
offset order. A null result certifies equality. Otherwise the result gives
a shortest reset word, and two two-mask lists of forced on and off bits
for a last-tick witness. For a cross-timing case the positive side is
Through. Pad a short word on the right for an eight-tick order. The checker
does not test a compiler, controller, fitted sign or any wider grammar.

## Why the alias counts are exact

Ignore timing first. Every edge occurs in 16 routes. Two distinct edges
occur together eight times exactly when consecutive and incident along a
route. Indeed at layer distance h at least one, the count is 2^(4−h)
times the number of bridges of length h−1. Other counts are at most four.
This recovers the graph of immediate adjacency. Degree two identifies the
twelve end edges. At those ends positive pair count is precisely the
complete bipartite graph between the sides. Fixing one side fixes layer
order by graph distance. Each boundary is now visible as three components
of two incoming and two outgoing edges joined completely across that
boundary. These are the track names, free up to permutation.

There are six choices at the first interior boundary. The unique missing
connection from j to j−1 then determines the next permutation, and so on.
Interior edges are fixed by endpoints. At the first and last layers each
of six parallel pairs can still swap. Reversal, mapping edge (i,j,d) to
(4−i,−j−d,d) modulo the track count, doubles these aliases for Through
only. Staged exposes the first twelve edges by their timing.
`support.symmetry` constructs every listed symmetry and checks all terms.
The counts below divide 30! by the resulting common fiber size.

| Law | Aliases | Exact classes | Bits | First possible order count |
| --- | ---: | ---: | ---: | ---: |
| Through | 768 | 345381327880457107599360000000 | 98.1241 | 15 |
| Staged | 384 | 690762655760914215198720000000 | 99.1241 | 17 |

Calibration doubles the number of displayed functions for either law,
but the first response reveals that bit. The two anchors expose contacts
0 through 7 if the rule reads a single contact. Otherwise the 22 remaining
single contacts and all structural rules share the normalized answers.
Before calibration there are 60 displayed single-contact functions in all.

One extra order suffices for coarse identification. `paths.class_order()`
starts all open. A zero now implies Staged. In the next five frames close
a group of four among contacts 8 through 27. Also close 28 in groups
zero and one, and 29 in groups two and three. Through always fires on
these five frames because at most five contacts are shut. Each unresolved
single contact misses in a distinctive group or pair of groups, with the
last two frames encoding its low two bits. This resolves controls and timing,
leaving structural wiring unknown.

## Identification limits

Even granting timing, r discretionary orders have at most L = 2^(8r)
Through or 2^(7r) Staged transcripts. Every Staged reset loses a bit.
Condition on the buyer's independent random tape. Identical replies imply
the same next choice, so at most one of N equally likely functions can be
exactly identified per transcript. The optimal expected exact success is
the number of occupied leaves divided by N. A Cauchy bound on leaf sizes
gives mean survivor count at least N/L. At 16 orders Staged has at most
2^98 leaves, exact success at most .458787 and at least 2.1796 mean
survivors. At 32 this counting argument alone excludes neither law.

A three-bit reachable-set recurrence counts active masks by weight. Under
independent fair contacts activation probability is 680226255/1073741824,
about .63351. The Staged first tick is zero. At every later tick even an
exact repeat of the previous mask uses disjoint physical bits between
phases, so the same marginal applies. On independent successive masks the
two timings of one wiring disagree with probability .26527 approximately
by comparing two independent early reachable sets against one shared late
suffix. The common acceptance count follows by inclusion-exclusion on their
union. Repeated ticks agree. Including resets and both goal distributions
gives mean disagreement .23855.

For independent uniform discretionary masks the informative bits are iid
even in Staged, because a given frame's early and late contacts are disjoint.
For a transcript with h successes in k informative bits, its mass averaged
over orders is p^h (1−p)^(k−h). The expected fraction identified there cannot
exceed this mass or 1/N. Summing the lesser over all transcripts gives the
16-order upper bounds .989332 Through and .118366 Staged. This expectation
over random probes is distinct from conditioning on a particular schedule.

For an *independently fixed* schedule `fixed_capacity.py` works with individual
bit marginals. Through uses active counts by weight. For Staged, partition
contacts by membership in two consecutive masks and count how many of each
part can occupy the twelve earlier positions. Conditional on these counts,
the two phases have independent uniformly placed open subsets within their
own layers. A split reachable-set census gives exact marginal probabilities.
Remove constant bits. Assign any nonnegative integer weight to each remaining
bit's rarer outcome, here approximately three times its log odds against.
The total weight summed over all N classes equals N times the sum of weighted
rare probabilities. Distinct transcripts each consume at least one copy of
their weight. Count binary strings by total weight via subset sums, spending
the available weight on the cheapest strings first. This upper-bounds how
many strings could be occupied regardless of dependence between bits.

For seeds 82100 through 82107, the ranges of these upper bounds on exact
success at 16 are .493–.585 for Uniform Through, .378–.444 for Uniform
Staged, .201–.300 for Density Through and .160–.211 for Density Staged
(rounded). All 32-order bounds here are trivial. No conclusion of
constructive recovery at 32 follows. Do not apply the fixed-design bound
to orders selected using replies.

## From identification to mean accuracy

A conservative separation bound also applies to arbitrary predictions.
For any two distinct functions of one timing there are d ≥ 8 exclusive
terms in each direction. If adjacency differs, a pair count of eight
drops by at least four. Since single counts agree, the number containing
neither contact drops by the same amount. These two disjoint changes
require eight terms. With adjacency preserved only reversed Staged timing
can differ, in which case no terms coincide.

Condition on the five bits of one exclusive term being open. In the other
wiring any forced bits in the wrong phase do nothing. Fewer than five
effective bits can be extended to a five-bit nonpath by duplicating a
layer. Monotonicity and enumeration of all 142,410 five-bit nonpaths by
the reachable-set recurrence give conditional miss probability at least
r = 1294688 / 2^25. Let Z count active exclusive terms while the other
function fails. Its mean is at least dr/32. Given one such term, keeping
the other function false can only reduce the conditional chance that any
further specified bits are open. Exactly two other routes can differ in
just one edge, the parallel alternatives at the ends. Hence
E[Z²] ≤ E[Z](1 + 2/2 + (d−3)/4). Cauchy gives probability at least r/13
in each direction. The two functions disagree with probability at least
2r/13 on independent frames. For Staged keep just the 15/16 noninitial
fraction and the 4/5 expected independent transition fraction across the
two goal distributions. These margins also hold modulo a global flip,
since agreement is at least 2p−1 on independent informative ticks.

In a transcript cell of size m, two independent posterior draws differ
with probability 1−1/m. Their expected disagreement, even modulo sign,
is at most twice the mean error of any fixed prediction by the triangle
inequality. Averaging 1/m gives the optimal exact-class success rate.
Consequently even granting a later oracle sign to a locked predictor,
Staged mean accuracy at 16 is at most .998796 with arbitrary buying or
.998038 with independent uniform buying. Neither excludes the .95 target.
These statements concern independent fresh goals and no access to late
answers except for the global sign.

## Replay from the evidence directory

```sh
python -B -m unittest conduit.review.test_paths
python -B -m conduit.review.support | cmp - conduit/review/support.json
python -B -m conduit.review.fixed_capacity | cmp - conduit/review/fixed_capacity.json
```
