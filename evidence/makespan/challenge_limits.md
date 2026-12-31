# Why universal recovery by 16 is unlikely

These bounds apply to correctness on **every** permitted long word
under the stated population prior. They give no bound on the hit rate
on 128 sampled goals. [The combinatorial reader](challenge_limits.py)
computes [the terms and finite signatures](challenge_limits.json)
without the fitter or pilot cases.

## Behavioral equivalence

For Coupled, put a conflict between distinct types whenever their
machine pairs intersect. A job starts at the maximum of the finishes
of all earlier conflicting jobs, including repetitions of its own type.
This follows by induction because appending cannot decrease a machine's
release time. Consequently the complete behavior depends only on the
conflict graph. Two jobs with positive durations distinguish a conflict
from no conflict. A valid length-14 witness repeats the first type
twelve times at duration one, then runs first and second at duration
eight. The two possible totals are 56 and 40.

For Handoff, take two types with pairs (a,b) and (c,d). There are seven
possible equality patterns. For both orders of the types, submit the
first type twelve times at duration one. Follow it by the first and
second types with durations (8,8), (4,8) and (8,4), respectively.

| Equalities | First order | Reversed order |
|---|---|---|
| None | 28, 20, 28 | 28, 20, 28 |
| a=c only | 36, 32, 28 | 36, 32, 28 |
| b=d only | 36, 28, 32 | 36, 28, 32 |
| a=d only | 28, 24, 28 | 44, 36, 36 |
| b=c only | 44, 36, 36 | 28, 24, 28 |
| a=c and b=d | 36, 32, 32 | 36, 32, 32 |
| a=d and b=c | 44, 36, 36 | 44, 36, 36 |

The six components distinguish every pair pattern. Together they
determine all equalities on the 48 operation positions, so two full
assignments have identical long behavior exactly when related by
machine renaming. The analogous short tests use only two jobs, with
durations (1,1), (1,2), (2,1). The finite checks test both tables.

## Number of distinguishable histories

Fix all randomness apart from the machine assignment, including the
display, noise at every purchase and any internal random tape. For a
nonempty order the integer terminal time lies between twice its longest
duration and twice its total duration. A legal query of length at most
ten has at most 145 different answers. For Coupled the times are even,
giving at most 73. An empty query has one answer. The first two fixed
orders carry no grouping information. Adaptive histories through 16
are thus bounded by the 14th power of the appropriate branching factor.

Different behaviors have some long-word clean prices separated by at
least one unit. Since the tolerance is 0.45, a single prediction vector
cannot be correct everywhere for both. Handoff therefore has probability
of universal recovery at most 145¹⁴ × 8! / 56²⁴, about 8.094 × 10⁻⁸.
This bound allows arbitrary learning algorithms and unlimited computation.
Information from independent prior installations can be fixed in the
same conditioning argument.

## Coupled graph aliases

Reversals are invisible, so count 28²⁴ equiprobable lists of unordered
edges. Repeated edges and nonisomorphic graphs can have equal behavior.
For example a triangle and a three-edge star both have a complete conflict
graph. Restrict first to the following good assignments. Their underlying
simple graph is connected, has at least 13 edges, and no two distinct edges
have identical closed neighborhoods in the line graph.

Collapse equal closed neighborhoods in the labeled conflict graph.
For a good assignment these classes recover exactly the copies of
each simple edge. The simple graph has a vertex of degree at least four.
Any maximal clique of at least four edges in its line graph must be a
full star. Indeed, a pairwise intersecting family not sharing a vertex
can have only the three edges of a triangle. Given a known star and one
of its edges e, the closed neighborhood of e outside the known star,
together with e, gives the full star at the opposite endpoint.
Connectedness propagates this reconstruction throughout the graph.
Thus at most 8! good assignments can realize each behavior.

Use a union bound for the remaining assignments.

* A disconnected graph has an unbridged cut of size j versus 8−j,
  with 1 ≤ j ≤ 4. Sum binom(8,j) × (28−j(8−j))²⁴, counting complementary
  cuts of equal size just once.
* For precisely k occupied unordered pairs, choose those k and count
  onto assignments of 24 labels by inclusion-exclusion. Sum through k=12.
* Two distinct edges with equal closed neighborhoods must share a center.
  Their other two endpoints have no edge to the five outside vertices.
  There are 8 × binom(7,2) center-and-endpoint choices. For each, forbid
  ten pairs and require the two incident edges. This gives at most
  18²⁴ − 2 × 17²⁴ + 16²⁴ lists per choice.

Dividing by 28²⁴, these three contributions are about 0.008069,
0.007841 and 0.002301. The good-assignment contribution is at most
73¹⁴ × 8! / 28²⁴, about 0.0000913. The resulting upper bound on
universal recovery by 16 is **0.018303**. It does not preclude
recovery on an individual installation or at the larger budget.
