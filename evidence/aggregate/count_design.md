# Aggregate sensing limits and two open-loop controls

All results here concern a uniform subset of eight of the 1,320 ordered
distinct-role triples on twelve channels. The two fixed openings determine
the reporting orientation. The analysis conditions on the true mechanism
unless explicitly averaging across mechanisms. It uses no measured
development sources. Accuracy bounds concern the prior mean and a fresh
uniform eight-press trace. A particular small panel can exceed them.

## Sufficient statistics and witnesses

Write x for the final binary vector. In plain mode the response is
the dot product of x with the histogram of first roles. There are
C(19,8) = 75,582 possible histograms. Eleven independent singleton
readings plus the known total suffice.

Select has the unique Boolean multilinear expansion

```text
F(x) = sum_i L_i x_i + sum_{i<j} Q_ij x_i x_j
L_i = number of triples ending in i
Q_ij = multiplicity of unordered ab edge ij minus that of bc edge ij.
```

Singletons recover L and pairs recover Q. A nonzero Q is a direct
witness against every plain rule. If Q vanishes the behavior is plain.
An ordinary histogram admits a select alias exactly when its maximal
entry is at most four. Necessity follows from equality of incident
edge counts, which gives identical first- and last-role histograms.
No triple uses the same channel in both roles. For sufficiency sort
the eight histogram entries expanded into channel names. Pair the first
four with the last four in order. Each pair has distinct endpoints.
For each pair use two opposite triples with the same middle role,
choosing a fresh middle distinct from the endpoints. Their sum is the
sum of the endpoint bits. Under the ordinary prior the alias probability
is 0.997981, obtained by subtracting the disjoint events that one
channel occurs at least five times.

Store remembers the value of a at the last press activating b, default
zero, then gates by current c. With earlier masks zero, set the
penultimate mask to {a,b} and the final mask to {a,c}. Only (a,b,c)
contributes. Current writes need three distinct active channels and
the opposite orientation is overwritten. The 1,320 such readings
recover every named triple indicator. Replacing the penultimate mask
by zero gives zero, excluding both static alternatives when the first
reading was positive. A nonzero singleton with zero history excludes
all stores. Consequently agreement on **all** legal four-press queries
implies agreement at eight presses, including comparisons across modes.

A short adaptive diagnostic uses eleven different singleton finals
with the penultimate mask all ones. This gives the first-role histogram
for plain and the last-role histogram for select and store. Infer the
twelfth by the total. Repeat one positive channel with all prior masks
zero. Only store changes. Including the opening this costs fourteen
runs. It identifies neither all roles nor an invisible select alias.

## Information limits

Let U = C(1320,8) and B = 9^14. The store prior has 67.600709 bits.
Fourteen informative scalar counts permit at most B leaves even with
adaptation or independent randomization. At 16 runs, exact store
identification probability is at most p = B/U = 1.022243e−7. Guessing
the histogram of *unordered* triples has probability at most
r = 6^8 p = 0.171698 because each such class has at most 6^8 members.

For select, the following constructive refinement bounds the entropy
lost in mapping a named subset to (L,Q). Let D be the canceled multiset
of unordered edges, of size d = 8 − sum of positive Q. There are at
most 66^d choices. Its expected size is at most 56 × 20/1319 by
counting matching positive/negative edge pairs on distinct triples.
D and Q specify both eight-edge multigraphs. Orient negative edges
toward c using the prescribed histogram L. This determines all
center counts B_j, so the positive edges can also be oriented toward
their prescribed centers. For either graph with cycle rank R, choosing
the nonforest orientations leaves at most one solution by stripping
leaves. Parallel copies can be numbered in a fixed order. Each R is
bounded by the number of cycles including parallel pairs, with mean at
most

```text
C(8,2) 19/1319 + sum_{k=3..8} (12)_k (8)_k 20^k / (2k (1320)_k)
= 0.860466 rounded up.
```

Here (m)_k is the falling factorial. The factors count simple undirected
cycles, assignments of sampled triple positions and choices of an
ordered triple on each required edge. Finally pair the two oriented
edge lists at each center. There are at most product_j B_j! choices.
The expected base-two log of this factor is at most the mean number
of center collisions, C(8,2) 109/1319.

Choosing uniformly among those successive options assigns each named
subset a refinement weight at least 2^(−Z), where Z is the sum of the
three log bounds just described. Invalid options can be discarded.
The weights sum to at most one per signature. Thus the conditional
entropy is at most E[Z] ≤ 9.167270 bits and select behavior entropy is
at least 58.433439 bits. Each signature has at most 2^t named members
with Z ≤ t. Markov's inequality on the other members gives signature
identification probability at most E[Z]/t + 2^t B/U. At t = 18.5
this is s = 0.533426 rounded up.

### Exact fresh counts at 16

A nonzero multilinear polynomial of degree k on independent fair
binary inputs is nonzero with probability at least 2^(−k). Fix all
coordinates outside a maximal degree monomial. At least one of the
remaining assignments is nonzero. Select differences have degree at
most two. For store, condition on the first six presses. With remaining
masks z,y the coefficient of z_a z_b y_b y_c is minus the difference
in the presence of (a,b,c). The shared channel b is unique. Thus any
distinct subsets disagree with probability at least 1/16. If the
unordered histograms differ, fix all but the last press. A nonzero
cubic coefficient gives at least 1/8 disagreement.

A fitted graph from the true family therefore has store count accuracy
at most 1 − (2−r−p)/16 = 0.885732 rounded up, and select accuracy at
most 1 − (1−s)/4 = 0.883357 rounded up. An arbitrary predictor has at
least half the error lower bound, since two independent draws from
the conditional posterior can disagree only if at least one differs
from that prediction. These bounds are loose. They make no assumption
about how expensive inference is.

### Thirty informative runs

The 9^30 bound is vacuous here. For a fixed row activating k triples,
the exact response law is hypergeometric. Enumerating all k gives at
most 2.540431 bits per fixed query. Under iid masks store averages
2.137954 bits. Subadditivity leaves at least 3.462086 bits expected
uncertainty even at 32 runs with that random design. Adaptive sensing
can change the conditional response law, so this last argument applies
only to independent designs.

The finite calculation in `count_bounds.py` counts all 2^48 queries.
For h channels active on the last press, h(h−1)(h−2) triples write and
fire immediately. Group the other channels by the last earlier press
setting each one. Scan those presses backward. For a group of m centers,
let i be the number of present marks from the h final channels and j
the number from centers already seen later. The m centers add
m[(h−1)i + h(m+j−1)] firing triples. The unforced earlier bits give
independent binomial multiplicities. The test suite checks the second
moment against a separate two-indicator transition calculation.

## Two legal fixed controls

`count_design.design()` and `count_design.paired()` return 30 tuples
**after** the mandatory two openings. Take the first 14 for the short
budget. Neither uses answers, hidden assignments or the actual
mechanism. The blind method forms a bank of 1,536 queries with uniform
and denser histories. Each row of the sensing matrix indicates which
individual triples fire. Center each row. Greedily maximize the product
over mechanisms of the residual squared lengths after projecting out
previous rows. This is the product of determinant gains and puts equal
weight on the three log gains. Drop the plain factor after spanning all
eleven histogram directions. Passing a mechanism name instead is a
separate diagnostic with disclosed class information.

The paired control uses eleven orthogonal balanced masks from quadratic
residues modulo 11, then their complements, then eight contrasts after
a channel rotation. Histories are fixed before any responses. For
select, subtracting complementary replies isolates the first- plus
last-role linear component. Adding them measures the quadratic cuts.
Both menus span the entire plain histogram after eleven questions.

`count_geometry.py` scores an auxiliary linear prediction criterion,
assuming the correct mechanism at readout. For a uniform eight-subset,
the covariance of its indicator vector on the centered subspace is
8(N−8)/(N(N−1)) times identity with N = 1320. The expected squared error
of the best linear estimator with intercept is this factor times the
expected squared norm of the centered goal row outside the acquired
row span. The goal second moment is computed exactly from the overlap
of each pair of triples, evolving the two memory bits for seven steps
then measuring their joint response. Linear error is not exact-count
accuracy and says nothing about freezing a learned representation.

| Fixed menu | Select 16 | Select 32 | Store 16 | Store 32 |
| --- | ---: | ---: | ---: | ---: |
| Blind | 1.251 | 0.787 | 1.041 | 0.889 |
| Paired | 1.179 | 0.763 | 1.098 | 0.941 |
| Mean of eight iid menus | 1.314 | 0.891 | 1.147 | 0.991 |

`count_alias.py` compares all 870,540 distinct two-triple sums at 32.
It packs pair readings by bitwise OR and AND and checks complete
functional classes separately. The blind menu separates all 837,276
select pair classes. This does not imply separation of eight-triple
sums. Store still has 3,122 pairs with a competing pair. At least
1.61% of store subsets are ambiguous under this blind menu, and at
least 14.30% under the paired control. For each tied pair fix one
replacement. The sufficient event includes the original pair and
excludes all replacement-only atoms. Its probability is between
C(N−4,6)/U and C(N−2,6)/U. Bound intersections by requiring the union
of the two original pairs, of size three or four. Counting these using
the graph degrees gives both the two-term inclusion-exclusion bound
and a second moment bound. These are specific to the two fixed menus.

For standalone replay use a single BLAS thread from this directory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest test_count_design
python count_bounds.py | cmp - count_bounds.json
python count_geometry.py | cmp - count_geometry.json
python count_alias.py | cmp - count_alias.json
```
