# Information and representation limits for denied reservations

These are feasibility calculations before examining any study outcomes.
All probabilities condition on a known structural mechanism. The openings
fix display orientation and convey no pair information. A result about
exact recovery of an input-output law does not give a comparable bound
on average decision accuracy.

| Fixed sessions on the uniform prior | Most bits per unopened session | Necessary total for universal recovery, including openings |
|---|---:|---:|
| Reserve, unrestricted | 6.473213 | 17 |
| Fill, all distinct | 4.407461 | 25 |
| Fill, unrestricted | 8.622963 | 14 |

The information column rounds up. The totals are necessary conditions.
The nonadaptive bounds do not apply after a buyer conditions its next
word on measured replies. See [Mix](mix.md) for the implementation and
its three-session identification of the broad mechanism after the
openings. The distinguishing step does not identify the role assignments.

## What the two laws reveal

View pairs as edges, retaining distinct labels on parallel copies.
Reserve accepts forests. A cycle has no spare and a tree can assign
away from any single deleted vertex by rooting there. Fill accepts
pseudoforests, one possible cycle per component. Each unicyclic
component can assign around the cycle and out along the branches.
A component with more edges than vertices fails by counting. These
are matroid independence tests, graphic and bicircular respectively.
Equivalently Fill rank follows from maximum matching to the endpoints,
a transversal matroid. Refusal does not affect subsequent rank.
All examples of short words below can be padded by idle to fourteen.
For twenty-four nonidle tokens the separating bit is preserved under
any nonidle suffix.

In Fill doubling a role after earlier doubled roles consumes exactly
the fresh endpoints outside the previous union. Hence a,a,b,b reveals
whether a,b meet. For three mutually incident pairs the alternative
to all sharing one bench is a triangle. An additional c after these
four tokens succeeds for a star and fails for a triangle. These tests
recover every bench star of size at least two. For each intersecting
pair include precisely those other edges forming a star with it. A
missing endpoint is a private leaf. Add isolated vertices up to ten.
Consequently Fill behavior identifies the whole assignment up to
bench renaming. There is already genuine joint evidence in Reserve
on three edges, since a triangle refuses its third arrival.

In Reserve a basis plus its fundamental circuits determines all
answers. Take an admitted spanning forest B. For e outside B, testing
B minus b followed by e detects whether b lies on the forest path
between e's endpoints. Forest edges give the coordinate basis for the
binary incidence columns, and these paths give all other columns by
XOR cancellation of interior vertices. Thus two legal rules with
different behavior have a separator of at most ten tokens. Test B
first, then B plus each other edge to check maximality, then the path
tests. This describes an equivalence check on supplied candidates. It
does not fit all the tests into the paid cap.

## The ambiguity of the undirected representation

Discard isolated vertices temporarily. The Reserve representation is
unique exactly when the remaining graph is three-vertex-connected.

* In a two-connected graph, incident edges share a circuit, by joining
  their far endpoints while avoiding the common vertex. This makes the
  circuit system connected by chains. A graph with disconnected support
  or a cut vertex has separable circuit classes. Consequently equivalent
  graphs of a three-connected graph must have connected support of the
  same size, one more than the observable rank. Minimal rank-reducing
  edge deletions are bonds. Among them a deletion leaving a connected
  circuit system can only isolate a vertex, since otherwise two sides
  with edges remain. Every vertex star of the three-connected graph is
  such a bond, since deleting that vertex leaves a two-connected graph.
  This recovers all of its stars in any equivalent representation.
* For a two-connected graph with a separating vertex pair u,v, swap
  u and v on the edges of one component attached across this cut.
  Cycles crossing the cut use a u-to-v path on each side. Every cycle
  edge set survives the swap, but cross-cut incidence changes. Each
  side has attachments to both poles. This gives two distinct Fill
  laws with identical Reserve answers. A simple case has classes
  1,2,3 on edges 01,02,13 with vertex 0 of degree two. Swapping
  classes 1 and 2 preserves Reserve and changes the last bit of
  1,1,3,3 in Fill.
* Disconnected components can be joined at a vertex without changing
  cycles. For a cut vertex separate the graph into two connected
  pieces touching there, then vary the attachment vertex on each side.
  These nonunique connected representations use nine or ten vertices.
  Support on eight vertices with 24 edges omits just four edges of
  the clique, too few to disconnect after deleting two vertices.
  With a single-edge piece, the larger piece offers at least eight
  attachment vertices. Otherwise each side has at least three and the
  larger has at least five. Their product counts distinct choices,
  because any connected piece with at least three vertices has trivial
  automorphisms fixing every edge label. Intersections fix vertices
  of degree at least two and then fix the leaves.

Let M = C(45,24) = 3,773,655,750,150. Counting labeled supports including
isolates gives T = 2,326,956,936,165 three-connected and
B = 3,566,345,935,050 two-connected after discarding isolates. Thus
61.6632% have a unique representation. The most physical realizations
of one edge-labeled graph up to renaming is 10!. The only reduction
is a factor two for two isolates or a separate single-edge component.
This follows from the available edge count and the preceding vertex
argument. Every ambiguous class in the preceding proof contains at
least two or eight representatives with the full 10! weight. The
uniform prior therefore bounds exact Reserve-to-Fill donor-only
recovery even with unlimited Reserve evidence by

    [T + (B−T)/2 + (M−B)/8] / M = 0.78771498.

This assumes known role correspondence and orientation, before new
informative recipient purchases. A failure on the finite Fill test
suite implies at least one prediction error on its diagnostic bits.
The least probable prefix needed is a,a,b,b,c on three distinct
roles. Its mixture probability is
`[24^(-5) + (7×6×5)/(24×23×22) × 7^(-5)] / 2`.
Multiplying by the failure bound and dividing by 24 gives only
5.106e−9 expected bit loss. This is too small for a practical veto.

The receipt also gives the probability that two independent role
assignments agree on every input. Average the class size over the
first assignment and divide by (45) falling 24. For Fill count
C(10,2) times [C(28,24)+C(28,23)] half-weight supports. For Reserve
use the preceding multiplicities for a lower bound and the forest
argument below for an upper bound. These independent collision
probabilities differ from ambiguity conditional on evidence.

### Computing graph counts

The script uses the labeled block and two-terminal network
decompositions. With exponential vertex variable x and ordinary edge
variable y, form all graphs G from binomial coefficients. Connected
graphs C = log G. For blocks B including the single edge, the set of
blocks incident to a distinguished vertex gives
`log C' = B'(x C')`, primes in x. Compute B successively by degree.
Deleting a distinguished edge leaves a network without a direct pole
edge, allowing empty. Its series is `U = 2 B_y / x²`, with labeled
poles excluded from x. Allow a direct edge and remove the empty case,
`D = (1+y)U−1`. Cutting at the first serial articulation gives
`S = x(D−S)D`. A nonempty network without the direct edge splits
uniquely at the two poles into a set of parallel parts. Each part
is serial or has the three-connected core containing the restored
pole edge, with a nonempty network substituted at every other edge.
This is the standard series, parallel, three-connected decomposition.
For the three-connected series T starting with four vertices,

    log U − S = (2/x²) T_y(x,D).

Since D starts with y at vertex degree zero, subtract known lower
vertex degrees to recover T exactly. The code retains through edge
degree 24 before differentiation and 23 afterwards. Direct enumeration
of all simple graphs on four to six vertices checks both counts.

## Exact one-session information

For distinct labels, track the sorted free tree sizes and the number
s of saturated benches. With d distinct assigned edges all exposed
pairs lie within the partition. There are 45−d uniformly available
pairs. Free trees of sizes i,j can be joined in ij ways. In Reserve
a fresh pair within a tree is refused. In Fill a free tree of size i
saturates on any of C(i−1,2)+is pairs. All other fresh internal pairs
lie in the saturated pool and are refused. Propagate exact multiplicities
by response history. In Reserve repeats always fail so all-distinct
is optimal. In Fill delete idle and third or later copies, which
always fail, and pad with unused distinct classes if necessary.

For Fill the distribution of prefix rank depends only on d and the
number k of twice-used labels. To compute it, put those k doubled
labels first, then use the distinct transition counts. Rank equals
ten minus the number of free trees. The script cross-checks the mean
by counting tree vertex sets using Cayley's formula. For a new or
second occurrence with prior rank R and next rank R', the joint mass
`P(R=r,R'=r+1)` equals `P(R≤r)−P(R'≤r)`. The conditional entropy of
each response given prior rank upper bounds its entropy given the
entire preceding history. Sum these bounds over all 3,432 legal
new/repeat profiles. Only four can reach the achieved 8.6229628465
bits. They have four or five leading doubles, except the first two
doubles may be interleaved. In either order the first three admissions
are certain, the fourth tests disjointness and the same union remains
occupied. Direct propagation gives 8.4003116370 bits for five leading
doubles. The four-double six-single design is optimal **for one
fixed session before any informative replies**.

### Why sixteen fixed sessions cannot guarantee Reserve recovery

The entropy of the ordered assignment is log₂((45) falling 24).
Subtracting log₂(10!) gives 99.02569626 bits, already a lower bound
for Fill behavior. In Reserve each nonunique representation is
determined by the positions of the labeled basis edges in a forest.
Complete the forest to a tree with distinct dummy edge labels.
There are at most `10⁸ × 9! = 10! × 10⁷` choices before vertex
renaming. Two triangle circuits reduce this count by a factor of at
least 1/0.09. If the triangles share an edge, put that edge and one
more from each triangle in the basis. The shared edge must meet the
other two. In a uniform edge-labeled tree the probability is
`C(10,2) × 4 × 8 × 7 × (4/10³) / (9×8×7) = .08`.
Otherwise select two edges from each triangle. Their union is acyclic.
Both specified pairs must touch internally. The two paths may be
vertex-disjoint or meet at one vertex. The count divided by all
trees is

    [(10 falling 6) × 9 + (10 falling 5) × 9 × 5]
    / [10⁴ × (9 falling 4)] = .09.

These factors use Cayley's forest extension formula, with probability
equal to the product of component sizes divided by ten raised to the
number of forced edges. It follows by contracting the components and
summing the weighted Prüfer strings.

Only 3,360 supports lack two triangles. A triangle-free graph with at
least 23 edges here is bipartite. Otherwise its shortest odd cycle of
length j≥5 is chordless, and the other vertices have at most floor(j/2)
neighbors each on it. With the triangle-free bound on the other vertices
this gives at most 21 edges. Exactly one triangle is impossible too.
Removing a triangle edge leaves 23 bipartite edges, with parts 4+6
or 5+5. Reinserting an internal edge creates at least two triangles.
The 24-edge bipartite exceptions are complete 4+6 or 5+5 missing one.

Subtracting the weighted log representation upper bounds leaves at
least 91.44284403 bits of Reserve behavior. Fourteen fixed words
supply at most 90.62497423 bits by entropy subadditivity. Fano's
inequality, using 101 bits as a conservative log support bound,
gives at least .00746 probability of an incorrect **whole law**.
The analogous fixed all-distinct Fill bound is .36018. Randomized
schedules independent of feedback satisfy the same bounds by
conditioning on their randomness. The script encloses logarithms
with the atanh series, a geometric tail and directed integer rounding.

## Synthetic falsifiers and reproduction

On 32 separate engineering draws, test each role transposition
and each single-edge replacement with an unused pair, 780 alternatives
per rule. A distinct same-transcript future was found on 32 Reserve
draws at 16 and ten at 32, and on 14 Fill draws at 16 and none at 32.
This is a restricted neighborhood. A separate directed search of later
synthetic seeds produced the Fill counterexample at 32 in the receipt.
Its distinguishing word is 1,1,16,16. The Reserve witness at 32 needs
at most nine tokens. The observations through each cap agree with a
rerun of Mix on the alternative. These witnesses defeat universal
recovery under this policy. They do not rank any empirical learner.

Run from the evidence directory, one CPU. The two scripts print the
corresponding JSON records.

```sh
python -B -m reserve.review.probe_bound
python -B -m reserve.review.mix_aliases
python -B -m unittest reserve.review.test_probe_bound
```
