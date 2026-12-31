# A second calculation for the reservation information limits

The independent calculation supports the distinctions in [the original note](probe_bound.md) and strengthens two of its necessary conditions. It uses no study outcomes. The underlying experiment here draws a uniform ordered injection of 24 roles into 45 edges. A schedule fixed before observing informative responses needs **at least 18 total Reserve sessions**, counting the openings, for guaranteed exact behavior. The earlier 17 was a valid weaker bound. Even with all Reserve answers, success in predicting the entire Fill law from the donor alone is at most **0.779766** under the same prior, known role correspondence and orientation.

Neither result limits an adaptive buyer with informative recipient measurements. Law recovery and average decision accuracy are different criteria. These calculations are about the public probability model. They make no claim about frequencies on the eight development groups.

## One word

An admitted prefix can be represented by its unsaturated tree sizes and the number of saturated vertices. Edges within the saturated set are equivalent for future feasibility. Reserve never has saturated vertices. The reader instantiates each remaining tree as a star and runs through actual endpoint pairs. Any other tree shape of the same size excludes the same number of consumed internal edges and gives the same counts by new state.

For a suffix of fresh labels, split at the first admission. Count the unused refusal choices available before it. In Reserve these are internal edges less the consumed count. In Fill count the edges inside the saturated set, add the sizes of free trees minus one per tree and subtract the consumed count. Previous distinct labels are either in the saturated set or are tree edges. Earlier refusal choices in this gap form a falling factorial. Every admissible pair then advances the state. This reconstructs the full ordered response distribution without tracking the rejected graph. Doubled prefixes first count endpoint union increments. The routine checks total multiplicity against all possible ordered edge assignments.

For a separate upper envelope over arbitrary Fill orders, let d be the number of distinct labels and k the number already doubled. The prefix is a uniform d-edge graph with k marked edges. Its rank is ten minus J, the number of tree components containing no marked edge. To count the binomial moments of J, designate j such components, using h vertices. There are

    C(10,h) forests(h,j) C(C(10-h,2), d-h+j) C(d-h+j,k)

choices. Forest counts follow by selecting the component of the least vertex and applying Cayley's tree count. Sum over h and use binomial inversion to recover the exact rank distribution. Since each increment is zero or one, the difference of successive cumulative distributions gives the mass moving up from each rank. Entropy given previous rank bounds entropy given the full preceding output sequence. Extra copies after the second and idle tokens provide zero information and can be replaced with fresh labels at the end.

All 3,432 fresh/repeat profiles yield the same four surviving contenders as the earlier screen. The first two doubles in either admissible order produce the same diagnostic and leave the same occupied union. Direct calculations give 6.4732124443 bits for Reserve, 4.4074601100 for distinct Fill and 8.6229628465 for optimal unrestricted Fill. The latter uses four leading doubles and six singles. The script uses integer dyadic enclosures for the 54 fractional bits of each binary logarithm by repeated squaring. Rounded decimals in the receipt display the endpoints.

## Independent graph census

The C++ counter adds vertices, requiring the newest vertex to have minimum degree. For n vertices and t tied minima, multiply by n/t. This works for any permutation-invariant statistic. In the fully labeled sum, relabeling makes each label equally frequent among tied minima. Summing the weighted extension count over all neighborhoods is in turn invariant under permutations of the parent, so the same argument applies recursively. Exact permutations within degree classes coalesce small parents through order seven. The edge lower bound when deleting a minimum-degree vertex is m minus floor(2m/n), monotone in m for n at least two.

A new minimum vertex of degree at least k can complete a k-connected graph only from a (k−1)-connected parent. Every parent cut of size k−1 must leave each component touched by the new neighborhood. These conditions also suffice by considering whether the deleted set contains the new vertex. Apply this criterion for k equal to two and three. All weights are computed modulo 36,288,000,000,001, which is one modulo every denominator and larger than any labeled count. The final integer is therefore recovered exactly. Add choices of the nonisolated vertex set.

The counts agree at 2,326,956,936,165 three-connected supports and 3,566,345,935,050 biconnected supports among 3,773,655,750,150. The biconnected counts by number of degree-two vertices are 2,335,509,178,290, 1,121,549,878,080, 107,741,826,360 and 1,545,052,320 for zero through three. The independent tests exhaust all labeled graphs on four through six vertices, including disconnected ones.

## Information retained by the Reserve law

The key uniqueness argument survives scrutiny. An edge-labeled three-connected support is recoverable from its circuits. Its vertex stars are minimal rank-reducing deletions leaving a connected circuit system. In any equivalent representation, support connectivity follows from circuit connectivity and fixes the vertex count by rank. Such a deletion must isolate a vertex, since otherwise the remaining edges separate into circuit classes. Thus all original stars survive. A separating pair in a biconnected graph allows one side to exchange its two attachments and preserve every circuit, while changing cross-side incidence. Cut vertices and disconnected supports allow regluing without changing cycles. In Fill, doubled pairs and the common-star versus triangle test distinguish all these changes up to bench renaming.

Here is a sharper upper bound on representation counts which needs no triangle enumeration. Normalize multiplicities by 10!. A unique representation costs at most one such unit. For any law, fix a maximal forest of its roles. Complete that forest to a ten-vertex tree with distinct dummy edge labels. The other roles are determined by their fundamental paths. The number of possible physical assignments is bounded by the number of edge-labeled trees, 10^8 times 9!, or 10^7 units.

Two disjoint families give much smaller bounds.

* Start with a three-connected support H on h vertices with 24−2t edges. Add t new degree-two vertices, each independently attached to an unordered pair of distinct vertices of H. Restricting the law to H fixes its labeled representation. Each of the two edges on one new vertex increases rank alone, but together they increase rank only once. They must meet at one vertex outside H and join distinct vertices of H. No other two-edge realization can create their observed circuit with H. The endpoints in H are the ends of the path in a fundamental circuit. Total rank forces the t new vertices to be distinct. There are at most 2^t orientations of these paths. All preserve every circuit. Counts for t equal to one, two and three are 1,060,570,041,120, 101,338,677,720 and 1,478,055,600. Multiply the labeled H count by C(10,h), C(10−h,t) and C(h,2)^t. The degree-two vertices are identifiable in the actual graph used for counting.
* Take a three-connected 23-edge H with one extra bridge. Its restriction is again fixed. The bridge attaches a leaf to one of h vertices, or stands alone if h is eight. Thus there are at most nine representations. There are 75,055,680 such supports for h equal to eight and 178,826,674,320 for h equal to nine. A bridge excludes the first family.

For a uniform assignment the entropy of behavior equals the entropy of assignments minus the mean logarithm of the size of the class giving identical behavior. Subtract the logarithm of 10! and the support-weighted logs of the bounds above. This gives at least **97.89610424 bits**. The original one- and two-triangle variants are also reported for comparison. The core bound is independent of both.

The 15 informative words available at 17 total sessions convey at most 97.098187 bits by subadditivity, even if randomized independently of feedback. Fano's inequality with 101 bits bounding log support gives whole-law error at least .068426 at 16 and .007284 at 17. Indeed there are at most twice (45 falling 24) divided by 10! distinct laws, since the only remaining vertex symmetries fixing each labeled edge can exchange two isolates or the ends of one isolated edge. The two Fill minima of 25 and 14 and the distinct-order Fill error bound are supported as well.

## Donor premeasurement limits

Suppress the degree-two paths of a biconnected graph. At least three high-degree vertices remain by the edge count. Each high-degree vertex has at least two distinct high-degree neighbors in the reduced multigraph, since a sole such neighbor would be a cut vertex. Every circuit using an internal vertex uses its whole path. Permuting its labels preserves all circuits. Different permutations give different Fill laws. A relabeling matching them must preserve each path's label set and fix the two-branch intersections at every high-degree vertex. With endpoints fixed, path order is fixed. Thus d degree-two vertices give at least 2^d variants, by multiplying the path factorials.

Biconnected ambiguous classes have full 10! weight per variant because a support on eight vertices at this density is three-connected. Use 2 to the power minus max(1,d) as the exact recovery upper bound on each such support. This is valid pointwise even when another realization in its class has a different number of degree-two vertices. For a cut or disconnected support the earlier eight-choice construction applies. Within the special bridge family the bound improves to 1/9 for h equal to nine and 2/17 for h equal to eight. The isolated bridge option in the latter has half the weight. Averaging gives **0.7797653656**.

A separate expected error calculation uses only the two core families and can even grant the predictor the core and the added role groups. In a word whose first two distinct labels both repeat before any third appears, the bit completing two occurrences of both labels says whether they are disjoint. Extra earlier copies of either label have no effect. For a particular pair, 2(j−1) prefixes stop this way at frame j. Average over the independent full and seven-role word laws and sum j from 4 to 24. The probability per pair is .0001266479470. These stopping events are disjoint across unordered label pairs.

For one added degree-two vertex, each attached label meets a core edge with probability one half if it touches exactly one of the two possible core endpoints. The orientations are independent fair bits conditional on H and the attachments as unordered pairs. Averaging over attachments, both labels together contribute 4e(h−2)/(h(h−1)) to the sum of pairwise Bayes errors for a core of e edges. For two distinct new vertices the four cross-label pairs contribute 4/h on average, since each pair's conditional intersection probability is the size of the shared endpoint set divided by four, at most one half. In the bridge family each core edge contributes 2/h at h equal to nine and 4/17 at h equal to eight. Weighting by support counts gives 3.13156477 for this sum, with all other supports contributing zero to the lower bound. Multiply by the stopping probability and divide by 24. This gives **at least .00001652526 expected bit error** before informative recipient data. It remains too small to rule out high practical accuracy. It assumes no earlier recipient labels, no side information resolving orientation, and test words independent of the assignment.

## Reproduction

From the evidence directory, one CPU thread, with Python 3.10 or newer and GCC.

```sh
tmp=$(mktemp -d)
g++ -std=c++17 -O3 reserve/review/bound_check.cpp -o "$tmp/count"
python -B -m reserve.review.bound_check "$tmp/count" --test
python -B -m reserve.review.bound_check "$tmp/count"
```

Checks took about 2.5 CPU seconds and the main calculation 1.6, excluding compilation. The scripts do not import the original counting or bounds code. They compare their answers with the original JSON. The review covers the information, uniqueness and donor arguments. It does not assess a fitted purchaser or certify the implementation of the challengers, to which the reviewer contributed.
