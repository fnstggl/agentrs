# Identifiability from endpoint counts

The two openings determine the rotation. Use unrotated counts in this analysis. A deterministic buyer cannot distinguish two populations whose responses match on the complete purchased history. At each subsequent choice the same visible evidence implies the same order. For randomized policies condition on the policy randomness.

## Static

For item i, the count when precisely P is unavailable, i outside P, equals the number of voters whose set ahead of i is contained in P. Subset inversion determines the number with each *exact* predecessor set. Equivalently this recovers the edge counts on paths through the lattice of sets already selected. Arbitrary exchanges of tails at a common set preserve every Static response. The receipt gives two populations with identical counts on all 255 menus and different Sticky results on [12,7,7].

For any mask S of size 2, 3 or 4 choose two members a and b. For each subset J of its other members put all outside items first, then J, then a and b, then the leftovers. In one population put a first in that adjacent pair for even |J| and second for odd |J|. Reverse each pair in the other population. Pad both to six by identical votes. The difference vanishes unless both a and b and no outside item are offered. Alternating signs over J cancel unless all other S items are offered. Thus S alone distinguishes the two. The script checks all 154 cases. Any fixed universally exact Static design must buy all 154 final masks.

For adaptive bounds, swapping adjacent items at one voter affects precisely those final menus offering both and excluding every preceding item. The recorded 22 swaps of one explicit profile require pairwise disjoint menu sets. Fourteen discretionary requests cannot separate that population from all these behaviorally different neighbors. This argument already allows known mechanism and rotation.

The numerical check packs disjoint requirements for 16,384 independent synthetic profiles. The native search returns subsets of the 42 swaps. Python verifies each certificate by pairwise conflicts. Only lower bounds are used. The packing exceeds 14 on 16,338 profiles. The 95% lower frequency estimate is .98658 under this prior. This estimates transcript ambiguity, a different quantity from decision error.

Let U count uncovered swaps. It is at least the packing size minus 14, clipped at zero. Under independent uniform rankings every labeled profile and its swap have equal probability. Being uncovered is common to the two sides. For each such pair, exact behavior errors sum to at least one, and a single profile can participate in at most 42 swaps. Therefore the exact-behavior error probability is at least E[U]/84. For a fresh final menu containing the affected pair but no earlier item, the two losses sum to at least 1/6 by triangle inequality. Such a distinguishing menu has probability at least p = 1/510 + 1/168, the chance of offering exactly those two. On any one menu at most six swaps can matter, one per voter. Summing the same pair argument yields mean loss at least p E[U]/72.

The reported bounds .04282 on exact error and .000395 on mean loss use simultaneous 95% one-sided Hoeffding lower limits on the frequency and the mean clipped shortage divided by 28. The profile draws are separate synthetic permutations. The bounds concern 16-order Static acquisition, with arbitrary legal adaptivity. They leave room for strong predictions and do not settle universal adaptive recovery at 32.

## Sticky

With access to all legal inquiries the six rankings are uniquely determined up to voter order. To see this, count voters satisfying any three pair comparisons. Split into disjoint cases by the order of the distinct required winners. Discard inconsistent orders. Assign each outside loser to the lowest ranked winner required to beat it. The events now require one, two or three natural tops to win in a chain.

With three ordered winners a below b below c, use sets A, B, C each containing its own winner and assigned losers. Add a to B and b to C. The only consecutive intersections are a then b. The observed final count of c on [A,B,C] minus its count on [B,B,C] counts exactly those choosing all three designated winners on their own menus. Indeed, c can be suppressed by retention of b. The first menu prevents this precisely when it retains a through B, and C then releases a. For two winners, count b on [B,B,B] minus its count on [A,B,B]. For one, repeat that menu. Summing over orders gives the requested joint count. The tests check all conjunctions of up to three from the 28 canonical comparison bits on a synthetic population.

A nonzero integer signed difference with all marginals through degree k zero has positive mass at least 2^k. At degree zero it must have positive and negative atoms. Otherwise split on any comparison coordinate that varies over the nonzero support. Both nonzero restrictions annihilate all marginals through k−1 by multiplication by the coordinate or its complement. Induction adds their positive masses. At k = 3 this requires eight positive voters, impossible with six. This result concerns sufficiently many inquiries and gives no guarantee at either deadline.

## Reproduction

Run from the evidence root on one CPU.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
g++ -O3 -std=c++17 -shared -fPIC assortment/review/adjacent.cpp -o /tmp/adjacent.so
python -B -m assortment.review.choice_math /tmp/adjacent.so | cmp - assortment/review/choice_math.json
python -B -m unittest assortment.review.test_choice
```
