# What two terminal destinations can identify

## Short witnesses

Two opening trials (106 moves) recover the offset. Neither distinguishes the structural laws. One more trial (159 moves cumulative) suffices. Use six identities with root 1, then six copies of the cycle +1 with root 0. After subtracting the offset the root controls return (0,1), Alias (1,2), Restart (2,3) and Thread (3,0). The controls have different offsets. A fourth trial can identify an Alias field by assigning six distinct ordered pairs of images to the final page's starts.

For either walk, choose a field that occurs. In an identity page change its single pointer at record 0 to 2. This changes the pair from (0,1) to (2,1). A pulse on the first page alone distinguishes Thread from Restart when both roots are 0. These comparisons need only one additional trial against the opening baseline. Conversely, if the only nonidentity field swaps 2 and 3, walks taking that field zero and one times agree at starts 0 and 1 but disagree at 2. A second order with starts 2 and 3 completes a map.

## Exact behavior count

There are N = 6^18 strings and D = N − 60 distinct functions per walk law and offset. Identity earlier pages reduce separation to one page. On four records the powers of a map are classified by exponents 0, 1, 2, then residues modulo 12 from 3 onward. Paths enter cycles within three steps, and lengths 1 through 4 divide 12. A chain and cycles witness distinct classes. Setting all other fields to identity thus identifies occurrence counts, except that totals of 18 allow (15,3) versus (3,15).

With equal counts, some two-field projection must differ for any distinct strings. Such projections order every pair of individually numbered occurrences. The certificate enumerates all binary strings through length 18, using 43 representative permutation pairs and 122 additional assignments, all valid with other columns identity. Unequal rolling hashes certify different actions. Every residual tie is checked directly over all 65,536 map pairs. The only mergers, in traversal order, are

* x² y x¹⁵ and x¹⁴ y x³. When x² differs from x¹⁴, a three-link transient makes x³ and x¹⁵ constant with the same value.
* x¹⁵ y³ and x³ y¹⁵, by periodicity.

Each family gives one pair per ordered choice of x and y. Different words involved in a merger use all 18 positions on those two fields. Including both walks, allowed offsets, Alias and the two controls gives 8D + 26 functions.

## Permutation-only measurements

One pair carries at most log₂(12) bits on permutations and 4 bits generally. Even adaptive identification of D behaviors needs at least 13 or 12 additional measurements respectively. A law-only probe leaves 13 or 29 after the openings. Capacity alone does not guarantee separation. For instance x¹² y⁶ and y¹⁸ agree on all permutations yet differ with constant x and identity y. At least 99.90015% of strings are individually separable from every rival given unrestricted permutation probes. The certificate subtracts an upper bound on counts reaching 12 and, for each unresolved binary projection of length n, at most 15 × C(18,n) × 4^(18−n) strings.

For independent identically distributed permutation trials choose one representative of each of D behaviors. Partition into at most 12 bins on one trial. By the sum of squared bin sizes, mean collision probability over distinct ordered pairs is at least p = (D−12)/(12(D−1)). Independence and convexity give at least (D/N)(D−1)p^m expected distinct false behaviors after m trials. At 13 this is .949219. This expectation alone cannot determine the probability of any collision.

A concrete hard pair swaps x⁴ and y⁴ with common padding. Its chance of surviving 13 or 29 independent uniform permutation orders is .323 or .080 on Restart and .108 or .007 on Thread. The relative permutation is even, so fixing two starts implies equality. Common padding preserves its cycle type. For Thread the two independent relative permutations must agree. Within a cycle type they are uniform by conjugation, so sum squared class probabilities divided by class sizes. For a fresh single start with one-page agreement a, distinct inputs agree with probability (1−a)/3 on the next page by permutation symmetry. These are pair-specific calculations.

## Random-function schedules

The following are estimated upper limits under an independent uniform prior and iid random-function pages. They do not cover purposefully designed probes. Give the estimator the law, offset and last eight fields. The first ten fields are behaviorally distinct by the binary permutation certificate and cancellation of the common bijective tail on permutation goals. With final-page tail image ranks r, at most the product of r² transcripts can occur. Divide by 6^10 and clip at one for an exact-recovery bound.

For quality reveal the final 17 fields instead. Partition the six possible first fields by the paid pairs. For a class of size k the best fresh decision picks its most frequent destination. On permutation goals the k candidate inputs on the last page are fixed by earlier pages. Their distinct first fields give independent uniform destinations. The common remaining walk preserves multiplicities, even though it reuses those fields. Enumerate four-bin occupancies exactly. On arbitrary goals simulate the full four-page input once per layout and take the modal share. Average over all six possible true fields. This permits unrestricted goal-specific votes.

| Independent paid pairs | Recovery bound | Restart permutation | Restart combined | Thread permutation | Thread combined |
|---:|---:|---:|---:|---:|---:|
| 13 | .000044 | .570 | .780 | .521 | .755 |
| 29 | .030891 | .677 | .835 | .585 | .788 |

The suffix of length 17 was constant on 95.84% of sampled last pages. The receipt includes 14 and 30 pairs and all strata. First options is the surviving fraction of six possible letters. The 32,768 independent synthetic layouts yield a simultaneous 95% Hoeffding half-width of .01093 across all 62 bounded means, treating each layout as one unit. These are simulation estimates of prior limits, with no measured installation scores or claim about every fixed schedule.

## Reproduce from the evidence root

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest itinerary.review.test_walk
python -B -m itinerary.review.walk_certificate | cmp - itinerary/review/walk_certificate.json
python -B -m itinerary.review.walk_risk | cmp - itinerary/review/walk_risk.json
```
