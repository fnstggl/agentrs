# A full calibration in 32 orders

The conventional buyer identifies the entire behavior under either structural rule with 32 orders. It uses only paid binary reports. Its decoder replays these particular word choices from the tape. Neither a search over other buyers' tapes nor a universal 16-order guarantee is claimed.

## Geometry and isolated comparisons

Undo the display sign using the first tick. Translate all patterns by XOR with the pattern of key 0, now called the origin. Append a seventh bit making the parity even. All 64 even subsets occur exactly once. For original distance d the extended distance is d + (d mod 2). Thus distinct keys join exactly at extended distance two. In particular the origin has 21 neighbors, the pairs of seven indices. Two different pairs join exactly when they intersect. Call the origin O.

A word beginning a,x,a tests whether x joins a and restores a under both laws. On a hit the first majority is of a,a,x and the return majority is of a,x,a. On a miss the return also misses and reinstalls a. The previous key is a again in either case. A star with up to 16 leaves fits, omitting the last return. To change centers after restoring one, use a nonneighbor, inserting a bridge disjoint from both centers if the two pairs intersect. Repeating the last key fills any unused slots. Repeats introduce no additional unknown test at the end. Every word is fixed before reading its reply.

## Orders 1 through 12

The openings separate the two controls from one another via the second reply, but immediate repeat agrees with the structural openings. Four stars compare O to all other keys. Neither lag has any positive leaf in these words. The structural cases have exactly 21. The controls still buy all remaining orders.

Name one neighbor A. Compare it with 16 others. Only ten other pairs meet A, so the tests find a disjoint B. The next star tests B against 16 of the 19 remaining keys. Order nine finishes the four remaining A tests and three B tests. At the restored B, issue O,O,A. Under Anchor the reference stays B and A fails. Under Consensus the second O installs O and A joins. This identifies the rule.

Name A = 01 and B = 23, where 01 denotes the pair {0,1}. Of the remaining 19 pairs, four meet both, twelve meet exactly one, and three meet neither. Name any crossing pair X = 02. Name the three meeting neither D = 45, E = 46 and F = 56 in arbitrary order. The following three orders finish the pair labels.

* Test X against the twelve pairs and the other three crossing pairs. A pair meeting just A or just B now has its first endpoint identified. Of the other crossing pairs, 13 misses and 03 and 12 join.
* Compare the twelve with D, then with E in the next order. Membership in both identifies endpoint 4, just D gives 5, just E gives 6.
* In that second order restore E and switch to B. Pick one of the twelve already known to have first endpoint 0. It misses B and becomes the new center. Test one of the two unresolved crossing keys. A hit identifies 03 and a miss identifies 12.

The names simply choose coordinates. Every observed pattern is related to the true extended layout by the same permutation of seven indices. The omitted parity index still matters to Consensus.

## Orders 13 through 30

The outer 42 keys have 35 four-subsets and seven six-subsets. A pair joins a four-subset exactly when contained in it. No pair joins a six-subset. The buyer maintains a candidate set per key and chooses a pair splitting its candidates as evenly as possible, breaking ties by lexicographic pair order. One level of this binary decision tree is evaluated across all unresolved keys before proceeding. Tests with the same pair are packed into stars in increasing order of group size and then pair index. The first ten tests of level two get their own word. The schedule is independent of the actual permutation of keys because the possible labels contain exactly one of every even subset.

| Level | Leaf comparisons | Occupied slots before padding, including extra checks |
|---|---:|---|
| 1 | 42 | 32, 32, 30 |
| 2 | 42 | 25, 32, 32 |
| 3 | 42 | 31, 31, 24 |
| 4 | 41 | 31, 32, 24 |
| 5 | 37 | 31, 31, 18 |
| 6 | 19 | 32, 12 |
| 7 | 6 | 14 |

The reader exhausts this small tree and checks the 229 tests in 18 words. The only residual nonsingleton class is exactly the seven six-subsets.

Three extra checks fit into orders 15 and 16. For a triple of indices a,b,c use O,O,ab,ac,bc. Under Consensus the two O commands force the reference to O even after an arbitrary prefix. The first two pair tests both join. After the second, the visible majority is the intersection of ab and ac on the six displayed attributes. It is empty if a is omitted, otherwise it contains only a. The last key joins exactly when the omitted index belongs to {a,b,c}. The membership codes of all seven indices in 012, 034, 135 are distinct. This identifies the parity index. Drop that index to recover six original attributes up to a permutation and bit complements. Both operations commute with majority. Under Anchor any dropped index preserves the distance threshold.

## Orders 31 and 32

A six-subset is identified by the single missing index. Test against each four-subset complementary to one of the same three triples. The response is positive exactly when the missing index is in that triple. The first two centers are nonneighbors and fit together in one order. The third uses the last order. The emitted table assigns a six-bit value to each key. All pair comparisons, hence all Anchor updates, are preserved. The visible-coordinate isometry additionally preserves Consensus on every possible majority triple. Induction gives the correct response on words of arbitrary length.

## The earlier deadline

By order 16, 194 star tests have identified the pair graph around O, the update rule and, when needed, the omitted parity bit. But the outer keys are partitioned into classes of sizes 4, 6 and 32. They were all compared to 01. Only the ten hits were also compared to 02. The extra O at a parity check returns the same membership distinction, and two O commands remove any dependence on the preceding representative in Consensus. All permutations within each class retain the complete paid reports. Distinct four-subset placements differ on a pair containment test. If all four-subsets agree, distinct six-subsets differ on a comparison with a four-subset. Thus at least 4! × 6! × 32! behaviorally different assignments survive, about 131.74 bits. The early decoder chooses one feasible matching. This is a limitation of this schedule. Other 16-order buyers need their own analysis.

## Reproduction and limits

The buyer uses 392 designated star comparisons plus law and parity checks, with every tick charged. Moves total 544 and 1,088 at the deadlines. The synthetic reader checks every paid reply and prefix commitment, full pairwise agreement, and the exact coordinate permutation with translation on Consensus. Seven charts exercise all omitted indices and 32 additional layouts use disjoint synthetic draws. Both structural laws on each chart gave 78 cases. The four lag and sign combinations were also checked. Maximum observed CPU was .015 seconds for the buyer and .007 seconds for either solve. Timing varies.

From the evidence directory run

```sh
python -B -m unittest swatches.review.test_rival
python -B -m swatches.review.rival_check
```

The latter reproduces `rival_check.json` apart from the local CPU readings. This engineering test concerns the chosen attributes and mathematical review of the schedule. Program compilation, metering of actual deployment and development grades are separate checks.
