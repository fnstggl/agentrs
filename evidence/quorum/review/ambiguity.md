# Which wiring can two pulses reveal?

All calculations use the mathematical prior or independent examples. The displayed complement is removed throughout. The zero board already identifies it. Every raw transition is self-dual, including the two-register evolution of Lag. Complementing the initial board complements every answer. Consequently the full interface has at most 2,047 nontrivial complementary input pairs after the openings. A single 1 always produces zero after two rounds under any changed law. This separates a literal control. An input with exactly two 1s gives a positive one-step vote precisely at sites reading both. The same interpretation is unsafe for two-step laws.

There are 165 unordered triples per row for Once or Relay and 495 choices of delayed member and unordered pair for Lag. These counts concern the syntax. A 14-query adaptive tree can have up to 2¹⁶⁸ leaves, more than even 495¹². This counting argument cannot settle feasibility.

## A ten-query code for Once

For j from 0 through 10, set bits i in 0 through 10 when i−j modulo eleven is outside {1,3,4,5,9}. Leave bit eleven clear. The resulting balanced probes are

```
1477 907 1814 1581 1115 183 366 732 1464 881 1762
```

The 220 possible majority triples on the twelve sites have distinct answer strings. Exact enumeration gives minimum Hamming distance two, so dropping any probe keeps injectivity. The same ten probes calibrate all rows of a known Once installation simultaneously. They cost 72 moves including the two mandatory openings. Eight informative probes are necessary by the 165 alternatives in any one row even with all other rows revealed. The code does not identify the law by itself.

## A full-oracle ceiling under the specified prior

Partition the twelve sites into four consecutive triples. Let H return each triple’s majority to all its members. Pair the four triples by any perfect matching and let every site read all of its partner’s triple. Relay and Lag both produce H at two pulses, on every input. Lag is unaffected by its delayed vote once the two current votes always agree. Every odd goal instead returns each partner’s majority. The three possible matchings thus induce three distinct extrapolations.

These are **all** the odd extrapolations given this exact H.

* For Relay, let F be the first update. Then F commutes with H = F², so it preserves the image of H, the 16 boards constant on each triple. On that image F is an order-preserving involution with an order-preserving inverse. It permutes the four atoms of this Boolean lattice and therefore permutes the four group bits. Every row of group G must read at least two members of its assigned source group. A fixed group is impossible. Its rows would each need both peers, since self-votes are excluded. Loading exactly two 1s there would produce just one 1 at the first update, none at the second, contradicting H. Thus the permutation is a matching.
* For Lag write F for the first update and let row i in G use delayed a and current b,c. The second output is majority of x[a], F[b] and F[c]. Load two 1s inside G with every other bit zero. If a lies outside G, both current predecessors must accept every such pair, forcing both of their triples to equal G. If a lies inside, both predecessors must read the other two members of G. Neither b nor c can then lie in G, since the sources are distinct and exclude self. On pairs including a, at least one of b,c must also read a. Thus in all cases an outside site b in some block B reads exactly G.
* Apply the preceding outside-delayed argument at b. Its delayed source is in G, outside B. Both of its current sources, in G, must read exactly B. At least two of three sites in G therefore read all of B. That makes B unique. The reverse pairing follows by the same argument. Those two exact rows have identical partner votes at every subsequent round once the partners agree. If the exceptional third row has a current source outside B, its delayed source must be one of its two exact peers. At pulse three that older peer votes the majority of B, agreeing with the current vote from B. Inductively the paired groups continue alternating at every later pulse. This argument allows exceptional rows to have different first outputs.

Once cannot equal H because H depends on each output’s own input bit. Neither literal control agrees. Under either remaining law, relabeling whole triples preserves H and the prior and acts transitively on the three matchings. They thus have equal posterior mass, also under a mixture of the laws. A uniform goal gives four independent fair group majorities. The best unconstrained bit prediction is the majority of the three possible partners. Its expected accuracy is **3/4**. The best board forecast achieves **13/24**, by conditioning on whether zero, one, two, three or four group majorities are set. Any fixed full-oracle-compatible program achieves **2/3** by bit and **1/2** by board. The same results hold at both goal lengths. This is a rare conditional event. Unlimited adaptive two-pulse access leaves it unresolved.

## A one-row Lag alias

In the local witness in `ambiguity.json`, only row zero changes, from (3,1,4) to (3,2,4). Sites 1 and 2 have identical first-step functions but designate different delayed sources. No other row reads site zero as a current source. Hence the two-pulse reports coincide for every mask. At load 10 the three-pulse answers are 4041 and 8. The equal-pair ceiling is .9427083 across the two goal lengths. Even on the second device alone, loads 11 and 14 both give 19 at round two, yet round three gives 8 versus 4040. The visible current board alone is insufficient for Lag. Relay’s current board determines all subsequent states.

A related binding ambiguity has a positive prior bound. Fix one site i with ordered sources (a,b,c). Holding a,c fixed, pair eight of the nine possible b values in ascending order, leaving one unmatched. For a paired b let d be its mate. Consider the event that no other row uses i as current, and that b,d have identical unordered triples. Exchanging b and d in row i preserves all reports and is a probability-preserving involution, even conditional on the other eleven rows. For b,d there are 84 shared triples omitting i and 36 containing i, the latter requiring i to be the delayed source at both rows. Each of the nine remaining rows avoids i as current with probability 9/11. The event probability is

```
(8/9) (9/11)^9 (84+36/9) / 165².
```

Exact recovery of the designated row’s physical binding under Lag has error at least half that probability, .000236037. Exchanging partners need not always change a later goal, so this lower bound only concerns identification.

## Conditional 16 and 32 projections

`posterior_limits.py` reveals the mode, display and all but one row to a hypothetical predictor. Twenty-four independent contexts omit each site twice. The calculation integrates **all** possible values of the missing row, all possible paid histories on three fixed schedules and every input at both goal lengths. One schedule starts with the first ten coded probes and extends with fixed balanced masks. Uniform draws complementary classes without replacement. Pairs uses distinct masks of weight two. Every schedule includes the openings, with total costs 96 or 192 moves.

For each cell of equal paid replies the conditional prior is uniform. The smallest unrestricted bit error is the sum over goal bits of the smaller vote counts. The best compatible physical row is the one with least total disagreement against all members of the cell. The latter requires one and the same row across every goal. Complement symmetry permits evaluating half the masks and counting both orientations identically. The receipt also counts assignments sharing their paid cell with a different longer forecast.

| Law | Schedule | Unrestricted Q at 16 | Unrestricted Q at 32 |
|---|---|---:|---:|
| Relay | Coded then balanced | .999908 | .999999 |
| Relay | Uniform | .997420 | .999990 |
| Relay | Pairs | .944937 | .952589 |
| Lag | Coded then balanced | .998687 | .999799 |
| Lag | Uniform | .994042 | .999509 |
| Lag | Pairs | .949170 | .961713 |

Even with the complete oracle, 195 of 11,880 Lag row assignments in these contexts had another compatible row with different longer forecasts. No Relay row did here. The proof above still gives indistinguishable Relay installations with multiple changed rows. The displayed ceilings are exact for these finite contexts with the stated extra information. Their scope excludes development devices and the difference between two real solvers. Other unknown rows, restrictions on executable forecasts, adaptive schedules and finite search matter.

## Frozen display refit and scope

A model matching the first 16 exactly can incur at most 192 errors in the final 16. Changing the display requires a tie on all 384 bits, the original orientation inverted, and complete opposite replies throughout the later half. This is possible. Choose one law and two tables. In one, each row uses the first three allowed sites among 0..3. In the other use 4..7. Start with the openings, twelve singleton masks and two complements of singletons. Next use the sixteen distinct masks with the low four bits set, bits 4..7 clear and all choices on the high four. True inversion one and the alternate graph give the tie. For imperfect early fits, head changes are less restricted.

The tests are finite mathematical calculations, with no pilot data. On one CPU thread the witnesses used .64 CPU seconds, the projection run 8.19 and five tests 1.21. These are reviewer costs, outside solver budgets. From the evidence root run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest quorum.review.test_ambiguity
python -B -m quorum.review.ambiguity | cmp - quorum/review/ambiguity.json
python -B -m quorum.review.posterior_limits | cmp - quorum/review/posterior_limits.json
```
