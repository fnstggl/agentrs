# Which retry policies can any evidence separate?

All counts here are over the public structural grammar. Coding is fixed after the two common openings. Each of the 26,880 possible guards has equal probability. For aggregate probabilities use independent guards and equal weight for Latch and Recheck. The control devices and the realized development draws are outside these counts.

## Exact invariant

Fix the proposed patch q. Its final, manual and urgent flags fix three coordinates. The two equality tests and three flags of the current patch p can vary freely, giving 32 points per slice. All eight slices are possible. For each slice record A and three sets.

| Set | Latch | Recheck |
|---|---|---|
| Entry E | ¬A ∩ D | ¬A ∩ D |
| Exit T | A | A ∩ D |
| Continued waiting C | ¬A | ¬A ∩ D |

Set E, T and C all to empty whenever E or T is empty. Retain A in full. From first stale denial the proposal commits at a later retry exactly when the first context was in E, every intervening retry was in C and the last is in T. The empty normalization discards pending states that can never commit.

This description suffices for arbitrary interleavings. Compare replicas until the first different commitment. They have the same committed IDs, heads and metadata so far. Missing parents have had no effect. A parent once committed and overtaken cannot become current again. Thus the putative divergent ID has the same history of relevant stale contexts in both replicas. The invariant gives the same commitment decision, a contradiction. No independence among concurrent retries is needed.

The invariant is also necessary, even on the support of the longer published goals alone.

1. Use template 3 with metadata by ID equal to p,q,p,q and only ID 4 carrying value one. The output is A(p,q). On denial, ID 3 is a direct child and ID 2 encounters the same rejecting context again. ID 4 has no committed parent. On approval, ID 4 follows ID 2 directly or encounters p after ID 3, where it is approved. A previously denied ID 3 once again faces q and cannot change the answer.
2. Given A, template 1 with metadata p,q,arbitrary,t and only ID 2 carrying one tests E(p,q) times T(t,q) whenever A(p,q) is false. This rectangle recovers each nonempty factor by projection. Empty rectangles coincide exactly under the stated normalization.
3. Fix an entry p and exit t in any active slice. Use template 2 with metadata p,q,s,t and only ID 2 carrying one. If ID 2 commits at the intermediate retry, ID 4 is stale and may fail to erase its one. For this reason **only compare C on contexts where neither rule exits**. Equal T is already established, and C is disjoint from T. On such a context, ID 4 is a direct child of 3 and the last attempt returns C(s,q).

Dropping C yields the exact invariant for direct and single-retry forks. It also suffices for any one-reset purchase of at most five deliveries. Repetition against an unchanged head after a denial cannot newly commit. An intermediate attempt can affect future commitment only when the same ID has had a first stale denial and then sees two further head changes. This takes at least three deliveries of that ID and three commitments of other IDs. No number of fresh four-delivery purchases can identify every full function.

## Witnesses

The entry in `count_receiver.json` named `gap` gives a shared A,D pair for which all direct and fork replies coincide. For the second template the packed word `[472,901,1416,901,2032,901]` returns one in Latch and zero in Recheck, before coding. Current metadata go from 12 to 4 to 24 with proposed metadata 2. Context 4 maintains waiting only in Latch.

For this pair the prefixes `[456,901,1456]` and `[456,1456]` reach the same visible bit, head and committed IDs. The installed rule also agrees after appending 901. In either structural mode the first prefix permanently rejected ID 2, while the second has never seen it. Appending 901 now gives zero versus one. These are constructed evaluator examples.

## Counting and binary information

Choose six of eight features, a perfect matching of six (15 ways) and six signs. All 26,880 truth masks are distinct and each contains 148 points. Permute and complement coordinates independently within the five variable and three slice coordinates. This maps the slice criterion bijectively and permutes the D language. It acts transitively on each of five shapes of A specified by numbers of variable-variable, mixed and slice-slice pairs. Only the invariant needs this symmetry. No assumption about simultaneous relabeling of an entire history is needed.

`count_receiver.py` enumerates all D and both modes for one representative of each A shape, partitions them by the invariant and weights by shape size. Different A never coincide. The histogram keys count representations of one function and the values count functions. Among 1,445,068,800 descriptions there are 1,433,058,240 full functions and 1,429,657,920 direct/fork response functions. Among 722,534,400 pairs A,D, the two modes coincide for 260,160 pairs on every goal, and for 3,660,480 on every allowed purchase. Hence 3,400,320 pairs show the genuine continuation gap.

Any binary tree with n purchases including the two fixed openings has at most 2^(n−2) relevant leaves. Even the shorter quotient requires at least 33 calls for guaranteed identification. For any choice of adaptive questions, the maximal probability of guessing the full function is bounded by the sum of the largest 2^(n−2) class masses divided by the total prior mass. At 16 and 32 these numerators are 208,128 and 1,085,752,384. Randomization preserves the bound by conditioning on the coins. These are necessary conditions for exact identification. They give no comparable bound on the percentage of correct ratings.

## Frozen schedule and exact ambiguity

`fixed.py` emits `probes.json`. The two openings are followed by 16 direct questions. For the first 14 of those repeat the question as a fork with s obtained by complementing all five bits of p. Total deliveries are 30 and 90 at calls 16 and 32, respectively. Each carries one ID, parent and value setting plus five metadata bits. Every call costs a reset and a terminal reply. No response changes the tape.

The direct contexts began with greedy entropy splitting of uniform A. One-point replacements reduced the sum of residual A entropy at 14 direct tests and at 16 plus the fork branches whose first attempt commits. The design avoided collisions of the latter guard queries with other direct tests. This is a heuristic. Among all 26,880 A the numbers satisfying ¬A(p,q) and A(s,q) at Hamming distances zero through five between p and s are 0, 2,835, 4,725, 6,000, 6,864 and 7,440 by direct enumeration and signed permutation symmetry. Complementing p maximizes that marginal opportunity to test retry eligibility.

In `fixed_count.py`, let x be F(p,q), z be F(s,q) and v be F(q,s). Group A by direct replies and A(x)A(v) on the 14 forks, which are recoverable from first acceptance and the final bit. This alone identifies 22,635 approval guards uniquely. For each A, the remaining fork bits are the D(x) signature in Latch or D(x)D(z) in Recheck, masked by ¬A(x)A(z). Sum their histogram over compatible A. For full-function counts, transport every repeated class of the shape representative through the signed coordinate permutation to this A. Its entire mass lands on one transcript. Subtract its multiplicity minus one there and track the largest individual mass.

The receipt gives 7,502 early and 517,042 late transcripts. `best_*` sums the largest posterior mass in each transcript for the indicated target. `unique_*` counts all prior mass in transcripts that identify that target. Both divide by 1,445,068,800. `twin_equal` divides by 722,534,400. `remaining_functions` gives the minimum, 5th, 50th and 95th prior-weighted percentiles and maximum. At 32 the best approval guess succeeds on 94.38% of prior mass. The best complete function guess succeeds on 0.1082%. Every transcript retains 6 to 87,659 functions. `required_extra` is the binary lower bound for the worst transcript if more general questions were available. Full identification can still be impossible under the original purchase restriction.

Run from the evidence directory with Python 3.11+ and NumPy on one CPU.

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m receiver.review.fixed | cmp - receiver/review/probes.json
python -B -m receiver.review.count_receiver | cmp - receiver/review/count_receiver.json
python -B -m receiver.review.fixed_count | cmp - receiver/review/fixed_count.json
python -B -m unittest receiver.review.test_receiver_count
```

The tests include separate packed-event replay, all p,q in the third template for the witness guards, the two collisions, sampled fork signatures and rejection of a changed retry token. The count computations use no saved devices or responses.
