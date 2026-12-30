# How small can the signed response graph be?

This checks [the proposed interface](../polarity.md) on [the reversal regression](../reversal.json) and synthetic finite graph fixtures. It uses a fixed deterministic edge mapper, reset before each query, and a single final lookup of a fitted bit with an optional sign. The transition rule and emitted index and sign are independent of the fitted bits.

## Exact number of fitted bits

For every nonempty history w let C(w) be the vector of answers of all possible responders. Group these columns into orbits under whole-vector complement. Call the number of distinct columns B and the number of orbits K.

Two histories using the same fitted bit must have equal or complementary columns, since the two signs are fixed. Conversely, assign a slot to each orbit and pick one column as its positive representative. Each responder can set this slot to its own entry in the representative. This proves a minimum of K fitted bits, or B without polarity. Both statements require the mandatory index head. If the classifier could hardwire constants, the all-constant orbit could instead use no fitted bit.

For D distinct behaviors up to global complementation, the sharp cardinality bounds are

    1 + ceil(log2 D) ≤ K ≤ 2^(D−1).

The K-bit head and its complement yield complementary functions, so there are at most 2^(K−1) distinct function orbits. For equality, take K input letters and responders indexed by all length-K patterns starting with zero. Each responder returns the bit at the last letter. This needs one delayed state. Taking a suitable subset of the patterns realizes any intermediate D with the same lower bound. For the upper bound, retain one coordinate per behavior orbit. An arbitrary nonempty column on those D coordinates has at most 2^(D−1) possible complement orbits. The broadcast construction below attains this.

All survivors of a nonempty paid prefix agree on every paid answer. Consequently those words cover exactly one signed slot, regardless of how many there are. One observation per slot suffices in the realizable case. A different inference rule could infer correlations between the slots. Whole-slot inversion followed by a cold refit preserves predictions for a strict vote. For an empty or tied slot both orientations default to zero, so the predictions there reverse.

## Exact number of delayed states

Consider all prefixes h including reset. Two prefixes can share a delayed state precisely when

    C(hu) = C(gu) for every nonempty continuation u.

Necessity follows because a common delayed state gives the same index **and** sign after each continuation. Even opposite future columns require separation. Conversely equality of these future functions gives equal columns on the next event, and equivalent successors on that event. This defines a well-formed edge machine attaining the lower bound. The current answer at h is already emitted and need not be reproduced at g. A return to reset after a positive word does count.

Equivalently minimize every responder as an edge machine using positive futures, then count the reachable tuples of those residual states. Distinct tuples have a separating future in some coordinate. Duplicate or globally complemented responders add no distinguishing power. The result applies simultaneously to signed and unsigned parameter minima. With a letters and S states, aS must also be at least B. A binary register needs at least ceil(log2 S) bits to encode its reachable states. These claims concern explicit finite machines and exact answers on all nonempty words.

## Families separating readout size and graph size

* A unary responder answers one exactly on lengths divisible by n. Add its complement. There is one signed slot. Every pair of residues is separated by extending one to the next positive multiple, so exactly n states are required. The reader checks n equal to 2, 17 and 64. Even one slot can encode an entire function through its signs up to an overall bit.
* With m ≥ 3 responders and three events, keep an address modulo m, initially zero. Each responder stores a private bit. Event 0 rotates the address and event 1 toggles the addressed bit. Only a test event 2 can emit one, and only at the addressed responder if its bit is set. Each responder has a Moore implementation with 2m+1 states, including a copy for a successful test. The columns are zero and the m unit vectors. Thus K = m+1. The graph needs exactly m·2^m states. All pairs of address and bit vector are reachable. At equal addresses select a differing bit by rotations and test it. At distinct addresses the two tests refer to different coordinates. If both would give zero, toggle and test instead.
* In the broadcast version each responder always emits its current bit. Now every bit vector occurs, attaining K = 2^(m−1). Every pair of vectors is separated by a rotation, which leaves bits unchanged. Equal vectors at different addresses are separated by a toggle. The state count remains m·2^m.

The reader checks both variants for m from 3 through 5. At m = 5 the addressed version needs 160 delayed states despite only six fitted bits. A separate test checks refusal at the maximum 256-state cap for m = 6.

## Case 12

The reader uses the earlier [word generator](check_threshold.py) and independently enumerates the 3^9 transition tables and all label completions surviving the first 16 observations. Four named survivors give two behaviors. Their synchronized product has eight reachable states. All 28 pairs have a one-event distinguishing continuation. Four columns need two signed slots. Both signed and unsigned implementations use eight states, 24 edges and 227 D01 bytes. The smaller head gives no reduction in graph bytes here.

The first nonconstant column occurs at word 200. Its complement occurs at 2000. Only paid position 25 distinguishes the continuations, and it lands in the latter orientation. When this bit rises, positions 37, 40, 47, 48, 59 and 63 fall among the 64 goals. Seven other positions rise.

| Rule | Lower reply hits | Higher reply hits | Exact on all nonempty words |
| --- | ---: | ---: | --- |
| Signed or reloaded | 64 | 64 | Both |
| Signed with orientation flipped and refitted | 64 | 64 | Both |
| Unsigned | 58 | 64 | Higher only |
| Polarity erased on the initially uncovered slot | 58 | 58 | Neither |
| Fresh first compatible table | 64 | 64 | Sample checked |

The independent reader forms the full named product before minimization, marks distinguishable state pairs by explicit suffixes and reconstructs canonical emitted codes and D01 bytes. It checks all reachable transitions, both evidence orders, empty-slot behavior, all graded cases and the entire reversal record. It shares the D01 interpreter. Work receipts count source cells and component transition lookups. They omit sorting, refinement and serialization work. This is an engineering regression with no learning or generalization claim.

From the evidence directory run

```sh
PYTHONPATH=. python -B splice/review/test_polarity_check.py
PYTHONPATH=. python -B splice/review/polarity_check.py | cmp - splice/review/polarity_check.json
```

The six tests include all 2,080 unordered pairs with repetition of two-state two-letter labeled machines in both modes. Other checks cover all permutations and independent output flips of the four survivors with redundant copies, malformed letters, cold refitting and exact cap boundaries.
