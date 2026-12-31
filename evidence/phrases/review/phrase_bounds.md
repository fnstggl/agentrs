# What a prefix quote identifies

Development calculation from [the public model](../plan.md). Run with one CPU thread from `evidence/`.

```
python -m phrases.review.phrase_bounds > /tmp/phrase_bounds.json
cmp /tmp/phrase_bounds.json phrases/review/phrase_bounds.json
python -m unittest phrases.review.test_phrase_bounds
```

The reader uses a forward path relaxation of savings for Optimal and separately retiles each prefix from the right for Suffix. Production imports occur only for a differential check of worlds, registered goals and prices. The adversarial and long-price demonstrations in `phrase_limits.py` run on invented inputs only. There were no adaptive acquisitions on development installations here.

## Observable and unobservable distinctions

Normalize orientation at the all-space opening. A differing directed entry is visible on its two-glyph word, where the second change is 1 or 4. One active glyph is always 4 on either structural law. Line separates on any permitted pair and Key on its discounted glyph. Spaces can pad any short witness to 28 without changing its prefix.

The two policies tie through length three on every relation. A triple, if available, costs 8 against 9 or 12. Without it a rightmost available pair either saves three or ties another possible pair. At length four every **legal source matrix** admits a distinction. It has 288 directed entries, more than the 276 possible without loops or reciprocal links. For a loop or reciprocal link (a,b), the word a,b,a,b gives changes (4,1,3,2) and (4,1,3,4). This guarantee uses the source row sizes. A compiled empty relation would yield Line under either rule.

One already exposed predecessor can suppress the evidence for a permission. Let the common set for every group be 1 and 4 through 14. Delete 4 except in row 2, which deletes 1. Add 15 except in row 1, which adds either 2 or 3. Under either law the word (1,2) distinguishes the alternatives but (4,1,2) gives (4,1,4) under both. This is a shortest masking context for a changed forward pair.

For all eight registered matrices the partition into quartets is uniquely determined by the full relation. There are still four possible assignments of common sets for 438801 and two each for 438803 and 438806. The other five have one. The checker enumerates every candidate quartet, intersects its one-edit neighborhoods and counts all covers with and without multiplicities. Publicly legal examples can have many more aliases. With 24 identical rows every partition works, and each group can have any of 144 one-edit centers. All further responses are identical for those explanations.

## Size of the observable family

A fixed group of four has 1,120,716,721,435,948 distinct ordered tuples of rows. For a fixed center U each row replaces one of twelve entries by one of twelve outside. Classify the four deletion choices and four additions separately by equality pattern. There are 15 partitions of four labels for each. If a pattern uses h symbols it has (12) falling h realizations. For each such ordered tuple count possible centers as follows.

* U always works. A center at one swap from U works exactly if for each row either the deletion agrees or the addition agrees, exclusively. Include the unused symbols, whose row masks are empty, and count complementary masks.
* A center at two swaps must contain all the indicated edits among its two deletions and two additions. Choose unused symbols to complete each pair. Larger distances are impossible by the triangle inequality.
* Weight each construction by the reciprocal of this number of possible centers. The tests check all 225 patterns independently by direct set intersections.

Multiply the sixth power of the tuple count by 24! / ((4!)^6 × 6!) to upper-bound distinct matrices. To lower-bound them, draw each ordered tuple independently and uniformly among distinct tuples for a fixed partition. Each individual row is uniform by column symmetry. Of 240 cross-group pairs, each has probability (1+144+4356)/C(24,12) of being within two replacements. Any different admissible partition needs at least two mixed quartets, each with at least three distinct cross-group pairs this close. Bound the probability of any alternative by the expected number of close pairs divided by six. Thus at least 90147/96577 of counted constructions are unique. The matrix support has log base two between 341.89668 and 341.99609. This is a cardinality bound, independent of unequal probabilities in the registered sampler. With orientation known there are twice as many structural functions as matrices, plus 25 nonstructural functions. Allowing both signs doubles the total.

## Lower limits at 16

**Even adaptive worst-case exact identification requires at least 17 purchases.** Disclose the true policy, orientation, partition and a common set U shared by all six groups. This case is legal. Maintain independent possible loss and gain sets for every row, initially twelve choices each. Whenever an unknown bit is needed, answer as U and remove that possibility until one remains. The last possible edit is forced. This preserves a nonempty product of admissible completions.

At any occurrence of j with predecessor i, all tile data centered on j consist of R(i,j) and, only if that holds and k follows, R(k,j). No other tile involves an entry in column j at that occurrence. For j outside U at most one gain possibility can be eliminated. An informative first test is false and stops the second, and a true first test was already forced. For j in U at most two loss possibilities can be eliminated. This argument even permits observing the individual relevant bits. Thus recovery requires at least 24 × 11 outside centers plus 24 × 11 / 2 inside, or 396 eligible positions. Fourteen discretionary words offer only 378. Any remaining choice gives distinct legal matrices with identical transcript, separated by an isolated pair. The executable adversary exhibits this for two feedback histories. The argument applies to arbitrary adaptive decisions and establishes no distributional ceiling at 16.

**Fixed universal identification requires at least 23 purchases.** If two directed occurrences i→j and i→k are absent, use a common U excluding j,k. All rows have the same loss. Row i adds j or k, and every other row adds a third exterior glyph. A reverse test using (j,i) or (k,i) requires a preceding attachment to j or k, hence one of the missing forward occurrences. Thus no word in this design can distinguish the alternatives. At least 23 distinct outgoing adjacencies per row are necessary, totaling 552, or 21 discretionary purchases after the two openings.

A complementary calculation permits arbitrary independent forward and reverse bits at every adjacency. Determinize the last two observed changes and the possible preceding forward bit. A singleton yields 4, a pair 5 minus the last change, a triple 8 minus both changes. Take the least value or the longest available tile. Counting all reply vectors of length 28 in this relaxation gives upper bounds 825,604,416 for Optimal and 1,183,750,305 for Suffix. The closure also proves every true change is in 1 through 4. Every legal deployed candidate of these forms therefore has exactly one viable sign once paid spaces are present. The fresh sign cannot rescue a frozen error at 32. A wrong sign always misses.

## A constructive price and the initial readout

The two openings and 62 extra words cost 1,920 actions, outside the study cap. Nine isolated pairs per word cover all but one entry per row, which is determined by row size. Test columns 1 through 23 in row-major order. After 61 discretionary words, all of the first 23 rows and twenty entries of the last row are known. There is already a certified loop or reciprocal pair. Otherwise the first 23 glyphs must have exactly 23 × 11 = 253 links among themselves, the loopless antisymmetric maximum. Every one then attaches to 24, and at least eight positive links from 24 to them have already been seen. Use the final purchase for the last three isolated probes and this policy witness. Line and Key are already recognized by the absence of pair discounts or presence of a singleton discount. The checker recovers 96 invented structural cases this way. The separate all-entry reference in the main protocol costs 67 purchases. These bounds leave adaptive universal identification between 17 and 64. They do not settle it at 32 or foreclose a high or perfect empirical score at either budget.

The original Line feature is the constant 4. The best arbitrary deterministic head on each registered target set chooses its modal signed change. This coincides with the calibrated Line answer in every case. Across 45,056 positions per law the minimum errors were zero for Line and Flip, 1,859 for Key, 25,200 for Optimal and 23,902 for Suffix. Every one of the 225,280 registered changes agrees with the public evaluator. The receipt includes collision indices, whole-word and terminal agreement, and both regimes. No learned procedure or D01 execution is assessed here.
