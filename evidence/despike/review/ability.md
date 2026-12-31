# What the stream can identify

The useful intervention here is to spread numeric *ranks*, concentrating individual age labels near the middle. A strong ordinary estimator can then learn the grouping directly from the paid observations. The following checks use only independent synthetic fixtures. They measure a supplied comparator, with no study outcomes or solver verification claim.

## Observable structure

For any threshold, a median passes the threshold exactly when a majority of its inputs pass. With a 0/7 probe both nested laws first return seven on some six-element high sets. Wide requires three from each of two groups, Deep two from each of three. Every larger positive set contains one. Wide has 300 minimum sets and Deep 270. Their union gives the support. A pair of supported ages co-occurs in 60 or 54 such sets respectively if it belongs together and 36 otherwise. Hence the behavior determines law, support and partition. Each single lag instead has a one-element minimum set. Constant probes distinguish the two output orientations in the clean channel.

This gives 71,352,343,782,720 Wide and 792,803,819,808,000 Deep functions before orientation. Each count is the number of 15-subsets times 15! divided by the outer group factorial and a within-group factorial for each group. One arbitrary 32-position probe fits in the first scored tick of a legal order, using reverse age order and three fillers. Even noiselessly, four outputs per order require at least five free orders to index both families. Noise gives every finite transcript positive likelihood under every layout.

There are exact fixed-schedule ties. Use consecutive groups on 0 through 14. Swap ages 0 and the group width, or replace age 0 by age 16. Orders periodic in the swapped distance make the two positions identical throughout the four ticks. Both hypotheses therefore have identical reply distributions. High ages {0,1,2,6,7,8} for Wide and {0,1,4,5,6,7} for Deep separate the respective pairs with the minimum six spikes. Polarity cannot fix the conflict while preserving constant behavior. For any frozen output its two clean scores sum to at most one, since an integer level never equals its reversal. A program already scoring above .5 on a fixed clean test can gain nothing there from refitting polarity.

### One group in 32 clean orders

The independent `clean_group` check uses only the first tick and assumes a grouped law and no noise. After opening, maintain an active positive set and a protected subset known essential within it. Give up to seven unprotected active ages levels 0 through 6, keep other active ages at seven and discarded ages at zero. Result seven drops the full batch. Result j below seven allows dropping the first j, while the next age is essential. This follows by thresholding at j and j+1. Essentiality persists on shrinking a positive set. Six protected ages suffice. At most three full seven-age drops fit beside them, so at most nine probes find a minimum set M.

Drop one known age from M. Its unselected group partners are exactly the outsiders that restore the result by themselves. Test all 26 outsiders in pairs at levels 7 and 6. Result seven identifies a qualifying first age. Retest the second singly whenever the result is at least six. In Wide there are two partners and a pair cannot activate an untouched group. In Deep there is one partner and each of two untouched triples can cause at most one spurious positive pair. Thus at most three retests suffice. The number of partners reveals the law. Replace each of the other five members of M by a found partner, one by one, to identify the remaining group members. Total orders including anchors are at most 2+9+13+3+5. This is a clean certificate for one group. A single noisy branch can invalidate it.

## One-tick design and ordinary search

For k low positions among 32, let W(t) count the subsets of t active leaves making a low result, via the two majority thresholds. The low-result CDF is the sum of W(t) times C(17,k−t) divided by C(32,k). Dynamic programming over eight successive bin sizes maximizes either the mass on singleton bins or the entropy after the channel. The former chooses 13,1,1,1,1,1,1,13 with probability .59567 Wide and .59542 Deep of a clean age certificate. The latter chooses 12,2,1,1,1,1,2,12 with nearly 2.979 noisy bits per reply. Both are one-tick prior optima. Permute the 32 positions and repeat the first three to preserve the counts in all four windows. The windows remain dependent.

For a specified low position, multiply each CDF summand by 32t/(15k) if active, or by 32(k−t)/(17k) if inactive. For a high position use 32−k and 15−t in place of k and t. Difference successive levels and mix with the symmetric noise. The resulting sum of marginal log odds is only a ranking heuristic. See [the algorithm](screen.md). The solver uses 64-bit blocks to score all 1,527,526 groupings on the guessed support under both polarities. An exact match requires majorities for both weak threshold directions. The resulting edit search can still miss the correct support or get stuck.

The separate `known_support` calculation discloses the actual sorted 15-set for one paired layout and enumerates all 3,055,052 signed hypotheses. Equal law probabilities imply per-partition prior inversely proportional to the number of partitions of that law. Each hit multiplies the unnormalized weight by 133. Integer evidence sums place the true signed model first in all eight combinations of law, schedule and budget here. This does not assume support is known to the public solver.

## Error limits and measurements

For a structural identification converse, disclose the law and polarity. With k possible clean symbols per free tick (2 or 8), replace the channel by drawing uniformly from the k symbols and then applying the same noise. This null experiment is independent of the hidden layout even with adaptive queries. Its probability of correct identification is at most one over the number of structures. For each tick the true probabilities of a hit, other allowed symbol and outside symbol are 133, k−1 and 8−k divided by 140. The corresponding likelihood ratios against the null are 133k/(132+k), k/(132+k) and 1. Sort all multinomial outcome types by likelihood ratio and fill the null success budget, allowing a fraction of the last type. This bounds exact recovery for every policy using such a publicly determined alphabet. At 16 the binary bound is .95030 Wide and .81742 Deep, rounding up. Eight levels or more orders make this particular bound extremely weak.

For a separate forecast limit, pair the drawn permutation with a swap of the first selected age and the first outside age, or the first age of the second group. Each operation is a prior-preserving involution. Reveal the unordered pair and orientation. With d differing paid symbols under a fixed schedule, the Bayes error is the chance of more rival than true hits plus half ties. The three weights are 133, 1, 6. Future i.i.d. disagreement is counted exactly by conditioning on the two swapped values and convolving the joint low-vote counts of each group. Summing P(F≤b,G>b) minus P(F≤b−1,G>b) over b gives P(F<G). The other direction has equal probability. Replacing one age changes about 19% of i.i.d. outputs. Exchanging ages within the support changes 24.48% Wide and 19.80% Deep. Half the disagreement times the pair error lower-bounds overall expected loss on each disclosed pair, allowing perfect stepped predictions. The reported averages cover 128 sampled orbits per law. These deliberately favorable pair limits are tiny. They give no useful universal impossibility at either deadline.

On 16 additional layouts the following are counts of exact support before and after edits, exact grouping, reaching .90 and the mean of two clean forecast strata.

| Schedule | Law | Orders | Initial | Final | Grouping | ≥.90 | Mean |
|---|---|---:|---:|---:|---:|---:|---:|
| Independent | Wide | 16 | 1 | 7 | 6 | 6 | .7642 |
| Independent | Deep | 16 | 2 | 4 | 4 | 4 | .6943 |
| Independent | Wide | 32 | 5 | 16 | 16 | 16 | 1 |
| Independent | Deep | 32 | 6 | 15 | 15 | 15 | .9808 |
| Singleton | Wide | 16 | 2 | 16 | 16 | 16 | 1 |
| Singleton | Deep | 16 | 2 | 15 | 15 | 15 | .9828 |
| Singleton | Wide | 32 | 12 | 16 | 16 | 16 | 1 |
| Singleton | Deep | 32 | 14 | 16 | 16 | 16 | 1 |

These results suggest limited room under informative probes. They do not establish universal saturation. Solver tests use the mathematical filter directly without VM lowering. The smaller `marginal_screen` test measures initial support only across 128 paired layouts.

From the evidence root with NumPy 2, use one CPU thread.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest despike.review.test_ability
python -B -m despike.review.ability
```

One complete run took 70.44 CPU seconds at 83,316 KiB peak. The slowest of 128 solver calls took 1.34 CPU seconds. Resource observations vary. The JSON reports CPU seconds and high-water KiB, including construction of the reusable partition tables on first use. Solver work counts all scored structures, including repeat edits, while polarity scores count two per structure. Each schedule uses 592 moves at 16 and 1,184 at 32.
