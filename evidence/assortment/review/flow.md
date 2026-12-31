# Static prefix-flow contender

The two standard openings decode the display. Offer [1,255,255]. Under Sticky all six hold item zero. Any other result is the Static full-menu tally. If all six hold zero, [2,255,255] gives six votes for item one on Sticky and repeats the first tally on Static. On Sticky the remaining orders use an independent deterministic stream of masks of sizes two through five, with partial overlap between neighbors. The Static solver declines such a history by returning (None, work). A separate solver can use the same tape.

## Constructive purchases

Keep six partly revealed paths. To acquire the next step from a set P of already chosen items, offer the complement S of P. Require no unresolved path with a prefix set strictly contained in P. Thus all other paths have a first known choice in S. Subtract their histogram. What remains is the exact outgoing edge count from P. Append the recovered choices to those paths in a deterministic order. Paths through the same P can exchange tails without affecting any Static tally. This is why arbitrary matching is sufficient. A final singleton requires no purchase.

Complete reconstruction uses at most 1 + 6 × 6 full or reduced menus before any redundant orders. The cap can cut this process short. At each decision rank all eligible sets by the expected reduction in the best unrestricted conditional loss on the two goal strata. Ties after 14 decimal places favor a larger offer, a larger pending group, then lower mask. If every path is complete, fill remaining orders deterministically. The solver reconstructs from scratch at each deadline.

## Expected loss and an executable completion

For six independent uniform rankings the suffixes below acquired prefixes remain independent uniform orders conditional on the recovered flow. One may condition on the individual labeled prefixes first. The random suffix law depends only on their remaining sets, and all matchings of the flow give the same multiset of such sets. Also, observed counts of known choices on a menu depend only on earlier edges. These arguments survive a stopping rule and offer choices based solely on the paid history.

For a fresh final offer of size m, let r be the number of unresolved paths with no known choice in the offer. Their votes are independent and uniform among m items. Each unknown bin count has marginal distribution Binomial(r,1/m). The best integer histogram prediction with total r balances those votes as evenly as possible, by convexity of expected absolute loss. For an eligible offer S revealing g next choices, a future menu T contained in S gains a Binomial(g, |T|/|S|) number of known votes. Other menus already have known choices for those paths. This yields the exact one-step expected reduction in the unrestricted loss. It is a greedy rule.

One set of rankings must serve every goal. The solver optimizes each unfinished path in turn with the other five fixed. In the subset recursion, the cost of the next item i from remaining set A sums its incremental expected loss over future offers contained in A and containing i. A subset sum transform computes these costs. Minimize this cost plus the optimum on A without i. Up to 12 starts and five sweeps seek a joint solution. A match to the separate-histogram bound certifies the conditional optimum to numerical precision. There is no guarantee of reaching it on every prefix. The posterior interpretation is specific to this buyer on the Static prior. Off-design evidence may be declined or carry a false posterior flag. The outer application still fits and charges its rotation head.

## Synthetic check

Across 256 separate synthetic Static rankings, exact fresh quality averaged .95476 at 16 and .99743 at 32. This integrates over all 255 final menus with the specified stratum weights. At 16 the ranking completion reached the separate-histogram bound within 1e−12 on 252 profiles and at 32 on all 256. Exact behavior on every final menu occurred in zero and 40 cases respectively. The largest observed CPU times in two runs were under .048 seconds per buyer and .062 seconds per solve, excluding external deployment, head fit and grading. These are implementation checks on the contender's own disjoint examples.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest assortment.review.test_choice
python -B -m assortment.review.flow_example | cmp - assortment/review/flow_example.json
```
