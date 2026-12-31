# Independent readback of aggregate choice

These checks consume the recorded development archives. They do not contact a port, run training, or import the acquisition, compiler, search or grading implementation.

## What three offers identify

The first singleton fixes the rotation. For Static, swapping two tails at a common prefix set preserves every reply. If an offer meets the prefix set, each seat uses its own prefix. Otherwise both seats use the exchanged tails and their aggregate is unchanged. The checker gives a concrete twin, tests all 255 masks, and distinguishes the twins under Sticky with [12,12,7]. Seven of eight measured Static profiles also have explicit swaps of this kind. Those examples diagnose realized structure after evaluation. They do not yield a lower bound on Static predictive accuracy.

For Sticky, even access to all two-offer histories need not identify the six rankings. Take independent swaps of adjacent blocks 01, 23 and 45, with 67 fixed at the end. Put the four rankings of even reversal parity on one side and the four odd on the other. Add two common ascending rankings to both. A fixed menu inspects at most one of the reversal bits. Two offers thus see at most two, with the same joint distribution on both sides. The checker confirms equality on 65,025 pairs, each legal after repeating its first mask. On [48,28,7] the endpoints are [4,1,1,0,0,0,0,0] and [3,2,1,0,0,0,0,0].

A separate proof uses triples of **predecessor sets**. For different items i,j,k, form masks M={k}∪A, N={j,k}∪B, P={i,j}∪C with A,B,C disjoint subsets of the remaining five items. The final count for i on [M,N,P] minus that on [N,N,P] is the number of rankings with static winners k on M, j on N and i on P. Retaining k through N prevents retention of j through P. No other carry is possible across either intersection. Consequently this difference counts rankings placing i before j before k with A after k, B after j, and C after i. Each other item has four possible positions relative to this chain. Finite differences across the four nested requirements (free, after i, after j, after k) recover the exact gap of every remaining item jointly. Repeating over orders recovers each triple marginal of the vector of predecessor sets. The checker verifies this identity for 336 ordered triples × 1,024 requirements using 688,128 simulated queries including duplicates on one parity fixture.

A nonzero signed difference of two population histograms with vanishing t-coordinate marginals needs at least 2^t distinct positive atoms. At t=0 use zero total mass. For larger t choose a varying coordinate and two distinct values with nonzero slices. In each slice, summing against an indicator of its fixed value shows that all marginals through t−1 vanish on the remaining coordinates. Induction gives at least 2^(t−1) positives in each. The predecessor vector determines the ranking. Six seats cannot support eight positive atoms, so all three-offer replies identify the unordered Sticky population. Any shorter witness extends to a six-offer sequence by repeating its first mask. The argument concerns access to all possible inquiries. It does not show that 16 or 32 suffice.

## Measured checks

* The fixed schedules and Breadth have 160 distinct case slots. The reader rebuilds all 5,120 orders and pre-reply seals, checks tariff and roster, and simulates the entire device from the stated random draws. It uses inverse rank matrices, simultaneous retention, and tally histograms. The pairing across buyers and laws leaves eight independent groups.
* The base replay derives both-law choices for all 40,320 orders. It regenerates the common fit, two banks, every supported mode, all restarts, all 23,461 edits and individual hashes of the full gain vectors. The C++ helper optionally accelerates summing bin membership. Uniform tie handling and logged trial totals agree in 1,600 releases. The repeated sweep decisions use only the paid prefix.
* Breadth is checked separately by reconstructing prefix sets, uncovered voters and candidate menus. All 1,295 logged gains match the independent rational calculation within absolute 1e−15. Scores in read_breadth.json are [best separate-histogram expectation, achieved expectation, exact equality]. Given independent uniform Static rankings, unrevealed suffixes are conditionally uniform. Revealed paths matched at a common prefix set have the same available continuation set, so their unobserved assignment does not change this calculation. On each menu each unresolved bin has a binomial count. Allocating the residual votes by increasing marginal expected absolute loss gives an upper bound even without enforcing one common ranking completion for all goals. Each of the 16 fitted Static completions attains its own conditional bound exactly in rational arithmetic. This verifies the outcome without replaying the completion optimizer's internal steps or proving the buying policy optimal. The bound is conditional on this experiment and its prior. Sticky declines were checked against the full base climb.
* The grade reader assembles D01 bytes independently and compares hashes, structural charge including tables, caps, raw counts and all eight rotation losses, including smallest-index ties. The shared typed VM runs on every paid and future token per distinct graph per unit. The scalar VM also checks the first and last sequences. A repeated release is reassembled and reuses the verified calculations after a byte digest match. Every grade is compared to independent direct arithmetic for both goal strata, their stored bytes and the exact score. The four base schedules include 1,760 artifacts counting privileged references and 2,720 head fits. Flow adds 80 artifacts and 120 head fits. All are eligible under the stored charges. Ten frozen base releases change their fitted rotation on the enlarged prefix.
* For each changed cell, read_*_grade.json records [eligible matching votes out of 12,288, perfect sampled releases, exact behavioral matches, fitted rotation disagreements] over eight groups. The last three entries count raw outcomes. Exact equivalence uses all 255 Static masks or unordered equality of Sticky rankings by the preceding argument. The two laws separate on singleton-to-full sequences. Hashes and recorded timing arithmetic check consistency only. Neither execution time nor chronological process isolation can be certified from these files.

## Reproduction

Run from the evidence directory with Python, NumPy and the project D01 library. The local shared library is optional and is not a release artifact.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
r=assortment/review
scratch=$(mktemp -d)
c++ -std=c++17 -O3 -fPIC -shared "$r/read_masks.cpp" -o "$scratch/read_masks.so"
export ASSORTMENT_READ_MASKS="$scratch/read_masks.so"
python -B -m unittest assortment.review.test_read
python -B -m assortment.review.read_limits | cmp - "$r/read_limits.json"
python -B -m assortment.review.read_tapes plain pairs wide | cmp - "$r/read_fixed.json"
python -B -m assortment.review.read_breadth | cmp - "$r/read_breadth.json"
python -B -m assortment.review.read_search plain pairs wide breadth | cmp - "$r/read_search.json"
python -B -m assortment.review.read_grade base-plain base-pairs base-wide base-breadth | cmp - "$r/read_base_grade.json"
python -B -m assortment.review.read_grade flow-breadth | cmp - "$r/read_flow_grade.json"
```
