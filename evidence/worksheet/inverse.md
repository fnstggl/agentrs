# Pooled inversion of a balanced formula

The [reader](inverse.py) accepts 1–32 complete eight-row workbooks with decoded replies. It fits both changed laws using just their public family. The simple-column alternatives and coding are handled separately.

```sh
mkdir -p worksheet/.cache
g++ -std=c++17 -O3 -fPIC -shared worksheet/inverse.cpp -o worksheet/.cache/worksheet_join.so
export WORKSHEET_INVERSE_LIB="$PWD/worksheet/.cache/worksheet_join.so"
python -B -m unittest worksheet.test_inverse
```

Call `models, stats = candidates(x, y, limit=128)` with integer arrays of shapes (sheets, 8, 8) and (sheets, 8). Each model contains the law, seven ordered comparisons in breadth-first order and the leaf permutation from left to right. Numeric IDs start at zero.

## Counting and sampling

For each law the [native search](inverse.cpp) records 56 comparison masks and eight masks of rows contradicting a proposed leaf. Each mask spans at most four 64-bit words. History updates the previous nonzero values **after** making the comparisons and clears them at each sheet boundary. A row matching all eight leaves has no effect on the constraints. Its entries still affect later comparisons.

Try each root in turn. On each side try every different second-level comparison. This fixes the rows reaching each of four terminal tests. For a terminal node and each ordered pair of distinct leaves keep all tests whose two branches avoid their respective contradiction masks. Empty paths are allowed. Exclude the two tests on the path. Join each pair of sibling nodes on disjoint leaves, retaining the two domains and the ordered four leaves. Index these half trees by the set of their leaves.

Join opposite halves on complementary sets, requiring different second-level comparisons. Remove each opposite second-level comparison from both terminal domains. The remaining four domains A, B, C, D must supply four different tests. Count all such choices by inclusion and exclusion over equalities. Start with the product of the four sizes. Subtract the six terms for a single pair equality. Add the three terms for two disjoint pair equalities and twice the four terms for a triple equality. Subtract six times the size of the full intersection. Each term multiplies the intersection sizes for its groups, including singleton groups. Thus four distinct tests get weight one. A single pair, two pairs, a triple or a quadruple get respectively 1−1, 1−2+1, 1−3+2 and 1−6+3+8−6, all zero.

Each legal ordered tree maps to a unique root, two half trees and terminal assignment. Conversely a counted choice uses seven distinct comparisons, a leaf permutation and only compatible outputs on every row. All-compatible rows alone admit all 47,128,584,222,720,000 trees per law. This shortcut uses mixed-radix unranking. Keep the counts as integers.

Cumulative counts give each completion one rank. Draw a reproducible uniform subset of pooled ranks without replacement using Floyd sampling, then shuffle. Recover each terminal choice by subtracting exact counts of the remaining distinct assignments. With completed counts and equal prior weights on the two laws this samples the conditional distribution of ordered formulas. Functional duplicates retain their prior multiplicities. Only a full returned list gives exact predictive frequencies by simple averaging. Single-column priors require separate weighting.

## Work and checks

The ceilings per law are 665,280 terminal test trials and 10,348,800 possible constructed halves before filtering. A fixed limit of 200,000 complementary half joins per law bounds the stored count blocks and the final join search. The optional `budget` argument allows 1–500,000 joins. A cap on one law never cancels the other. The separate `limit` allows 1–65,536 returned models.

In `stats` and each `stats["laws"][law]`, `complete` certifies a finished count, `count` is the exact integer or null, and `counted` is a lower bound. The pooled `truncated` is true if coverage is unknown or some completions were omitted. On exhaustion, sampling covers the counted prefix only. Empty output in that case leaves feasibility open. Work counters cover row comparisons, leaf checks, terminal trials, nonempty domains, halves, join attempts, stored blocks and terminal choices considered during unranking.

The [tests](test_inverse.py) compare whole solution sets to literal backtracking over both laws on two separately generated eight-sheet problems. They also check SQLite replay at 8, 16 and 32 sheets, repeatability, sampling without replacement, a one-join cap, free and contradictory records, and input validation. The tests use independent smoke seeds. No development outcomes enter the method.
