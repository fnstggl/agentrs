# Cross-check of the sixteen-column bound

The reader checks [the proposed overlap calculation](../overlap.md) on the same anchor-scan clone panel and the same 60 disjoint clone pairs in each of 16 cases. It reads the independently generated eight-column records and reconstructs all 16-column conflicts directly from the independent width model and the exact trace recurrence in [the rank review](check_rank.md). It uses no native cover code.

For one 16-column block label the passing quartets by a 1,820-bit integer C in lexicographic position order. Split every candidate subset into two bytes a and b. For each a, form L(a) containing every quartet whose first-half members all appear in a. Likewise H(b) for the second half. An empty half of a quartet is always included. The pair is legal exactly when the intersection of C, L(a) and H(b) is empty. Discard half-choices already illegal with the empty partner. For each remaining first half consider second halves in decreasing size and increasing mask order. The first legal partner gives the maximum size with the smallest mask at that size. Skip combinations that cannot reach the current maximum even by size. Ties remain eligible until the minimum full unsigned mask is known. The tests compare with explicit removal of forbidden supersets on synthetic examples.

The independent 16-column calculation reproduced every per-group digest of unpadded hexadecimal conflict masks. All 7,680 optimum subsets matched including ties. No block weakened the combined bound for its two eight-column halves. The 15,360 earlier subsets, their conflict mask digests and the reported loss and passing counts for both block sizes also matched. Of 13,977,600 sixteen-column quartet tests, 4,702,495 passed. The full replay took about 20 CPU seconds. No additional observations, fits or tuning were used.

| Group | Cells | Misses certified with eight | Misses certified with sixteen | Ceiling with sixteen |
|---|---:|---:|---:|---:|
| Touch | 122,880 | 15,928 | 23,302 | 81.04% |
| Fuse | 122,880 | 10,913 | 16,832 | 86.30% |
| Pooled | 245,760 | 26,841 | 40,134 | 83.67% |

Every Touch case and seven of eight Fuse cases have a bound below 90%. Fuse at key 61206 remains undecided at that threshold. The bound concerns the particular repeated clone panel with a common frozen third feature, n and b fixed, and per-clone linear heads at the later deadline. It cannot be added to the eight-column bound or generalized to new purchases, other feature maps or a distribution of fresh groups. An exact optimum over the quartet constraints still gives only a necessary condition for an actual predictor.

Run from the evidence directory after the eight-column check.

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest spacing.review.test_check_overlap
python -B -m spacing.review.check_overlap | cmp - spacing/review/check_overlap.json
```
