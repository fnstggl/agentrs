# Independent eight-column certificate

The [fixed protocol](block8.md) specifies 60 pairs per key and law. Within each pair the 128 existing goals form 16 consecutive blocks. Each block's 70 quartets are checked by the independent integer recurrence in [the rank review](check_rank.md). A passing quartet requires a miss in at least one column, on at least one of the two rows. An exhaustive incidence product tests each possible set of simultaneously correct columns. Its entries range from 0 to 70 and fit in one unsigned byte. The test suite separately finds minimum sets of omitted columns meeting every passing quartet.

The archive decomposes into a canonical JSON array in key and law order. Each entry holds the original row pairs and 16 records per pair. Each record holds the 70-bit conflict mask as 18 hexadecimal digits and the optimal set of retained columns as an integer. The least significant bits denote the lexicographically first quartet and the first column. The summary histogram counts blocks by forced misses, including zero.

| Group | Cells | Original forced misses | Eight-column forced misses | Accuracy ceiling |
|---|---:|---:|---:|---:|
| Touch | 122,880 | 9,768 | 15,928 | 87.04% |
| Fuse | 122,880 | 7,962 | 10,913 | 91.12% |
| Combined | 245,760 | 17,730 | 26,841 | 89.08% |

All 16 key and law bounds strengthened. Seven of eight Touch groups and three of eight Fuse groups have a ceiling below 90%. Across 15,360 blocks there are 362,873 passing quartets out of 1,075,200. The number of passing quartets includes overlapping conflicts, and only the certified minimum number of missed cells per block is additive.

This exploratory bound concerns a frozen feature shared within each clone group, two other fixed features n and b, and arbitrary per-clone real linear heads. Even that freedom leaves the aggregate below 90% on this particular panel. The argument allows no statement about the attainable accuracy of an unrestricted three-feature head, different purchases, or a population of new fonts. Pooled values weight all permutations, including repeated suffixes. The two counts of forced misses apply separately to the same cells. There were no new measurements or training. The single-thread replay used about six CPU seconds.

Run from the evidence directory with NumPy.

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m spacing.review.block8 | cmp - spacing/review/block8.json
python -B -m unittest spacing.review.test_block8
```
