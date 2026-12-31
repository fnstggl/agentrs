# First attainment on the two span histories

Run from the evidence root in the project environment.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m unittest marking.review.test_curve_read
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m marking.review.curve_read
```

The reader needs all eight checkpoint types per practice history in
`work/.cache/marking/learn`, or another location via `--store`. It uses
the earlier independent site and state-machine readers. It verifies the
shared eight-order prefix against both complete tapes, then checks the
flag-zero release, its two sign updates and all learned choices at four
and eight orders. This includes every retained parent, forecast, offer,
no-edit comparison and compressed search-log digest. It checks program
bytes, transitions, held predictions, charges and deadlines. For the
earlier verified endpoints at 16 and 32, it conditions on the committed
program choices and itemized fit totals and recomputes predictions,
orientation, refit charges and grades. It also checks the eight-order
Live prediction digest from both service receipts.

First attainment uses fresh releases only. The 32-order sign refit of
the 16-order graph has its own column. A null entry in `live_first`
indicates censoring. A recorded 32 means actual first attainment at the
last endpoint. Both cost 832 actions. The price is the hypothetical
purchase cost at this crossing within an already collected tape. It
does not measure realized stopping, cumulative processor time or
performance at unexamined prefixes. Every primitive budget through
16 actions retains the starting prediction since a complete order
requires 26. A later fresh score below .95 counts as a reversal even
if an even later release returns above the threshold.

All 760 early and 1,920 terminal or refit grades matched. Five dynamic
four-order prefixes admit all 142,560 parents. The early induction cost
reaches 3.666 CPU seconds rounded up and 509,736 KiB peak. The archived
early test uses release eligibility alone. All original acquisition
costs independently pass the acquisition cap. None of the scored
programs timed out. Times are recorded inputs. The checks cannot establish
historical timing, process isolation or performance on another host.

Of 640 paths, 63 never cross. Two cross at 16 then reverse at fresh 32,
both on Ent. They are group 527404 Sequence with repetition and 527407
Concurrent with the scaled rotated credit control. Neither is Live.

| Live | At 16 | First at 32 | Unreached | Mean capped actions |
|---|---:|---:|---:|---:|
| Uniform Sequence | 0 | 4 | 4 | 832 |
| Uniform Concurrent | 0 | 6 | 2 | 832 |
| Ent Sequence | 1 | 6 | 1 | 780 |
| Ent Concurrent | 3 | 4 | 1 | 676 |

No changed Live path reached the target before 16. Rewire group
527400 starts at the target because of a flag-zero alias. The reader
checks all 80 curve cells, the earlier family count of 17,810 and all
1,050 added paired contrasts. With eight groups and the preallocated
50,000 comparisons, the Hoeffding radius exceeds one on the unit scale.
Every interval contains zero regardless of the observed advantage.
