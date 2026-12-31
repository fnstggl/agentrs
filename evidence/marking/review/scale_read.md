# Replaying the larger editor training run

Use the project CPU environment from the evidence root.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m marking.review.scale_read
```

The [earlier manual reader](learn_read.md) supplies array checks, the two
linear backpropagation stages through SiLU, the output derivative and
Adam arithmetic. Reproduction requires both the original public records
and the extension, with matching `values` and `learn` files under
`work/.cache/marking`. Override the cache root with `--cache DIRECTORY`.
With only value arrays on disk, `--hashes-only` still runs every step and
checks all archived weight and score digests. It skips local weight files
and the redundant local extended log. The check accepts fresh clocks.

Each of eight histories uses blocks 0 through 9 then 11 through 100.
The previously opened validation block 10 is reserved throughout.
Rehearsal consumes block 0 at every step. Rotation moves targets by one
slot within a processor, retaining the processor and often the original
parent. The three paths start with identical parameters and independent
copies of the same batch generator. A single step count, generator and
moment pair per parameter continue across the 1,000-instance boundary.
The reader verifies each historical observation commitment and all sealed
arrays used to construct minibatches. It compares the repeated ten blocks
to the earlier logs independently of training recomputation.

The CPU report separates the measured update times for rebuilding the
original optimizer from the additional update times. Both are included
in the enclosing measurement, which also covers setup, loading and
validation. Additional practice collection and value construction are
shared once. Verification accepts the sealed candidate arrays as data.
It does not independently generate their labels or establish historical
timing or isolation. The numerical dependencies of the earlier readback
still apply. Comparisons below are on the same sampled one-register
validation devices used before scaling. They do not test novel processor
families or deployed graph creation.

All 57,600 losses and gradient norms agreed, with no clipping. The
second numerical path checked 72 further minibatches to maximum absolute
entrywise gradient difference 8.20e-8. All 72 prior snapshots and 24 new
ones matched, including fitted parameters, validation scores and chosen
edits. No held descriptor among 14,793 exactly matched one in its own
history's training data. The comparison covers 1,464,219 training rows.

| Ranking | Mean later errors at 1,000 | Mean at 10,000 | Groups favoring 10,000 |
|---|---:|---:|---:|
| Live | 7.29125 | 7.00375 | 6/8 |
| Shifted | 10.75625 | 10.97250 | 5/8 |
| Rehearsal | 7.62000 | 7.73000 | 3/8 |
| Smallest measured prefix loss | 4.20625 | 4.20625 | 0/8 |

Live changed the selected edit on 652 of 800 processors. The later error
declined on 282 processors, increased on 240 and tied on 278. Mean
accuracy improved by 0.225 percentage points, rounded. The larger Live
model beat matched rehearsal in seven groups and shifted feedback in all
eight. The prefix rule still won all eight groups. Every comparison array
in the receipt lists wins, ties and losses for the named model against its
earlier version or for scaled Live against the named comparator.
