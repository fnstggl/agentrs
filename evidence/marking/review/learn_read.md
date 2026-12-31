# Editor training readback

Run from the evidence root with the project CPU environment.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest marking.review.test_learn_read
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m marking.review.learn_read
```

The default needs the 88 array blocks in `work/.cache/marking/values`
and local logs and snapshots in `work/.cache/marking/learn`. Pass
`--cache DIRECTORY` for another copy with the same layout.
`--hashes-only` still requires the value blocks and runs the full optimizer
against the public practice, values and learn receipts. It skips comparisons
to the separate local training log and parameter files. Reproduction needs
matching CPU numerical kernels. Cache clocks may vary.

The reader imports no training or acquisition code. It checks the array
layouts, hashes, sample counts, loss sums, coverage, episode partition and
block references. It takes the sealed per-edit examples as inputs. A
separate review covers how those examples were made. It initializes each
linear layer explicitly, draws batches, differentiates the three layers,
calculates the global gradient norm and maintains bias-corrected Adam moments.
It shares PyTorch's CPU random numbers, matrix arithmetic and SiLU kernels,
including the SiLU derivative. It uses neither automatic differentiation nor
a library optimizer. A separate double precision NumPy derivative checks
96 batches. Tests include a finite difference, ties, credit boundaries and
a clipped update. The fit clock is an archived measurement. Shared host and
example generation are separate. Timing checks cover containment of the
update charges, without certifying historical time or process isolation.

All 5,760 updates matched the measured losses and norms. The largest norm
was 1.8351 rounded up, below the clip at 2. The independent double precision check
agreed within 1.02e-7 per gradient element. All 72 weight digests and
arrays, score digests, mean squared errors and 7,200 device ratings matched.
No held parent descriptor among 14,793 was byte-identical to a training
descriptor in the same history. The 800 validation processors are fresh
draws from the same one-register practice family. They are reused across
snapshots and controls. The eight histories are the paired units.

| Ranking of the same candidate edits | Later errors per 128 marks |
|---|---:|
| Initial | 12.695 |
| Live after 100 | 8.5925 |
| Live after 1,000 | 7.29125 |
| First 100 repeated for equal steps | 7.62 |
| Shifted credit after 1,000 | 10.75625 |
| Smallest observed prefix loss | 4.20625 |
| Best later loss, diagnostic only | 1.2325 |

Each validation device has equal weight here. Updates sample a parent
uniformly within a block, giving processors with more retained parents
more weight. The optimizer targets average squared error on all three
positions. The table measures one selected edit per device. Their
objectives differ. Rotation keeps every target within its processor,
moves the two later slots within the same parent and moves the first
slot from the preceding parent's third slot, wrapping at the boundary.

Live after 1,000 improves on 100 and on shifted credit in all eight
groups. Its improvement over equal-step repetition is 0.32875 errors per
device, about 0.26 percentage points, with five group wins. The simple
prefix ranking wins every group by 3.085 fewer errors on average. These
data establish some within-family predictive learning. They leave any
benefit on the two-register task or during active purchasing untested.
