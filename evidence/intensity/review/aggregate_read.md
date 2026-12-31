# Paired results and first observed success

Run in the evidence root in the project CPU environment.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest intensity.review.test_aggregate_read
python -B -m intensity.review.aggregate_read
python -B -m intensity.review.early_read
```

The last command uses the 100, 1,000 and 10,000 checkpoints per group
in `work/.cache/intensity/practice` or the directory given by `--store`.
It regenerates the untrained network from each initialization seed and
checks all eight sets of weights against their practice digests.

## What was checked

The aggregate reader independently rebuilds every field of `scores`
and the 7,730 signed vectors and intervals of `contrasts`. It traces
12,240 grades back through masks, eligible costs, releases, paid prefix
hashes and paired group indices. It also checks 480 selector deployments
against their two committed offers and recorded signs. It uses the
recorded masks for the previously assessed endpoints, and verifies the
service summaries from 2,480 requests including cumulative charges,
amounts retained, deadlines, eligibility and mask counts. There were
zero cap failures. Of those service requests 1,174 fell below .9
quality. The service run cost is the recorded client bill. The table
of stage costs omits some charges, including separate setup and
secondary fit times, and cannot be summed as an all-experiment bill.

The separate early reader reconstructs all 1,440 issued graphs at one,
two, four and eight orders. It checks proposals and trace hashes,
integer execution, charges, the fresh three-parameter fit, masks and
forecasts. It also checks 160 cold service matches. Identical inputs
to the same editor share a numerical replay. The 1,600 distinct
searches include the counterfactual checks below. Each early issue
records its own charge. The 3,715,200 trial count sums raw proposals,
including repeats.

The zero-order forecast is zero under minimum norm. The label
`initial` refers instead to an untrained proposal network at each
given evidence budget. At one and two orders only Live was issued.
Every branch emits zero until the last tick of the second order.
Only the final impulse can be nonzero. The original first projection
already emits 2,304 there, so the intercept and original pair span
every obtainable response on both prefixes. No alternative can
recover the positive complexity penalty. The guard must preserve the
original pair. Replaying all 1,120 imputed choices confirmed this
argument. The `primitives` entries through 16 repeat the zero-order
quality because the first purchase requires 18 moves.

## Censoring matters

The curves visit 0, 1, 2, 4, 8, 16 and 32 orders. Only the last point
differs between the two curves. The frozen version recalibrates the
16-order release. The fresh version fits another program at 32.
First success means at least 1,844 of 2,048 readings pass on an
observed checkpoint. The exact crossing between observations is
unknown. A never-success gets 576 moves in the capped mean, the same
cost as first success at 32. A later failure leaves first success
unchanged.

| Curve | Never observed | First at 32 | Later failed | Passed at 32 |
|---|---:|---:|---:|---:|
| Frozen | 325 | 6 | 0 | 315 |
| Fresh | 224 | 107 | 5 | 411 |

Each row describes 640 dependent histories from eight groups. On
Uniform Window, Live has the same capped mean of 540 moves on both
curves despite first success in two frozen histories versus eight
fresh. The fresh endpoint passes seven. Uniform Motion group 611302
falls from 1,875 hits at 16 to 210 at the fresh endpoint. The receipt
lists all five reversals with order, first hits and final hits.
Censoring arrays give never observed, first at 32, later failed at
the endpoint and any later failure, respectively.

## Direction and limits

Treatment minus comparator is positive for better quality. Harm is
deletion minus misleading, positive for damage. CPU is 80 percent
of the comparator's capped cost minus Retain's capped cost, divided
by five seconds. The primary selection ceiling at 32 maximizes over
the frozen seed and frozen edited program on each group. The
additional `at32` arrays separate that comparison from a full rebuild,
giving paired ceiling, learned choice, squared-error choice and fresh
Consensus hits out of 16,384. Only the measured pair of programs and
the prescribed readout are bounded. On Design even the fresh pair
ceiling falls short of Consensus by 94 Window and 69 Motion hits.
On Uniform the fresh pair ceiling exceeds it by 106 and 91.

All intervals span the full range of −100 to +100 points. The
simultaneous Hoeffding radius is 1.904512 in fraction units, with
eight groups and the registered 50,000 allowance. Among the 7,730
vectors, 2,880 are zero and 3,405 distinct vectors remain including
zero after identifying sign reversals. Sharing groups, histories,
noise and training across conditions precludes treating the many
contrasts or individual readings as independent replicates. These
checks reproduce the exploratory arithmetic. They cannot establish
independence of historical executions, clock accuracy, independence
of group generation or post-selection coverage.
