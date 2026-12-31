# Independent replay of interval visibility

From the evidence directory, run the following commands on a folder containing the extracted `visibility/` records. The optional path defaults to `intervals/.cache`. The original summary is read from that folder or from `intervals/visibility.json`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m intervals.review.interval_check intervals/.cache | cmp - intervals/review/interval_check.json
python -B -m intervals.review.impulse
python -B -m unittest intervals.review.test_interval_check
```

The [reader](interval_check.py) draws columns from a shrinking pool and generates all five laws. It recovers each interval sum by subtracting a stored prefix from the cumulative sum. The prefix advances to immediately before the boundary tick. Cascade uses the newly computed A in the second comparison. Feedback uses both previous totals. The compiler is shared with the experiment. A [separate interpreter](../../rollup/review/rollup_math.py) packs the base-seven inputs and applies simultaneous cell writes to the serialized graphs. It checks every measured and goal tick. The reader never imports the interval host.

## Results

The [receipt](interval_check.json) verifies the source key, all 80 records, 4,096 reset commitments, every signed reply, pair counts and first witnesses, all sign losses and the full summary. Dense used 2,560 resets and common-suffix clones used 1,536. Together these cost 196,608 settings, 65,536 packed tokens and 32,768 replies. There were 176 clones, each with two openings. CPU sums and the maximum process high-water mark are as recorded. The checks establish internal consistency of the commitments and numeric ranges of the resource receipts. They cannot reconstruct historical clocks.

All 133,120 held ticks of the 80 reference programs matched. The largest graph used 10,972 bytes. Maxima were 81 nodes and four cells. A three-leaf expression has absolute value at most nine. Each total has magnitude at most 117 at the declared horizon, so the signed difference is bounded by 234 and each signal-to-total comparison by 126. The largest absolute goal value observed was 55. First replies matched signed P − Q in both structural laws. Twin openings agreed. The first dense discrepancy was on purchase three in 15 groups and purchase four in group 2. Fitting only the two opening logs tied in four groups per structural law and the positive tie break disagreed with the drawn sign in three. Fitting every complete structural block or either dense cap recovered the sign.

| Original comparisons | Cascade | Feedback |
| --- | ---: | ---: |
| Common-suffix pairs | 4,368 | 4,368 |
| Different final answers | 1,417 | 1,473 |
| Same first answer and later disagreement | 285 | 273 |
| Groups without a final difference | 6 | 4 |
| Groups without delayed disagreement | 0 | 0 |

Equal first answers and different later answers under exactly the same continuation preclude predicting the future from the current visible difference alone. The [evaluator-only supplement](impulse.md) separately addresses the ten original misses with new probes and charges. It leaves all original observations unchanged.
