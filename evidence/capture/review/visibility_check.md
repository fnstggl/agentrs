# Independent replay of capture diagnostics

Run from the evidence directory using NumPy and the archived public records.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m capture.review.visibility_check | cmp - capture/review/visibility_check.json
python -B -m capture.review.limits_check | cmp - capture/review/limits_check.json
python -B -m unittest capture.review.test_visibility_check
```

The readers also accept a single path to their respective JSON record. Both the archived data and the acquisition copies yielded identical results. The checks make no new port calls.

## Draws, deployment and original experiments

The [reader](visibility_check.py) draws columns from a shrinking pool, constructs the two assignments, evaluates all arithmetic and applies simultaneous buffer updates. The supplied compiler reproduces the graph bytes. A [separate interpreter](../../rollup/review/rollup_math.py) packs the two tokens and checks all tick outputs. The [receipt](visibility_check.json) covers 80 reference programs, every goal hash, the reverse-sign and offset sentinels, and every saved probe answer, pair count and first witness. All 133,120 goal ticks agreed. The largest program had 7,011 serialized bytes. Maximum counts were 77 nodes and four cells. The reverse sentinel retains agreement exactly at zeros.

The reference uses the drawn sign. In a separate check, fitting the sign on all 16 logs recovered it in each of the 128 structural blocks. Using just the openings tied on group 2 in both laws, giving a positive sign where the reference used a negative one. The two laws have identical opening replies. The first dense discrepancy appeared on purchase three in 12 groups, four in three groups and five in one group.

The original experiment charged 2,048 resets, including 256 openings, 98,304 settings, 32,768 tokens and 16,384 replies. The 8,736 common-suffix comparisons reused those purchases.

| Original probe | Guard pairs | Copy pairs |
| --- | ---: | ---: |
| Different final reply with seven trailing zeros | 663 | 841 |
| Equal first reply and later discrepancy with a random common suffix | 279 | 200 |
| Also a differing first write strictly below the other buffer on at least one history | 268 | 194 |
| Also identical value in the other buffer after the first row | 227 | 165 |

Both laws missed the long-memory witness in group 7 on the zero suffix. The random suffixes found a masked pair in 15 Guard and eight Copy groups. All misses remain in the receipt. The final row of the table is a stricter, retrospective check on the same logged pairs. The receipt gives each suffix block separately, including the zero suffix. Copy's zero continuation swaps the buffers at every tick, preserving their maximum. Equal first replies cannot diverge on that continuation.

## Supplementary recorded witnesses

The [finite reader](limits_check.py) checks every supplied inquiry and reply, including commissioning, common suffixes, delayed discrimination, the actual first writes and the strict losing comparison. It reconstructs the same 117,649 possible first inputs per controller by base-seven digits. Under a zero continuation, Guard can finish nonzero exactly when both initial buffer values are nonnegative with at least one positive. A negative buffer forces its partner to zero, leaving the maximum at zero. Copy preserves the first maximum. For the second test, the reader sorts the distinct buffer and mask triples and rechecks the recorded stopping pair, candidate counts and first separating row.

The [supplementary receipt](limits_check.json) covers 32 terminal and 32 delayed witnesses. All passed. The 64 blocks charged 256 more resets including 128 openings, 12,288 settings, 4,096 tokens and 2,048 replies. The privileged calculations evaluated 3,764,768 first-row possibilities and 8,706,026 second-row possibilities across the examined states. These are evaluator computations. No new probe was submitted. In groups 2 and 6 the stored masked pair changes both buffer values, so attributing the effect to one particular write remains uncertain. The other 14 groups in each law differ in only one buffer immediately after the write.

The eighth reply cannot always be computed from the last seven rows. On the second question, the first visible reply and the common second row together cannot always determine the next reply. They leave identification from ordinary purchases and the ability of a learner to synthesize these calculations open.
