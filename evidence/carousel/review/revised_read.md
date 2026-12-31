# Matched credit on the same motion rows

## Separate trajectory reconstruction

The reader verifies the eight final local matched checkpoints against their public end digests and statistics commitments. It solves the ridge systems and checks the exact parameter digests. The separate sequence reader supplies the motion kernel, single-slate features, score formulas and graph serializer. No production inference or grade function is imported. The matched training algorithm and original table solver are inputs to this audit.

The public histories, selected upstream table digests and actual motion entries agree at every paired release. From these same starting rows, the reader checks every revised forecast, gain vector digest, maximum, residual fit and cumulative or paid stopping decision against its trace. Whenever the two binding paths pass through exactly the same precursor, the reader also compares the full forecast and feature digests across versions. It checks emitted program bytes for each chosen prefix and compares recorded cost sums. Intervention checks locate contact comparisons by the identities of their proposed movers, verify all dependent selectors, then derive the complete cut and operand-swap byte strings. The restored program is re-emitted from its selected links.

The six buyers produced 1,920 paths, including 768 protected bypasses, and 9,216 nontrivial stages. All 3,360 selected artifacts and 1,440 intervention artifacts matched. Across cuts there were 4,108 contact gates and 7,585 dependent selectors. The intervention log includes combined cost without a separate new timing meter. Its totals are checked for monotonicity only. The six trajectory loops took 33.65 CPU seconds, excluding compilation and the separate score join.

## Paired effects

Across 288 changed case, buyer and budget combinations, the learned first pair changed 202 times. The full trajectory changed 284 times and the released link set changed 223 times. The cumulative selector improved paid agreement by 61 hits at 16 and 132 on fresh 32. Among the 720 full-depth edge positions over fresh 32 Dwell paths, 119 installed delay, down from 132. No revised learned full-depth endpoint was pure delay.

The effects script joins archived scores on the same device, purchase history, goals and program digests. It accepts grade calculations as supplied and retains paired differences by original history. Across 144 changed case and buyer combinations per deadline, learned matches were as follows.

| Deadline | Original | Revised | Revised less original | Revised less cut |
|---|---:|---:|---:|---:|
| 16 | 11,473 | 11,471 | −2 | +741 |
| Frozen 32 | 11,506 | 11,481 | −25 | +624 |
| Fresh 32 | 15,597 | 15,555 | −42 | +358 |

There are 36,864 predictions per column and deadline. The revision changed many actions without improving overall held accuracy. At 16 the revised program outperformed its cut in 94 cases and underperformed in 46. Restoration, sham and identity agreed with the revised predictions, heads and grades. Each law and buyer result appears repeatedly within a history, so the totals describe eight groups. The results do not establish single-contact causes or superiority. In the effects receipt, ordinary comparisons use original then revised. The cut comparisons use cut then revised.

## Reproduce

Use the practice and sequence readers with the same one-thread numerical runtime. If needed, regenerate local matched statistics using the public practice archives and the existing motion simulator. The checkpoint contents remain local.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# Optional local reconstruction after building the motion simulator.
python -B -m carousel.matched 0 1 2 3 4 5 6 7
export SEQUENCE_MOTION="$(mktemp -d)/sequence_motion.so"
g++ -O3 -fPIC -shared -std=c++17 carousel/review/sequence_motion.cpp -o "$SEQUENCE_MOTION"
python -B -m unittest carousel.review.test_revised_read
python -B -m carousel.review.revised_read "$SEQUENCE_MOTION" | cmp - carousel/review/revised_read.json
python -B -m carousel.review.revised_effects | cmp - carousel/review/revised_effects.json
```
