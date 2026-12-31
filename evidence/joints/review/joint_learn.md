# Independent readback of the first learned deployment

Use the same environment as [the pilot checks](joint_check.md). The following run from the evidence root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest joints.review.test_edits
python -B -m joints.review.joint_lineage
python -B -m joints.review.joint_learn
```

Both readers print their corresponding JSON receipt. Append `joints info`, for example, to restrict a reader to one buyer while preserving the full comparison radius. The combined application and lineage checks used about 16 single-thread CPU seconds.

## What is checked

The source reader checks practice identity, the public partition of 16 masks into seven shapes, the full 2,147-program ordering, winner indices against masks, commitment of the live forecast prefixes and equality of the first 16 with the later replayed path. It matches 320 logged identity checks against the full selected payload, excluding cost and provenance fields. It counts retention of the true binding from the recorded shape nominations. All orientations of a nominated shape are eligible under the live rule. Both original controls are always eligible. The training estimator, numerical nomination and optimization have separate reviews. This reader uses their retained decisions.

The application reader parses each canonical graph, validates its complete local transitions and terminal truth table as in the pilot, and executes the paid words and every held design. It derives both calibrated prices independently from integer likelihood ratios. Frozen 32 must preserve the 16-purchase graph. A second calculation inverts the edits against that live program. For cut, only the second lookup address changes to the first. Each local predicate then uses its diagonal at positions 00 and 11. Sham complements the second address relative to three and reverses every corresponding four-entry position readout. Restore must match each original byte. Sham and restore must match all observed and held bits, heads and scores. Tests include an invisible edit to an unused address and substitution of a stale head.

Charges for edited programs include live fitting when testing the cap. The recorded edit CPU fields in the cost table represent incremental work. Clocks are read from the records. No timing rerun, training replay or new simulation contributes to the measurements.

## Results

The reader checked 4,480 exports, 6,720 fitted applications and 1,720,320 held bit positions across all 14 new methods. No budget failures were observed. Largest absolute discrepancies were below 4.45e−16 for prices and 3.34e−16 for quality. Full and Pooled selected identical programs in all 320 cold decisions. Live differed from Pooled on 65.

At 16, the true binding survived nomination in all 64 changed buyer–case combinations. Live selected the actual masks in 16 of 32 Mesh and 1 of 32 Stop decisions. The remaining Stop choices include 10 incorrect orientations and 21 other shapes, including 18 unchanged clamp programs. Under cold 32, the true masks survived in 32 Mesh and 31 Stop decisions and were selected in 25 Mesh and 11 Stop. Repeats across buyers share installations and noise.

| Law | Readout | Cut reduced Q | Same Q | Cut increased Q |
| --- | --- | ---: | ---: | ---: |
| Mesh | 16 | 27 | 4 | 1 |
| Mesh | Frozen 32 | 25 | 4 | 3 |
| Mesh | Cold 32 | 30 | 2 | 0 |
| Stop | 16 | 11 | 18 | 3 |
| Stop | Frozen 32 | 9 | 18 | 5 |
| Stop | Cold 32 | 17 | 12 | 3 |

Thus the second address often matters. Cutting it sometimes helps. The conventional Challenge solver has higher mean Q than Live for Stop in all four buyers at all three readouts. Its comparisons with Mesh are mixed.

The receipt arrays use 16, frozen 32, cold 32 in that order. Each `live` contrast is [mean Live minus named method, wins, ties, losses] over eight groups. The reader uses the same rational head and score calculation for both sides to avoid rounding discrepancies on identical programs. Law-level commitments cover all group qualities and all ordered contrasts, including both 32 choices and the five original methods. The simultaneous 95% radius across 34,960 contrasts is 1.88088. Every clipped interval is [−1,1]. These are development diagnostics.
