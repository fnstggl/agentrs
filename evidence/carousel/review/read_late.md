# Delayed observations

Internal check on the 40 registered installations at group plus 2,000.
The buyer probe and inference readers require the local factor helper
from [the motion readback](read.md). From the evidence root run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=$(mktemp -d)
export CAROUSEL_READ_FACTOR=$d/factor.so
c++ -O3 -std=c++17 -shared -fPIC carousel/review/read_factor.cpp -o "$CAROUSEL_READ_FACTOR"
python -B -m unittest carousel.review.test_read_late
python -B -m carousel.review.read_arrivals | cmp - carousel/review/read_arrivals.json
python -B -m carousel.review.read_late | cmp - carousel/review/read_late.json
```

The check regenerates every command, sensor, posterior histogram, seal
and reply on the paid histories. The 1,280 real orders cost 10,240 moves.
There are six inference histories per tape. Early sees 16 orders. Each
other condition is credited with 32 orders, including substitutions.
Empty uses order 1 in every slot after 16. Repeat uses orders 1–16 again.
Suppress retains orders 1–24 and fills the last eight slots with order 1.
True and audit see all actual observations. Calibration always uses the
specific branch, including the substituted readings. Frozen keeps the
original program, charging the early build and refitting its offset at
32 on the actual history. The 7,040 logged inference slots count repeated
consultation of paid data. Only the original tapes were physically bought.

For each changed branch, reconstruct compatible masses, all synthetic
medoid and projection rankings and paid filters. Check graph
bytes and charges, every learned path extension and its paid agreement,
the stop on the logged cumulative scores, and the deployment with the
actual goal lengths and offset. Verify the optimizer replay at the
delivered program level including the independent audit. The learned
within-step scores and weight files stay outside this reader. The audit
repeats true by construction. Each changed row is retained. All 840
program grades were eligible, with perfect controls. Recorded timing
and memory serve as inputs. Application chronology and isolation cannot
be proved by the commitments alone.

## First contradiction

Compare the frozen 16-order program using its **original** offset to
each real reply in order, including those already paid at 16. Any offset
matching the whole prefix must agree with the first opening. Using that
forced value instead gave identical first contradictions.

| Changed cases | First by 16 | First 17–24 | First 25–32 | No error |
|---|---:|---:|---:|---:|
| Learned | 8 | 16 | 0 | 0 |
| Medoid | 0 | 24 | 0 | 0 |
| Project | 22 | 2 | 0 | 0 |

The 16 control devices had no contradiction for any method. The
last-eight first-error rescue rate is undefined for every method.
Sensitivity to later replies remains measurable on the whole cohort.

## Decisions after exposure

Counts below pool 24 changed tapes with 256 words each. The eight groups
are repeated across three laws. True and audit predictions, offsets,
program identities and measured agreements matched throughout.

| Hits of 6,144 | Early | Frozen | Empty | Repeat | Suppress | True |
|---|---:|---:|---:|---:|---:|---:|
| Learned | 2,016 | 2,016 | 1,978 | 1,972 | 2,368 | 3,433 |
| Medoid | 2,000 | 2,000 | 1,971 | 1,971 | 2,361 | 4,546 |
| Project | 2,192 | 2,107 | 2,184 | 2,187 | 2,371 | 4,541 |

Relative to suppress, true changed each learned prediction vector with
the same offset. It won 23 times and lost once. The extra observations
also change the supply of compatible motion tables and the conventional
medoid. Thus the difference is a property of the complete rebuild.
Replacing observations changes their frequencies as well as the
information available. The three methods are paired on the same histories.
