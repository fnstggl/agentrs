# Internal replay of the thermal pilot

Run from `evidence/` using Python and NumPy.

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
set -o pipefail
python thermal/review/test_thermal_review.py
python thermal/review/thermal_review.py | cmp - thermal/review/thermal_review.json
```

The reader requires the eight pilot archives. The decompressed archive
digests cover historical telemetry. No campaign module, shared object
or target implementation is imported. The reviewer independently
reconstructed the reported outputs from the assigned graphs, public
protocol and selected programs.

## Receipts and deployment

* All 64 cases appear in their registered order. Regenerate weights,
  source pairs, delays, offsets, offers and held tapes. Derive each
  measurement error from four individual bits. Check all 6,144 paid
  resets and 55,296 readings, including the shared errors at matching
  positions and equal first responses of the paired plants.
* Simulate the recurrence with separate arrays for present and earlier
  temperatures. Compute simultaneous updates with a signed integer
  ties-to-even table covering every legal numerator. For the recorded
  programs independently reconstruct the serialized D01 instructions
  and replay delayed stores across 128 held tapes. All instruction
  outputs match the separate recurrence.
* All 3,360 deployment scores match in full, including byte hashes,
  lengths, cell and node counts, fitted rest offsets and little-endian
  prediction digests. Frozen bytes and scores persist at 32. Program
  sharing and frame counts match at both horizons, with 789 programs
  counted separately per case and cap and 1,615,872 evaluated frames.
  The JSON groups grades by instrument, family, buyer, budget and arm.

## Acquisition and choices

All 1,536 acquisition decisions matched. The reader recomputes the
opening descent and bank, paid likelihood or residual ranking, forecast
hashes, weights, variance, chosen commands and commitments. A second
variance calculation uses half the expected squared distance between
two independent predictions under the recorded weighting rule.
The stored scoring and selection can be reproduced from the paid
prefix. This does not establish historical call order or isolation.

Fresh local search at 16 and 32 matches every proposed single-edit
score digest and every joint choice across 172,032 pairs. At 16 the
reader recomputes all 448 joint gains and interactions per path on
the later 16 paid tapes. For a rescue, both edits together must improve
the incumbent while neither individual edit improves it. The first
criterion uses the recorded fit objective, including likelihood on
supported noisy responses. The later criterion uses mean squared
prediction error on additional measurements.

| Instrument | Paid rescues | Later rescues | Same pair on both | Chosen pairs helping later | Chosen pairs hurting later |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 123 | 287 | 3 | 17 | 11 |
| Noisy | 152 | 258 | 7 | 17 | 13 |

Each row covers 96 buyer paths and 43,008 pairs, including controls.
Counts of pairs are dependent within each path. The table does not
estimate an intervention effect on fresh recipients.

## Strong rivals and limits

Every selected tempered graph exactly matches the assigned topology
in all 384 fits. All 192 selected clean join graphs also match. All
their held trajectories are exact. The reader checks the delivered
graphs against individual paid residuals, support, selected likelihood
and aggregate accounting. It checks every reported singleton join
bank through its digest. The expensive join traversal and stochastic
optimization are not rerun.

The clean join used the original graph 96 times and reported complete
changed-graph search 95 times. Group 7, lag, fixed questions at 16
hit the refinement limit after retaining one exact program. The stop
field is a reason code. Its value four represents one stopped run.
Two tempered fits reported an archive cap and two a cycle cap.
Fifteen tempered fits retained multiple supported graphs. Agreement
with the assigned graph does not establish uniqueness, efficiency,
historical timing, search completeness or any gate status.
