# Internal regrade of the arm pilot

From `evidence/` with Python and NumPy, run the following.

```sh
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -o pipefail
python armature/review/grade_review.py | cmp - armature/review/grade_review.json
python armature/review/test_grade_review.py
```

The reader requires the eight committed pilot archives. Their
decompressed SHA-256 digests include historical telemetry. The reviewer
also wrote the evaluator host. This is a separate implementation check
of the pilot, with no imports from the host, compiler, VM, generator or
solver. It does not provide independent organizational review.

## Evidence and deployment

The reader reconstructs all 32 assigned cases, cameras and motion
streams from the specified draws. It verifies 96 acquisition histories,
3,072 paid motions, 21,504 recorded vectors and 4,096 held motions,
including shared positive twin prefixes and disjoint design and grading
sets. Measurements come from explicit integer rotation matrices.
For each joint the latest earlier nonzero driving index determines
whether a pulse takes up slack. Compose the matrices from the tip
toward the base, then add the world translation.

A separate assembler reconstructs the serialized D01 node order and
shared references. An array interpreter reads the recovered bytes,
using delayed stores and the appended final read. Across all cases it
agreed with matrix evaluation on 285 programs counted once per case,
36,480 goal tapes and 474,240 VM steps. The review checks calibration
from the reset displacement separately on every budget, including the
reference offset, and verifies the archived fit, program and step
counts. Each of the 1,824 score records matched in full, including
code hash, byte length, fitted head, little-endian 16-bit prediction
digest, exact nonreset positions, whole-trajectory success, exact and
usable terminal counts, and total terminal maximum-coordinate error.

The 16-motion lock covers all five selected programs. Their bytes
and results were preserved at 32. Of 480 corresponding rebuilds, 361
emitted identical bytes. Both algebraic selections were perfect on
every held trajectory at both budgets for all buyers. This finite
result gives no all-input guarantee. The JSON aggregates each named
score by buyer and case family, in the metric order given by
`columns`. Its byte total counts every scored deployment including
repeated frozen programs.

## Selection boundaries

The recorded prefix banks are recoverable after selection by applying
all 21 allowed play masks to the selected geometry for changed cases,
or keeping the old graph for controls. Their hashes and every
positive-prefix displacement matched. The reader filters these banks
sequentially. It verifies 19,807 forecasts over 8,704 offered motions,
all 768 question commitments and choices, and the final survivors.
Every 16- and 32-motion solve reported a singleton bank. The selected
program fit all paid displacements and the vote had no alternative.

The reader also reproduces 6,432 local candidate errors, checks the
legal extensions and residuals on 13,824 retained projection paths,
replays random ranks and independently reconstructs all 2,304 integer
finalists, their slate digests and minimum-loss choices. It checks
reported work arithmetic. It does not establish the original
algebraic traversal, bank completeness, discarded residual ranks,
historical call order, process isolation or timing. The post-selection
bank reconstruction requires the stored geometry and cannot serve as
an acquisition policy.

## Common-camera collision

In group zero on the lost-motion arm, fixed requests 9 and 12 use
`[0,6,1,7,2,8]` and `[3,9,4,10,5,11]`. Both finish with every signed
motor count zero. The old graph gives `[-7,2,-8]` for both before
calibration. The recipient endpoints are `[-3,-4,-5]` and
`[-3,-5,-14]`. A common translation cannot put that same prediction
within one unit of both endpoints. Seven of eight lost-motion groups
have such a separation exceeding two on a pair of equal-net-count
complete motions among their first 16 fixed purchases. The broader
`collisions` and `separated` counters in the JSON include arbitrary
prefixes, including rest, across all 32 paid tapes.
