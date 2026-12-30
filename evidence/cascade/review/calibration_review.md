# Internal replay of the sensor screen

Run from `evidence/` with Python, NumPy and the existing C++17 toolchain.

```sh
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -o pipefail
python cascade/review/test_calibration_review.py
python cascade/review/calibration_review.py | cmp - cascade/review/calibration_review.json
```

The reader uses the eight original archives and `cascade/complete.json`.
It calls the reviewed C++ inverse through the existing temporary loader.
The feature packing, candidate interpretation, checks and selections
are independent. The reader imports no host, forward search, buyer,
compiler, VM, judge or equivalence implementation. Archive digests
cover historical telemetry. Timing, peak resources, original process
isolation and independent completeness of the C++ traversal are
outside this check.

## Evidence and grades

The reader reproduces the assignments and inputs for all 32 cases.
It verifies 3,072 paid tapes and 21,504 readings including rest.
Ties-to-even rounding uses signed integer quotient and remainder.
The first tape agrees between changed twins in all eight groups.
Subsequent common tapes distinguish them in every group.

The check replays 768 purchases, including 18,504 predictions on
8,704 offers. For each prefix it reproduces the inverse bank, full
response disagreement, earliest maximizing choice and commitment
before admitting the next reply. All these banks contain between one
and 170 programs. No buyer fallback or subsampling branch occurs here.
The reader also reconstructs every library score, residual and random
beam, local neighbor comparison, survivor check, design vote and
selected program at both budgets. Of 192 solves, 60 have multiple
survivors and none reports a cap. The work counters in the summary
describe calls in the recorded design. The review can reuse results
for identical inverse requests.

An independent assembler recovers serialized D01 node order, lookup
contents and delayed state cells. Its array interpreter agrees with
the separate stage simulator on all held trajectories. The check
covers frozen program locks, rebuilt choices, 2,112 fits, 400 programs
counted separately per case and horizon, and 614,400 VM steps. Each
score record matches in full, including the rest offset, byte count,
node count, cell count, program and output hashes, exact terminal
readings, complete streams, correct frames and total absolute error.
All frozen results match after the second rest fit. Summary columns
give totals across the eight blocks for each buyer, family and arm.

## Exact terminal accuracy and equivalence

Both inverse choices attain every sampled terminal and complete stream
for passive and active buying at both budgets. Fixed buying in group 2
delay at 16 is the only sampled exception for either selector. Four
consistent candidates tie with 250 design votes each. Both choices
give 120 of 128 terminal readings and 70 of 128 complete streams.
Rebuilding on 32 resolves this error.

To check what the samples miss, enumerate all 15,625 six-value paths
of one auxiliary channel. There are 125 distinct terminal tuples of
current value, change, prior value and previous smoother. They include
every first-frame tuple and are closed under each possible next
sample. Thus they describe both the six-frame domain and all longer
histories, with shorter histories available by left padding with zeros.
Channels are independent. For each recorded bank project these tuples
onto the features used by any program in the bank. Cross the resulting
sets with the five current primary values, then partition candidates
by directly comparing their terminal arrays. Equal terminal functions
on this set give equal output on each successive prefix because the
only persistent state derives from inputs.

All 25 recorded bank partitions agree across 5,646,005 joint feature
points. Nine banks allow multiple behaviors. Each of the 21 recorded
negative witnesses separates the programs in the independent simulator
and the D01 interpreter. Both selectors recover the actual behavior on
185 of the 192 fits, including all 96 unchanged and recoded fits.
This count is conditional on the banks returned by the shared inverse.

In group 1 smooth, all three buyers miss the behavior at both budgets
even with perfect held samples. The following legal tape distinguishes
all six selections and both selectors.

```text
 0  0  0  0  0
 0  0  0  0  0
 0  2  0  0  0
 0  2  0  0  0
 0 -2  0  0  0
-2 -1  0  0 -2
```

The relevant current term is −2, its difference is 2 and the prior
smoother is zero. Starting at −12, subtracting the current term then
the difference yields −12. Reversing them clips the first result and
leaves −10. The last gain gives −9 or −8. With the common offset of
−5, the true terminal reading is −14 and the selected reading is −13.
The regression checks these outputs directly. This is a development
finding about observable behavior and gives no gate approval.
