# Independent calibration challenge

Run from the evidence directory with one BLAS thread.

```
python armature/review/arm_check.py | cmp - armature/review/arm_check.json
```

This internal reader uses the compressed pilot archives and no production
imports. The reviewer also authored the D01 emitter. The check below uses
a separate algebraic reconstruction and root-first matrix execution.

## Reconstruct the projected law

Write A and B for rotations of the earlier and later joints driven by
one motor, with signed unit axes a and b. U and V are their vectors
from joint to resting tip, with the axial component removed. For the
first three displacements d from positive solo pulses,

    d_k = A^k (U − V + B^k V) − U
    T = U − V = A² d₂ / 2
    (a+b) × U = A⁻¹ d₁ − T + b × T.

Cross the last equation on the left by a and divide by −(1+a·b) to
obtain U. Opposite axes leave only T. Test integrality, perpendicularity
and the predicted curve. For each combination of motor hypotheses,
enumerate perfect matchings of their twelve endpoints. Each joint pairs
two different motors with a common signed axis and moment. Require
connection, propagate the opposite-axis differences and test all
physically allowed orderings. A connected all-opposite ring would
require identical unsigned axes throughout, violating adjacency.

A forward dynamic program counts the feasible values of the missing
axial coordinates. Each transition must give a nonzero offset with all
components in −4 through 4. The root must permit the camera translation,
and the last tail must reach zero. Retain the lexicographically first
axial sequence to reconstruct the actual bank digests.

## Findings

The six solo probes leave 6, 2, 1, 4, 2, 1, 3 and 4 projected geometries
in group order. The two positive mixtures reduce every group to one.
There are still 21 possible play masks in every case. The feedback and
fixed buyers leave one survivor by purchase 10 and passive by 12.
All 16 changed cases reach the generating signed axes, drives, play
and perpendicular moments under each buyer at both budgets. The
direct-drive shortcut also fits all controls.

**The remaining physical ambiguity is large.** For each selected law,
the number of legal offset and camera realizations in group order is
204,120, 98,784, 48,384, 43,218, 23,760, 148,176, 25,920 and 254,016.
None of the changed winners has the original link vectors. All these
realizations give identical behavior for every command string after
rest alignment. Each joint's displacement contribution is its preceding
frame applied to (R−I) times its resting tail. The latter operator
annihilates the unknown axial component. The pulse history determines
the same rotations in every realization.

**Post hoc challenge.** The two fixed tapes [0,6,1,7,2,8] and
[3,9,4,10,5,11] separate all 21 masks in each group. Searching the 120
ordered triples of motor/reverse pairs on the predicted bank also
finds a single separating six-pulse tape for every group. The JSON
records the first such tape. These checks use exposed development
banks and do not certify new draws.

The reader reproduced all 768 query commitments, 288 solver receipts,
and 1,824 grades. It reconstructed the library, checked compatibility,
forecast arrays, cumulative search arithmetic and the chosen beam
paths' residuals. At both budgets the residual beam dropped the
generating discrete path at depth one on 22 of 48 changed-case paths.
Of its 96 selections, six contain a zero link and six need a camera
outside the generating range. The random beam produced 33 zero-link
selections. These approximations remain executable and scored.

Checks of serialized hashes and sizes are limited to consistency across
repeated instances. This reader does not independently emit VM bytes,
reconstruct the full projection beam, verify the actual time of
commitments, meter every search operation or establish gate approval.
