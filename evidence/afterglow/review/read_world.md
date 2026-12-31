# Independent Afterglow readback

Start at the evidence root. The scripts use Python and NumPy. All entries
concern the paired development groups only.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest afterglow.review.test_read
python -B -m afterglow.review.read_witness | cmp - afterglow/review/read_witness.json
python -B -m afterglow.review.read_tape | cmp - afterglow/review/read_fixed.json
python -B -m afterglow.review.read_exposure | cmp - afterglow/review/read_exposure.json
```

## Reference computation

I used the plan, public fixed purchase protocol, five disjoint emitted graphs
and the common D01 language description. I wrote separate scalar and array
recurrences, a typed D01 parser, a vector interpreter, a canonical graph
builder based on the disjoint bytes, and separate calibration and loss
routines. No producer host, compiler, grader or VM is imported. In the
array recurrence, the new value is the history level plus the rounded
increment toward the requested level. The scalar recurrence computes a
weighted average and rounds up at half. The display state changes only at
drive tokens.

For each distinct graph the proof checks every drive on histories that
span levels 0 to 8. The drive program uses only current j and the designated
older source in computing next j. I check that dependency for each store,
including all older-board writes, propagating syntactic supports and
discarding a branch only for a state-independent condition that is constant
over the entire token phase. Thus testing shared current and older levels
in parallel covers every relevant pair, including all 20,736 drive-token
and local-history combinations for Trail. Drive output must be zero.

The meter must preserve every cell, read no older cell at the output, and
compute a separable sum. Nonlinear computations involving a current and
older site in unused drive branches are still checked on every such pair.
Each multi-site dependency in the meter calculation must be a sum or a
state-independent selection. Check all read masks using a zero board and
every single-site change. These span each additive response, giving an
exact test under the verified dependency restrictions. Compute node bounds
from the individual sites to catch overflow in other combinations. Check
gather indices, integer types, write uniqueness, node count, initial state,
canonical bytes and charges. Independent batch execution also compares
intermediate cells and outputs on the actual histories. This reasoning
applies to the submitted graph grammar.

## Distinguishing histories

No two-command order from reset can identify an older source. Both steps
see the original zero board as the older board. In clean measurements,
known routing and fixed preset, turn on only channel j and turn everything
off at step two. The step-two intensity at j is 2 for Fade and 1 for
Trail, at every speed. A clean test of whether the older source for j
is k uses one more step. Drive k and also j if its speed is 3. Follow
with two black drives. The third reading of j is positive exactly for
source k. When j is slow or intermediate its second level is zero and
any positive first level at k contributes enough. At speed 3 its second
level is one. The third-step history is then one for a dark older source
and at least two for a lit source. The fixture checks all nine speed
combinations. Fresh sensor noise and unknown assignment limit what can
be inferred from a single paid order.

A separate witness shows identical exposed readings and identical *current*
boards after two steps, with different older boards. A subsequent black
drive reads one or zero from the same site. These command prefixes extend
to legal six-command purchases by appending arbitrary commands.

## Exposure and calibration

The 120 fixed tapes match all 23,040 noisy readings and 3,840 fixed
pre-reply forecasts exactly. Each schedule consumed 17,920 moves. Each
opening pair was exactly shared between the paired dynamic cases.
The Route truth equals the identity in group 1088607. Only group 1088604
among the eight has negative gain on the three nonliteral cases.

For a diagnostic ceiling give a decoder the held distribution of target
brightness for each value of the emitted integer. The payoff for a fixed
value is a sum of clipped tents. At the outer knots a slope only increases.
An optimal constant can therefore be chosen at a peak, one of the target
values in that bin. The checker evaluates every integer level after scaling
by the true gain, with bias canceling in differences. This bounds all
affine heads from above on those same goals. The actual scorer uses only
paid OLS. The estimate is conditional on the specified graph and goals,
without constraining other programs.

All 88 exposure graph charges, digests and ceiling values reproduce. On
Trail the Fade graph with exactly the correct routing and speeds has
an unrestricted ceiling ranging from 0.834916 to 0.859994, averaging
0.847792. This excludes a 0.90 average for that particular simplification
on this panel. The two-sided Hoeffding radius for 50,000 paired comparisons
of range two over eight groups is 1.904512. The reported minimum group
counts reproduce. These counts do not treat readings as independent groups.
The exposure witness readings were recomputed. The field named sentinel
and original process timing, isolation and chronology were not independently
established by these checks.
