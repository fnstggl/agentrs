# Conditional proposal and deployment readback

This check uses all five original schedules, the earlier unconditional banks, the recorded local and control banks, and both sets of grades. No checkpoint, optimization state, simulator import or new purchase is needed.

* The 400 prefix decisions include 240 common-order shortcuts. For the remaining 160 prefixes, all five banks reuse the original unconditional first two updates, six replacement menus, quantile stream and tie forecast commitments. The checker subtracts the two explicit provisional rankings and regenerates the proposed 512-rank subsets. Among 20,480 anchor pairs, 81 have a negative residual somewhere, affecting 86 orders before clipping.
* For the damped and uniform controls it repeats conditional probability normalization, probability digests, intermediate forecasts and all 163,840 middle-seat decisions. Exact floating-point hashes use contiguous row-major arrays at the reduction. For Local and Full it checks the anchoring, common first forecast, sampling and proposal links, feasibility and final paid scores. Network calculations, unrecorded learned draws, replacement alternatives and forecast tie ranking within the paid maximum are outside this check.
* The 800 banks including the identity repeats contain 102,400 complete programs. The readback recalibrates every one at each applicable deadline, for a total of 153,600 heads, and checks selected outcomes against their program index. Fields in read_conditional.json count paid-exact coverage, perfect sampled coverage and aggregate votes. Best denotes a hindsight maximum available only to the examiner. Baseline denotes the original learned proposal with its forecast selector. These totals are descriptive across schedules using the same eight groups.
* At 16 the Local bank includes a paid-exact profile on 20 of 40 Static and 22 of 40 Sticky cases. At 32 that falls to one on each law. Measured Local forecast gains against the unconditional method are −197 and +447 votes at 16 on Static and Sticky respectively, then +31 and +351 at 32. Each denominator is 61,440 votes. The residual change does not consistently beat the full-count or damped controls.
* Separate D01 replay verifies all 3,600 releases and 5,400 scores. No frozen rotation changed. The cold sensitivity reader reconstructs the independent ranking table and compares its hashes with all eight saved cold starts, then adds their maximum observed CPU to every non-common grade and takes the larger peak memory record. All original proposal and conditional grades stay eligible under this sensitivity, with largest adjusted CPU below 1.528 seconds. Timings and actual isolated process behavior remain unverified.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
r=assortment/review
python -B -m unittest assortment.review.test_read_conditional
python -B -m assortment.review.read_conditional rival wide pairs plain breadth | cmp - "$r/read_conditional.json"
python -B -m assortment.review.read_grade condition-rival condition-wide condition-pairs | cmp - "$r/read_condition_grade.json"
python -B -m assortment.review.read_grade condition-plain condition-breadth | cmp - "$r/read_condition_remaining.json"
python -B -m assortment.review.read_cold proposal condition | cmp - "$r/read_cold.json"
```
