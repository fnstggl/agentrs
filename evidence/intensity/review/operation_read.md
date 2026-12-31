# Does retained state pay for itself?

The operational claims concern these two measured workloads. Across 40
installations, retaining the pair took 7.366 CPU seconds on Uniform and
7.165 on Design for four requests. This saved 44.4% and 44.6% against
repeating the three-pass cold search. Erasing the retained pair and using
the same reduced pass schedule took 7.304 and 7.097 seconds. The one-pass
control took 6.839 and 5.892 seconds. These totals include setup. Acquisition
and judging have separate costs. The budget is per installation.

At the first deadline all 48 changed cases fell below .9. At the fourth
deadline mean accuracy fell behind Cold by 2.84 percentage points on
Uniform Window and 2.61 points on Design Motion. The simultaneous
paired radius is 1.905 on the unit scale before clipping at the endpoints.
Eight clusters per cell offer no certification of low harm. The evidence
does not establish the stipulated quality or savings across controls.

## Reconstruction

Run from the evidence directory with the recorded NumPy environment and
one thread. If the local 1,000-example practice snapshots are absent,
first regenerate them with the separate training command. The reader
checks their parameter signatures and does no training.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m intensity.train 0,1,2,3,4,5,6,7 1000
python -B -m unittest intensity.review.test_operation_read
python -B -m intensity.review.operation_read | cmp - intensity/review/operation_read.json
```

* The only local imports are the independent readers `intensity_math`
  and `training_read`. This check uses the supplied schedules as inputs.
  The reviewer helped construct Design and makes no independent assessment
  of that policy here. All 80 ordered tapes reproduce the recorded prefix
  seals, payments and noisy measurements.
* For 2,480 requests, reconstruct state, work, eligibility, graph bytes,
  execution, fresh least squares, goals, masks and scores. Equivalent calls
  reuse audit computations within a case, never across cases. There are
  1,864 learned path commitments, 136 cache hits, 400 incremental decisions
  and 80 final-only discrete decisions. All were available. The discrete
  arm checks identity and counts against the archived distilled choice
  `consensus-cold`. Its service label `refined` can cause confusion since
  only 56 of those 80 releases equal the earlier peak `refined-cold`.
  This check does not repeat native optimization.
* Independently form the 624 energy histories, accumulate suffix moments,
  compare with direct centering and rank each unordered pair by projecting
  onto one normalized column then its orthogonal residual. The cross-product
  discrepancy stayed below 7.2e−7 in absolute units. All distinct pairs
  had full rank. The smallest gap between the top two unordered projected
  energies exceeded 171. Each chosen pair also beat every singleton.
  Batch and incremental choices agree up to position exchange at 16 and
  32. Main batch ordering can reverse the mathematically tied orientations
  through floating-point evaluation. The released bytes differed on
  Uniform Rebind 611301 at 16 and Design Rebind 611301 at 32, with identical
  success masks. A further reversed proposal on Design Invert 611304 at
  32 reverted to the base program. No claim of universal bitwise parity.
* The reader reproduces all 20 service summary cells and 370 paired
  cost and quality comparisons. The compact receipt gives cumulative
  CPU and wall sums across 40 cases at each deadline, maximum recorded
  residency in KiB and retained payload in bytes, and per-deadline
  trial counts. Arrays follow the stated law order. Each law has eight
  pairs. Savings percentages use ratios of summed CPU within a law.
  Positive harm means the comparator scored better than Retain.
  The 20% paired count uses the observed costs at that deadline.
* The reader checks reported clocks and memory charges arithmetically.
  It cannot authenticate process isolation, runtime method order or
  historical measurements. Payload accounting covers serialized branch
  packets and numeric sufficient statistics, excluding general interpreter
  overhead. Exact trajectory commitments depend on floating-point layout
  and numerical libraries. Tests include altered reads, deadlines, budgets,
  prior failure, payload size, swapped masks preserving counts, changed
  heads, tolerance endpoints and a rank-deficient pair.
