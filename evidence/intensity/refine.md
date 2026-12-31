# Joint refitting after the Design shortfall

The earlier discrete competitor, its caps and its outcomes are retained.
This is a response to the observed Motion shortfall under the Design
buyer. Evidence from those investigations is exploratory. For each fit
the new solver sees only the prefix of ordinary frames and replies.
No forecast target, class tag or previous solution enters its decision.

## Reproduction

Build the earlier [rival](rival.md) from the evidence root first.
The extension includes that original C++ source. The default libraries
live outside the Python package. The environment variables
`INTENSITY_RIVAL_LIB` and `INTENSITY_REFINE_LIB` can select other builds.

```sh
c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared intensity/refine.cpp -o work/.cache/intensity/refine.so
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest intensity.test_refine
python -B -m intensity.refine_draws
```

`refine.solve_both(x,y)` returns two complete candidate programs under
`peak` and `distilled` plus a work dictionary. Each alternative pays
for the shared call. The short form `refine.solve` returns the latter.
The receipt's design comparison reads paid records, previous fitted
programs and training losses only. Four tests include a separate SVD
profile on synthetic data over all single replacements and simultaneous
two-entry unit steps. The independent desk calculations check arithmetic
within this implementation effort. External assessment of quality,
graph identity, timing and scope remains separate.

## Failure mechanism and correction

Each fixed integer assignment permits an exact least-squares profile
of two gains and an intercept over the original prior box. Throughout
this comparison loss means residual sum of squares divided by 51,200.
The annealer samples one coefficient at a time holding the current
calibration fixed and only profiles between sweeps. On concentrated
excitations a one-unit change can force a large response change even
when a compensating change would explain the trace much better.
For each old peak, the diagnostic considers every one-entry replacement
and every legal pair of ±1 moves with the head refitted every time.
These two searches start independently at the old peak.

After the existing annealing stage, protect its static-control stop.
Otherwise retain the old peak and neighbors, then use the following
additional search.

1. In every surviving family relax both direction vectors jointly.
   The two effective axes absorb the square roots of the gains. Use
   up to 18 damped Gauss-Newton iterations with a joint bias, analytic
   derivatives, bounded effective entries and a Cholesky solve. Start
   from four retained candidates for the first three families, two for
   the next four and one for each remaining family, where available.
2. For a fixed relaxed vector, independently vary its inverse gain
   square root over the feasible interval. An entry changes its nearest
   legal integer only at half-integer crossings. Enumerate the distinct
   rounded vectors seen at the endpoints and in each open interval.
   For top static fits add twelve angular orientations of the equivalent
   two-axis factorization. Cross both quantized axis lists and profile
   every pair over the original calibration box.
3. Keep at most 160 distinct loss values. Scan the neighborhoods of up to
   14 more previously unexpanded fits in order of current loss. Return
   the resulting minimum as the refined peak. This is a local minimum
   search with a finite budget. Exactness of the one-parameter rounding
   partition confers no global guarantee on the nonlinear search.

## Consensus

Approximate the integrated likelihood of retained candidates within
20 loss units of peak. For a full-rank design matrix X of two feature
columns and a constant, let M = X'X and b be the box fit. Draw 128
standard Gaussian triples and their negatives once. Transform each by
a triangular solve to produce a perturbation t with covariance
160² times the inverse of M. Retain draws inside the box. The normal
proposal cancels the likelihood's quadratic term. Up to shared factors,
the weight is the structural prior times

    exp(-loss(b) + t'X'(y-Xb)/160²) / sqrt(det M).

The linear term is nonpositive at the constrained solution. Clamp it
at zero against roundoff. Static, Window and Motion have relative
weights 12, 2 and 1 per arrangement. If all permitted overlaps are
absent, Window absorbs both dynamic families with relative weight 4,
then expands into Window and both Motion orientations in proportions
2 to 1 to 1. Exact-loss ties collapse to one representative. This and
the candidate cap mean these weights describe an approximation on a
selected bank. Singular fits are omitted from this integral.

Use 512 stratified draws and the earlier independent synthetic panel
to score single graphs with their actual unconstrained two-feature head.
Try every retained graph and up to three passes of local ±1 or ±2 edits
from the best six utilities. The output need not minimize prefix loss.
If integration or projection has no usable candidate, retain the refined
peak. No ensemble, calibration estimate or prediction table is deployed.

Counts distinguish annealing work, accepted joint steps, quantized
directions and cross products, valid single and joint neighbor trials,
gain-integral draws, targets and projected candidates including revisits.
The `effective` diagnostic is inverse concentration of normalized
integrated weights over retained candidates. It is not an estimate of
the number of plausible physical devices. Costs below exclude separate
release, head and grading work and include neither the engineering search
nor the earlier comparator reruns.

## Measurements

Every dynamic Design peak agreed with the earlier continuous comparator
on mode and both lags. Profile losses on paid replies fell even when
keeping that family fixed. Means below use eight installations per row.
The rounding stage includes the earlier neighborhoods and the original
candidate. It never discards a lower measured loss for a higher one.

| Law | Orders | Old peak | Single | Two entries | After rounding | New peak |
|---|---:|---:|---:|---:|---:|---:|
| Window | 16 | 62.95 | 61.07 | 59.26 | 56.11 | 55.85 |
| Window | 32 | 149.97 | 143.15 | 138.74 | 127.46 | 127.45 |
| Motion | 16 | 90.22 | 81.73 | 76.90 | 58.52 | 58.39 |
| Motion | 32 | 298.61 | 251.49 | 240.44 | 128.30 | 128.04 |

A one-entry change reduced all 32 old losses, including every Motion
plateau. The largest further reduction followed joint relaxation and
rounding. These diagnostic stages expose optimization failure. They do
not show how well the revised graphs predict future readings.

A separate synthetic dense comparison used seeds 923810–923815, the
same noise and independent fresh goals per matched fit, and recalibration
on each method's own measurements. Both versions receive identical
ordinary data. Entries are fractions of goals hit within tolerance.

| Law | Orders | Original peak | Original distilled | New peak | New distilled |
|---|---:|---:|---:|---:|---:|
| Window | 16 | .7891 | .8108 | .7975 | .8110 |
| Window | 32 | .9558 | .9587 | .9572 | .9513 |
| Motion | 16 | .8586 | .8734 | .8554 | .8626 |
| Motion | 32 | .9932 | .9953 | .9827 | .9827 |

The ordinary dense fixtures give no general superiority. In particular
both new outputs lost ground on Motion at 32. Preserve both earlier
outputs for comparison. Across 32 paid-prefix checks and 24 synthetic
fits the repair took 22.65 CPU seconds total, at most .890 per fit, with
an observed peak of 51,828 KiB. Time and memory are machine-dependent.
The two receipt digests cover individual fitted results and counters
without clocks. These calculations do not independently verify any
development goal score.
