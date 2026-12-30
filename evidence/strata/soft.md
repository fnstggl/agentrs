# Conventional reconstruction of a soft response field

`soft.solve(rows)` receives normalized purchases. It returns one
integer field and work statistics. The caller handles polarity and
old-rule protection. The fitting procedure uses the public walk
distribution. It neither enumerates consistent complete programs nor
trains on other recipients.

## Count moments

Write M(s) for the indicator that site s misses. Set M(blank) = 1 and
treat the predecessor at reset as blank. A dose increment is 1 − M(s).
A recovery increment is M(previous) − M(previous) M(s). Adjacent repeats
therefore add zero in recovery. Each paid answer is a constant plus a
linear combination of single misses and joint misses at unordered
pairs of sites.

The first two moments of these terms require probabilities of missing
sets of at most four sites. For one walk, mask out all centers near the
specified sites and propagate the clipped transition matrix. Forward
and backward messages for each base term give its survival probability.
Propagate a second set of constraints between its leftmost and rightmost
columns within those messages. Square each survival probability for the
two independent walks. The resulting prior means and covariances are
exact up to floating-point arithmetic.

Compare dose and recovery by Gaussian marginal log scores, adding
0.10 to the diagonal of each count covariance. Reject recovery when a
response exceeds the sum of half-lengths rounded up within the segments
between blanks. With equal scores up to 10⁻¹¹ prefer recovery, which
typically has a narrower range. The Gaussian comparison is approximate.
It can choose the wrong mode.

## Reconstruction

Tilt the public prior by exp(h · M) with one real field coefficient
per site. Collapse the two centers at a column into one unordered pair,
giving 78 states. Preserve both possible orders when the next centers
differ. The clipped transition has a uniform stationary marginal. A
backward pass computes conditional transitions under the field. A
forward pass carries the current state distribution and its joint
probabilities with every earlier site miss. These give the exact mean
m and second moment J for this tilted law up to numerical limits.
The reported KL divergence is h · m minus the log normalizer relative
to the public prior. Site coefficients are clipped to ±22 and
conditional bridge masses floored at 10⁻²²⁰ for numerical stability.

Let C be the miss covariance. In dose, G is the signed single-miss
design. In recovery, additionally regress each pair product onto its
two centered factors using their current 2×2 covariance. The resulting
linear design approximates the count derivative by G C. This retains
pair dependence in the expected counts while using a local approximation
to their derivative. With count residual e, solve

    (G C Gᵀ + r I) u = e + s G C h

and update h along Gᵀu − s h. Limit the multiplier to 0.8 and the
largest single step to two for dose or 1.25 for recovery. Keep the
iterate minimizing half squared purchased-count error plus r s times
the KL divergence. Use (r, s) = (0.004, 0.50) in dose and (0.05, 0.70)
in recovery. Stop after 28 or 40 updates respectively, or on small
residual or step size. The fixed settings were developed on independent
synthetic examples, including comparisons with linear covariance
regression and Gaussian short-window estimation. This is an approximate
regularized fit. It gives no optimality or interpolation guarantee.

## Deployment and charges

The dose field stores 1 − m(s). The recovery field stores
m(previous) − J(previous, s), with 1 − m(s) in the initial or blank
predecessor row. Each entry is rounded to the nearest integer in
units of 1/240. The JSON specification encodes the resulting 193 or
193² unsigned bytes in base64. `soft.build(spec)` emits a D01 program.
One cell accumulates the sum. Recovery adds the preceding token and
three banks of 65 local rows, padding two unused rows. A final
one-dimensional rounding table converts the accumulated total to
an integer, half up. No table indexes a whole scan. Input length is
1–64. Output is available at every prefix. `soft.predict(spec, word)`
returns a Python int. `soft.batch(spec, words)` returns one integer
per word of an equal-length batch.

| Field | Maximum nodes | Cells | Maximum static charge |
|---|---:|---:|---:|
| Dose | 6 | 1 | 15,560 |
| Recovery | 19 | 2 | 53,401 |

Work fields report terms and joint entries, leading matrix-product
multiplicities for prior messages, covariance, spatial integration
and field updates, count evaluations, pair projections, number of
linear solves and quantized entries. These are operation counts
for the named loops. They exclude other elementwise arithmetic,
factorization work within a solve, lookup construction, serialization
and timing. Scores, KL, residuals and quantized errors are diagnostics.
Floating-point differences can change a quantized byte near a boundary.

## Checks

Tests enumerate all 11,664 pairs of three-column starts and innovations,
including clipping multiplicities. They check both count covariances,
tilted moments and KL, D01 prefix parity at the bank boundaries, blank
and repeated inputs, validation and terminal rounding. The separate
fixtures use four unrelated materials and 128 held words of each design
per material. Fields selected the correct mode and matched all paid
replies in those 16 fits. Uniform test hits out of 512 were 94 then 190
for dose and 165 then 187 for recovery at the two budgets. These fixtures
are implementation checks only.

From the evidence root with NumPy and the development Python version run

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest strata.test_soft
python -B -m strata.soft_fixtures | cmp - strata/soft_fixtures.json
```
