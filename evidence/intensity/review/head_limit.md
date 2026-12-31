# What can two features and unrestricted recalibration rule out?

On these Design prefixes the bound is **too weak to exclude the observed
32-order rebuild score**. Each cell gives an upper bound on conditional
expected accuracy over unresolved integer assignments. Calibration may
know the entire assignment and choose different slopes and intercept
for each alternative. This grants substantially more than least squares
on 32 noisy orders.

| Law | Full cell ceiling | Plane example, lower bound | Selected triple ceiling |
|---|---:|---:|---:|
| Window | 99.99952% | 86.1180% | 99.96709% |
| Motion | 99.98971% | 99.1822% | 99.62665% |

Values are equally weighted means over eight *particular* conditional
cells per law, rounded outward. The last column additionally conditions
on membership in a different adverse three-assignment event per cell.
The Motion events have certified mass floors from .0600% to .7961%.
Those small events cannot stand in for the whole cell. No claim about
all prefixes, the measured accuracy of a specific graph, or performance
on other fresh input draws follows.

Run from the evidence root on one CPU thread.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest intensity.review.test_head_limit
python -B -m intensity.review.head_limit
```

## Conditioning

Use the declared independent physical draw and continuous Gaussian noise
model. The public keys locate evaluation points. They are not information
available to an inference rule. If the key itself were revealed as the
data-generating state there would be no such uncertainty. Treat one
device in isolation. Do not observe a twin's answers or condition on
shared noise across multiple experiments. The first 16 paid Design
orders and replies enter the likelihood. Their orders are causal functions
of earlier replies, so the policy adds no hidden-state likelihood factor
at a fixed transcript. The generator supplies only evaluator-side
conditioning values and the common 2,048 fresh input positions.
The earlier refined peak on that prefix is a deterministic statistic
of those paid inputs, accepted from its prior archive. No 32-order
labels or grades enter the calculation.

Reveal the class, ordered lags, sign and bias. Compute two reference
directions from the 16-order estimate by fitting scales and applying six
regularized joint steps. Quantize the directions to multiples of 1/65536.
This defines a partition, with no assumption that these estimates are
accurate. For each true direction, disclose the sign of its inner product
with the anchor, using positive on zero, and orient it accordingly.
For each aligned integer entry disclose which adjacent two-integer bin
contains it. The bin origins come from rounding down the locally
rescaled reference. Intersect the Cartesian choices with the physical
box and the disclosed sign.

For aligned vector w and anchor t define r(w) by rounding
`((w·t)/max(1,w·w))²` to a multiple of 2⁻²⁰. Reveal the continuous
residual gain minus r(w). Every alternative adds back its own r and
must meet the physical gain bounds. This translation has Jacobian one
at fixed transcript. With uniform coefficients and gains, feasible
alternatives have weights proportional to exp(−E), where E is half the
squared residual standardized by 160. This uses ordinary conditional
densities at the disclosed nuisance values. A solver need not receive
the disclosures for the necessary condition below to hold.

## Numerical enclosure

Normalize over every assignment in the cell, from 1,464,220 to
16,777,216 possibilities. Split the centered reading equally between
the branches and round both branch residuals to a grid of 1/64.
Each integer component is checked smaller than 2²² in magnitude.
The 128-position dot products and the expansion of each squared norm
are exact integer-valued binary64 operations below 2⁵³. Signal squares
are small integers. Given the tested input range, binary64 rounding
of the gain products and centering costs less than 10⁻⁸ per tick.
Thus rounding both parts changes each residual by less than .016,
and changes sqrt(E) by less than .0008.

Histogram the resulting energy in hundredths, capping the bin index
at 40,000. For bin j below the cap, true E lies between
`max(0,j−4)/100` and `(j+5)/100` by squaring the preceding error
interval. At the cap use the lower endpoint alone. Integer recurrence
with directed rounding bounds powers of exp(−.01) using the two adjacent
decimal limits in `cells.py`, obtained by the alternating series.
Normalize lower numerators by the upper denominator and conversely.
Report mass and expected miss counts in units of 10⁻¹². The summary
floats are presentation values. Only 768 leading assignments per cell
are used for geometric witnesses. Omitted mass is credited perfect
predictions for the upper bound and complete failure for the example.

## Why the geometric certificate is necessary

Take three alternatives. Every row of their simultaneous predictions
lies in a common affine plane in three-dimensional space, since only
two numbers per row leave the frozen graph. Take an L1-unit normal.
Where all three predictions hit, the target triple projected on this
normal differs from a common intercept by at most 160. Removing common
bias and sign preserves the test. Rounding the targets to integer
sixty-fourths increases the allowed radius to 10,241 integer units.

Up to overall sign there are four choices of component signs.
Parameterize the absolute components by s, (1−s)t, (1−s)(1−t).
Projection is bilinear on the unit square, so on every subrectangle
its extrema occur at corners. Each row admits an interval of possible
intercepts expanded from these extrema. If even after removing k−1
intervals the remaining intersection is empty, at least k rows must
carry a miss. The checker tests all splits of k−1 deletions between
the largest lower and smallest upper endpoints. Equivalently at each
split the two disjoint endpoint tails force at least k deletions.
Integer dyadic subdivision refines the intervals. Each internal bound
retains the stronger of its own result and the weaker child result.
Unexplored rectangles contribute zero. Work caps only weaken the test.

Multiply the forced count by the smallest lower probability in a
triple. Sum over disjoint triples, or retain a better single certificate.
The heuristic selects five disjoint triples among 42 leading alternatives
using pairwise separations and mass. A separate triple maximizes the
separation heuristic after renormalization within the triple. Its
conditional miss bound divides the joint lower bound by an upper bound
on event mass.

As a check on the relaxation, allow arbitrary functions of the goal
position, disclosed quantities and input panel. Use the weighted mean
trajectory and a leading residual component from power iteration as
features, with separate slopes for each alternative. Round proposed
features and slopes, then count definite hits by integer arithmetic.
This example need not fit D01 or a legal readout. It shows why shared
plane geometry alone has little leverage on some of these cells. The
analysis provides no independent sign-off on either earlier solver.
