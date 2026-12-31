# Independent acquisition and deployment readback

Run from the evidence root with the project NumPy and one numerical thread.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest intensity.review.test_intensity_read
python -B -m intensity.review.intensity_buy_read
python -B -m intensity.review.intensity_grade_read
```

The grade reader defaults to both original fits, all four buyers. Use
`--stages learn scale --buyers uniform design` separately when checking
those releases. Both readers take `--root DIRECTORY` for another copy of
the same archives. All checks use standard Python and NumPy with no
producer imports. Matching floating-point kernels matter for the
byte-level checks.

## Coverage

All 160 paid tapes match. That includes 5,120 orders, 40,960 scalar
measurements with the specified shared noise, 92,160 moves and 491,520
settings. The reader checks membership and prices, order commitments,
reply bits and replay seals, and rebuilds all four schedules. For
Feedback and Design it repeats the prefix fits, menus and action
optimizations from the earlier orders. The 960 adaptive actions on
each schedule match. Floating-point design traces use relative tolerance
2e-9 and absolute tolerance 1e-8. The choices and displayed observations
must match exactly.

All 2,720 conventional releases and 4,160 grades match with no missed
cap. The verifier checks each ordered expression against a separate
canonical expansion, executes the integer nodes on each half-frame,
and compares with a direct dot product using the expanded cross term.
Fields are signed. Silence has zero amplitude. The partial-frame latch
is reset on the second token. A dot product has magnitude at most 96.
An increment or sum has magnitude at most 192 and square at most 36,864.
Packing two such values gives at most 1,474,596,864, within signed int32.
Delayed writes take effect only after the current token. Identical
programs in a case share the replay after byte verification.

The least-norm head is computed independently via singular vectors
and compared with the specified least-squares backend, which is used
to check exact float digests. Maximum absolute component disagreement
was below 2.73e-12 with zero hit differences. Each gate checks the
complete fit plus compilation and its own fresh head. The frozen grade
at 32 reuses the released 16-order graph. The fresh release at 32 has
its own fit. The reader checks acquisition and induction eligibility,
all masked hits, absolute errors, splits, horizons, feature and prediction
digests. In the receipt each outcomes array gives hits out of 16,384,
devices attaining .9, matching layout count and full assignment matches
up to exchanging axes and independently negating vectors. These last
two counts are descriptive. Further functional aliases may exist.

The reader checks the conventional finalist tables and selection
thresholds and independently profiles the rival's reported base,
peak and distilled choices on all faces of the prior box. It conditions
on the supplied optimizer proposals. It does not repeat the full native
search, validate every internal work counter or train a model. It checks
clock arithmetic and charges as recorded. It cannot verify historical
machine time or process isolation.

## How much can current input alone explain?

For each current frame collect all its goal targets. A common prediction
can hit exactly a subset contained in a real interval of length 320.
Sorting and maximizing the count in such an interval gives the exact
empirical ceiling for an arbitrary function of the current frame with
the labels available. Merge reversed frames for the stronger bound
applicable to squared memoryless projections, since negating all signs
preserves both squares. These are privileged bounds on this panel.

| Changed law | Current input only | Also invariant to reversal |
|---|---:|---:|
| Window | 87.23% | 81.91% |
| Motion | 79.33% | 71.92% |

Isolated pulses never overlap their own delayed values, so all cross
terms vanish. Window and Motion use the same assignments, calibration,
goals and noise within each group. Both orders and readings coincide
at both deadlines. Even a freely chosen common answer misses at least
one member of a pair when the two targets differ by more than 320.
There are 8,198 such positions across 16,384 pairs, bounding equal-weight
accuracy by 1 − 8,198/32,768, or 74.98%. Every ordinary release in both
stages has matching bytes and predictions on these twins. The reference
gets the true mechanism separately.

## Mechanism versus calibration

The table compares the 19-layout solver with its 32-order alternatives.
The no-memory column is the stronger mean of the two declared baselines
at 16, determined separately for each cell. The last column uses the
true structure with ordinary calibration at 16. It measures residual
calibration error. Favorable realization can allow another fit to score
better, so this column is a diagnostic benchmark.

| Buyer and law | No memory | 16 | Frozen at 32 | Fresh at 32 | True paths |
|---|---:|---:|---:|---:|---:|
| Uniform Window | 26.52 | 81.61 | 83.35 | 95.12 | 99.88 |
| Uniform Motion | 18.38 | 85.83 | 86.50 | 94.29 | 99.77 |
| Pulse Window | 17.66 | 15.66 | 18.54 | 33.39 | 93.38 |
| Pulse Motion | 25.73 | 18.73 | 21.56 | 30.49 | 91.46 |
| Feedback Window | 23.85 | 84.52 | 84.81 | 94.20 | 100.00 |
| Feedback Motion | 14.75 | 82.37 | 82.35 | 98.21 | 99.96 |
| Design Window | 24.90 | 90.58 | 90.97 | 98.62 | 100.00 |
| Design Motion | 13.68 | 92.84 | 92.98 | 98.03 | 100.00 |

On Uniform, Feedback and Design the family fit matches the dynamic
layouts of all 48 changed installations at 16. On Design only two
Motion and zero Window assignments at that endpoint match every
weight up to signs and permutation. Fresh reconstruction materially
improves on sign and gain refitting alone. The comparison is exploratory
and cannot isolate effects of training.
