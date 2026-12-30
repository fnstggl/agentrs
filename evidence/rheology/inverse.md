# Conventional integer inverse solver

This competitive solver uses the declared operator ranges, mixture order,
weight distribution, loading language and rounding convention. It sees
ordered paid rows only. There are no learned weights. A direct static fit
takes priority when every observed reading agrees after calibration.
Otherwise the solver attempts the more tightly constrained switch model
first. If that search rules it out, it attempts sliding displacement. A
capped switch search with no solution uses a switch regression fallback.
This heuristic mode choice can be wrong. Every case remains in the score.

For a normalized meter reply y and a possible full reading D, the admissible
numerators k obey `abs(2000*k − 2*D*y) <= D − (y mod 2)`. This includes ties
toward even values. All integer scales in 8–64 for switches and 112–1,472
for displacements receive this screen when their branch runs. Feasible
numerators alone never establish a physical fit.

Switch signatures are the binary predictions down the entire observed
column. A depth-first search assigns a total integer weight to each
occupied signature. It propagates row sums, complements, nesting, set
differences and occupancy bounds. Within a group of m identical columns
and total weight q, h occupied members contribute
`choose(m,h) [x^q](x+…+x^8)^h` assignments. Multiplying those polynomials
in h and retaining total degree eight gives the profile's multiplicity.
The search stops at a total of 9,000 visited nodes, with per-denominator
allocations and a maximum of 256 profiles per denominator. A cap makes
the returned mass a lower bound. Incomplete profiles may be order biased.
The solver chooses a surviving profile nearest the multiplicity-weighted
predictive mean, then a representative member of each occupied signature.
Grouping can merge physical members into one deployed term.

For displacements, a deterministic beam of width 24 adds legal atoms in
descending integral weight. Each partial total must admit a screened
normalization scale. The ranking uses whitened residuals and regularized
nonnegative regression. The remainder approximation can prune the true
model. Exact terminal hits, if found, are averaged over equivalent columns.
Otherwise the regression estimate supplies the target. A nonnegative
fit limited to sixteen terms compresses that target while emphasizing
the paid measurements. Compression need not preserve exact meter agreement.
The solver never certifies uniqueness across modes or exhaustion of the
sliding hypothesis space.

The quadrature consists of 192 deterministic, unlabeled words, half at
each test length. It approximates the public command distribution. Its
squared-loss proxy need not maximize the tolerance-band score. The cost
counter charges the dictionary on paid and quadrature rows, denominator
screening, partial search nodes, rejected beam extensions, predictor
comparisons and conservative bounds for the nonnegative solver. The two
fit bounds are 2,456,832 candidate words for 16 rows and 4,798,272 for 32.
Add acquisition and other work separately. The largest explicit numerical
buffer in the pessimistic grouped case is at most 9,000 × 468 doubles
(32.14 MiB), with profile comparisons in blocks of 64. The numerical
buffer limit differs from whole-process resident memory. Record actual
time and process peak when comparing implementations.

Run `python test_inverse.py` beside the solver or invoke the corresponding
module with unittest. The tests cover exact ties, multiplicity, exhaustive
and deliberately capped cases, calibration, pricing and deterministic
replay. They provide implementation checks only.
