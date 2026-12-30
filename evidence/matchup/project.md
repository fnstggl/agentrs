# Projecting winner uncertainty into one D01 program

Run `python -m unittest matchup.test_project` from the evidence directory
with a single BLAS thread. The compiled program accepts the existing
`matchup.compile.encode` stream. Use only its terminal bit. Fit output
polarity outside the program.

```python
from matchup import project
spec, stats = project.solve(rows)
vm = project.build(spec)
```

A spec has integer `base`, 84 integer `edges` in
`matchup.features.LINKS` order, and nonnegative integer `bias`.
Let m be the difference in total attendance and x the differences
in interaction counts. The raw bit is one when

    base * m + dot(edges, x) + bias >= 0.

`project.quantize(values, bias=0.5, scale=16384)` converts 84 real
coefficients at unit nominal weight to that format. The half unit
rounds the estimated original margin to the nearest integer for the
win decision, with −0.5 rounding to zero. Set bias to zero to compare
the unrounded margins. Equal schedules always win. The scale is reduced
when needed to meet the sufficient bound

    80 * abs(base) + 10 * sum(abs(edges)) + bias <= 8191 * 512.

The emitter compiles each shift's same-time terms into one local table
and its delayed terms into at most eight more, gated by the previous
activity bits. A delimiter clears the delayed contribution. These
tables represent local contributions only. The accumulated signed
integer has a high digit and a nonnegative remainder modulo 512.
After adding contributions, the carry is folded into the high digit,
whose sign determines the decision. Thus dense weights fit in one D01
program with at most three cells and 82 nodes.

## Decision procedure

Use 4,096 conditional posterior draws by default. The existing solver
handles the optional shortcut to a compatible original score. Unanimous
draws use the observed common graph directly. Otherwise generate
16,384 fitting, 8,192 selection and 4,096 diagnostic comparisons of
independent uniform ten-shift plans. Each draw votes using the exact
integer rule. Duplicate models share evaluation and retain multiplicity.

Consider the nominal score, posterior mean with and without half-unit
correction, and a conditional average. Removing a uniformly chosen
edge leaves five that determine the missing delay flag. All admissible
signed replacements consistent with the paid evidence are equiprobable.
Sum their mean vectors over all six deletions. Under uniform posterior
sampling within each family this is an unbiased estimator of mean
coefficients. Also consider the midpoint of the two mean estimates.
No variance reduction is presumed.

Additional candidates fit regularized logistic regression to soft
winner probabilities, with six damped Newton steps and two four-step
refits emphasizing margins within 1 and 0.35 units of a tie. Compare
fitted and half-unit intercepts. Quantize every candidate before
selection. Choose the first maximizing expected hard accuracy on the
selection comparisons. The diagnostic winner votes share the posterior
sample. Their per-query majority is an empirical reference only.

Stats include posterior search costs, draw counts, replacement checks,
public comparisons, teacher predictions and nominal matrix product
counts. Each Newton update also solves one dense 86 by 86 system.
Candidate selection and diagnostic hits count agreements with draws.
Divide by the respective query count times sample count. Counters omit
some preprocessing, allocation, activation, sorting and startup.
The estimator is approximate. A gain would show the value of a
conventional projection under the supplied model family.
