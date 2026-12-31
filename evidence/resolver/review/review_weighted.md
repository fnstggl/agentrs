# Weighted resolver deployment and accounting

Across seven schedules, all 560 locked fits and 7,280 program exports pass
the independent checks. This gives 1,397,760 scored predictions. No case
exceeded the recorded budget. The largest program used 24 cells, 199 nodes
and 4,237 bytes. The joined report has 238 methods and 706,265 comparisons.
The simultaneous radius exceeds the entire quality range.

## Executable checks

For each history the reader reconstructs the first-flag option, eligible
grammar clauses, width and warm-start restrictions, selected term-to-index
mapping, nonnegative integer masses summing to 120, and the selected best
stage. It checks the conventional prior commitment against the earlier
search receipt and matches the initializer to the original learned export
procedure. It builds the canonical weighted D01 byte string separately,
runs it with the prior independent interpreter and compares against
per-clause register simulation with exactly one integer rounding operation
after summation. It verifies each prefix hash, paid trace, head, prediction
and grade with both fresh and frozen programs.

The output in sixths rounds up at sums 10, 30, 50, 70, 90 and 110. Reversal
happens afterward. The tests exercise all 121 possible sums, zero weights,
invalid widths and a changed rounding table with a newly computed digest.
In each `quant_*.json` receipt, the sums section includes the actual held
squared loss before output rounding in units of 1/120 squared, its denominator,
deployed loss in units of 1/6 squared, and the tie count. In
`weighted_read.json`, each entry in `example_quality` contains the held Q
before and after rounding and the number of ties. These held quantities
are separate from the optimizer's distance to a predictive distribution.

On challenge purchases the primary Choose 16 score moves from 0.957420 to
0.955702 after rounding, with 62 ties in 1,024 cases. The conventional
three-item projection reaches 0.955919 after rounding. On Revise at 16
the corresponding primary score moves from 0.948954 to 0.946181, with 61
ties. This accounting does not select an estimator.

## Interventions and costs

The primary cuts and shams retain weights, node counts and cell counts.
Every restored graph matches its original bytes and every sham preserves
the complete output trace. The cut changes 11,127 of 14,336 changed-law
predictions at 16 and 11,267 at cold 32. The change entries in the receipts
give affected rounded and unrounded goal counts at each lock. Of 2,986
dynamic address-write slots tagged for intervention, 2,985 carry positive
weight. The exception is slot 6, indexed from zero, on the scrambled
history for group 593404 Solo at 16. Its code still occupies resources.
The number of slots does not measure the number of independent causal effects.

The aggregate check matches all 455 additional cells, crossing times, cluster
pairing, same-history differences, frozen versus cold contrasts and
diagnostics against the archived scores and first 147 methods. It includes
1,845,096 initializer evaluations in addition to 23,978,604 insertion offers,
4,634,655 weight-pair checks and 57,151,989 replacement evaluations. Records
supply timings, optimizer trajectories and relaxed objectives. Replaying
individual optimization steps or remeasuring the clock is outside this check.

## Reproduce

Use the same initial setup and full purchase tapes as in
[the acquisition check](review_acquisition.md). Each invocation prints a
`quant_<buyer>.json` receipt. The final reader uses the adjacent receipts
and prints `weighted_read.json`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for tag in passive coverage info challenge earned neutral scrambled
do
    python -B -m resolver.review.quantized_read "$tag"
done
python -B -m resolver.review.weighted_read
python -B -m unittest resolver.review.test_weighted_read
```
