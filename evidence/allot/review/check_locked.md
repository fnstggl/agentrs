# Locked program replay

From the evidence directory use one CPU thread.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m allot.review.check_locked
python -B -m unittest allot.review.test_check_orders allot.review.test_check_locked allot.review.test_check_policy
```

The default input set covers all seven ordinary models on blind, blocks and challenge evidence, plus paired on blocks and challenge on its own histories. The 17 tests include altered prices, observations, bills, prefix commitments, count traces, head predictions, frozen digests and candidate byte lengths. A full readback takes about 45 CPU seconds. Optional arguments after the input directory select particular solver-buyer pairs.

Every archive must contain all eight groups and five laws in order. For each fit the reader checks its exact purchased input digest, the projection prior, regenerated D01 size and hash, and the reported time and memory limits. It runs each distinct retained graph within its case using the earlier independent interpreter, with two additional direct integer evaluations described in [the calibration review](check_orders.md). The emitter is shared with production. All terms of the regression fit are recomputed from the corresponding observations with rational arithmetic. The freeze check requires the same bytes at both head fits. Counts and individual forecasts must match before accepting any totals. The checker relies on recorded resource measurements and aggregate inference records. It does not independently certify process timing or a global optimum.

All 2,760 deployments agreed over 353,280 goal predictions. No cap violations were recorded. Maximum absolute numerical discrepancy was below 8e-15. The nearest forecast to the tolerance threshold was more than 3e-5 away. Totals are ordered as 16, frozen 32 and cold 32, with separate first crossing at 104 and an average cost of 32 for censored cases. Absolute errors are sums. Exact count agreements are evaluator diagnostics using the generated latent totals.

Queue reaches 660, 267 and 948 of 1,024 on the active challenger. Flexible reaches 686, 170 and 947. [Replacement checks](check_hybrids.md) attribute the steep drop to incorrect counts during calibration on later probes. See [the structured checks](check_policy.md) for acquisition limitations and [the control search](check_profiles.md) for independently ranked alternatives.
