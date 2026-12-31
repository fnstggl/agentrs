# Independent checks of paired purchase practice

Run from the evidence root using the exported numeric weights and earlier practice and path readers.

```
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest reserve.review.test_value_audit
python -B -m reserve.review.value_audit
```

The default export root is `work/.cache/reserve/frozen`. Pass `--frozen DIRECTORY` for an equivalent copy. The optional `--cache work/.cache/reserve/value` also checks the exact original per-experiment files, including historical telemetry. Regeneration has different timings. The audit does not require the original experiment cache to check the archives.

The reference reader reuses the independently reconstructed installation, schedule stream, charge formula and occupancy enumerator from the earlier practice audit. It uses the path reader to verify the numeric exports. No acquisition, policy or deployment code is imported. It reconstructs the 14-role counts from each prefix and its displayed admissions. The 132 candidate orders per prefix come from the four public shapes repeated 33 times, with a common stream at each length. The first quartet is fixed. For each shape the next 32 proposals compete by early exposure, rarity and uncertainty. Rarity uses co-occurrence within orders. In a candidate, repeated positions weight pairs by multiplicity and same-role pairs do not contribute. The 198 design entries are the 18 alternative descriptors times 11 prefix summaries.

The menu is committed with the prefix and fixed follow-up before any branch response enters this calculation. Every selected order uses a separate reset. The common follow-up is the original mixed order at zero-based index min(n+1,15). Even when a follow-up is repeated, each branch pays for it. Reset also permits sharing the 16 terminal Fill probes. A prefix of length n costs n+32 orders with sharing, counting eight candidate and eight follow-up orders. Without sharing it costs 9n+160 for one stop and eight two-step branches, with the one-step utility read midway on each branch.

The reader sums sufficient counters before the log transformation for each branch, batches the 16 counterfactual predictions and reconstructs both changes in mean squared error against stopping. Every target comes from the fourth display after orientation correction. The fixed numeric forecasts use the same float32 NumPy primitives in separate code. Each policy fit uses the first 500 cases of its own history. A least-squares solve with an additional ten times the identity as rows implements penalty 100 on standardized coefficients. The reader independently checks the per-prefix reward permutation, blind means on opposite sides of n=10, all policy scores, first-maximal choices and earned utilities for indices 500 through 563.

All 4,512 installations matched their commitments and the original local checkpoints. All 72,192 terminal forecasts gave the recorded utilities exactly. Shared purchases totaled 185,300 orders and 2,964,800 primitive actions. The fully separate counterfactual price would be 1,090,164 orders and 17,442,624 actions. The largest absolute differences for the independently solved coefficients and validation scores were below 8e-14 and 3e-16 respectively. All 2,048 validation selections matched.

| Predictor | Mean gain after one | Mean gain after two |
|---|---:|---:|
| Two | 0.006110 | 0.009279 |
| One | 0.006153 | 0.009524 |
| Blind | 0.004639 | 0.008080 |
| Shuffle | 0.003921 | 0.007367 |
| Uniform across all eight actions | 0.003191 | 0.006543 |
| Best paid action in hindsight for that horizon | 0.024205 | 0.027010 |

The validation stop loss averaged 0.214563. On 30 of 512 snapshots even the best measured two-step reduction was nonpositive. One had a slightly higher observed mean than Two at both horizons. The intervention compares responses on the same 16 later words and the paired outcomes share a device. The envelope uses labels and is only a diagnostic. These losses do not measure assignment quality.

The same history, prefix length and action slot already contained the identical word somewhere in training for all 2,048 fixed validation options and 1,707 of 2,048 feedback-selected options. Distinct devices therefore share much of the action vocabulary. The 365 prefixes of length 15 exercise the follow-up cap. The audit checks historical record consistency and dataflow in the supplied code. It cannot establish independent isolation or the accuracy of reported CPU and memory observations.
