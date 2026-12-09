# Round 6 confirmation report (R6-CONFIRM) — generated from raw files

Generated 2026-12-09 07:32 UTC by `PYTHONPATH=src python reviews/R6/make_report6.py` from `results/R6-CONF-*/` (**840 / 840 sealed cells done**; cells without DONE.json are never used). Design, verdict rule and deviations: `reviews/R6/PLAN.md`; frozen predictions `reviews/R6/PREDICTIONS.json` (sha256 `95aff634b8ac13790f82c85367a693d6e7f81b23aea4a0f925a473f2ee324563`). All numbers are [EMP-ours] on 10 NEW sealed seeds per family (namespace `R6-CONFIRM-<FAM>`, paired across every arm and budget of the family; seeds appear only as commitments), produced by the process-separated evaluator `clr.evalx` v1.4 (uid isolation) driven by `experiments/R6-PLAN/drive6.py`; mean [95% t-interval] over seeds. Scores: R² clipped at -1 on the sealed split (E-B6: current-regime final). Bytes = evaluator-measured serialised state, max over rows and restart points. Hyper-parameters: R5 selections (dev seed 1000); the new schema-matched baselines: 8 configurations on dev seed 1000 (D-R6-DEV-1). `<budget>-<arm>` = sized baseline at that budget; `cand-<name>` = candidate (R5 cell copied verbatim; unsized candidates run once).

## 1. Verdicts (registered rule, PLAN.md §5)

Paired difference candidate − comparator over the sealed seeds, mean [95% t-interval]; **advantage** lo > 0, **reversed** hi < 0, **tie-equivalent** inside ±0.02, else **tie-inconclusive**. Primary comparator = R5's best baseline at 1 MiB, sized at the stated budget; 'best sized' = max-mean sized baseline at the matched budget (chosen on these sealed results: conservative for the candidate). 'within' = seeds whose measured max bytes are ≤ the budget.

| family | candidate | n | matched budget | within matched / within 1 MiB | vs primary @1M | vs primary @matched | vs best sized @matched (which) | **verdict** |
|---|---|---|---|---|---|---|---|---|
| EB4 | mech-layout | 10 | 2M | 10/10 / 0/10 | +0.202 [+0.172, +0.232] **advantage** (replay) | +0.202 [+0.172, +0.232] **advantage** | +0.202 [+0.172, +0.232] **advantage** (2M-replay) | **advantage confirmed at matched bytes** |
| EB3 | crisp-design-schema | 10 | 4M | 10/10 / 0/10 | +0.067 [+0.048, +0.086] **advantage** (ridge) | +0.001 [-0.019, +0.022] **tie-inconclusive** | +0.001 [-0.019, +0.022] **tie-inconclusive** (4M-ridge) | **advantage only at unmatched bytes** |
| EB3 | crisp-posthoc100-schema | 10 | 4M | 10/10 / 0/10 | +0.087 [+0.078, +0.095] **advantage** (ridge) | +0.021 [+0.016, +0.026] **advantage** | +0.021 [+0.016, +0.026] **advantage** (4M-ridge) | **advantage confirmed at matched bytes** |
| EB3 | v0p_schema | 10 | 8M | 10/10 / 0/10 | +0.063 [+0.054, +0.073] **advantage** (ridge) | -0.022 [-0.028, -0.017] **reversed** | -0.022 [-0.028, -0.017] **reversed** (8M-ridge) | **reversed** |
| EB3 | v1 | 10 | 16M | 10/10 / 0/10 | +0.051 [+0.041, +0.061] **advantage** (ridge) | -0.049 [-0.057, -0.042] **reversed** | -0.049 [-0.057, -0.042] **reversed** (16M-ridge) | **reversed** |
| EB7 | certgate | 10 | 128K | 10/10 / 10/10 | -0.001 [-0.017, +0.014] **tie-equivalent** (knn) | -0.001 [-0.017, +0.014] **tie-equivalent** | -0.001 [-0.017, +0.014] **tie-equivalent** (128K-knn) | **tie (tie-equivalent)** |
| EB7 | crisp-posthoc100 | 10 | 512K | 5/10 / 9/10 | -0.137 [-0.192, -0.083] **reversed** (knn) | -0.137 [-0.192, -0.083] **reversed** | -0.137 [-0.192, -0.083] **reversed** (512K-knn) | **reversed** |
| EB6 | v1 | 10 | 4M | 8/10 / 0/10 | +0.007 [+0.002, +0.012] **advantage** (ridge_disc) | -0.000 [-0.004, +0.004] **tie-equivalent** | -0.000 [-0.004, +0.004] **tie-equivalent** (4M-ridge_disc) | **advantage only at unmatched bytes** |
| EB6 | rexc-1M | 10 | 1M | 10/10 / 10/10 | -0.000 [-0.005, +0.004] **tie-equivalent** (ridge_disc) | -0.000 [-0.005, +0.004] **tie-equivalent** | -0.000 [-0.005, +0.004] **tie-equivalent** (1M-ridge_disc) | **tie (tie-equivalent)** |
| EB6 | rexc-4M | 10 | 4M | 10/10 / 0/10 | +0.005 [-0.001, +0.010] **tie-equivalent** (ridge_disc) | -0.003 [-0.006, +0.001] **tie-equivalent** | -0.003 [-0.006, +0.001] **tie-equivalent** (4M-ridge_disc) | **tie (tie-equivalent)** |

**Schema-matched baselines** (given the same public `x_layout`; PLAN.md §2). E-B6 / E-B7: not applicable (no declared layout; their candidates are schema-free).

| family | candidate | vs primary schema-matched @matched | vs best schema-matched @matched (which) | **schema-matched verdict** |
|---|---|---|---|---|
| EB4 | mech-layout | +0.028 [+0.016, +0.040] **advantage** (2M-replayL) | +0.028 [+0.016, +0.040] **advantage** (2M-replayL) | **advantage over schema-matched baselines** |
| EB3 | crisp-design-schema | -0.023 [-0.040, -0.005] **reversed** (4M-ridgeL) | -0.023 [-0.040, -0.005] **reversed** (4M-ridgeL) | **reversed by the schema-matched baseline** |
| EB3 | crisp-posthoc100-schema | -0.003 [-0.008, +0.002] **tie-equivalent** (4M-ridgeL) | -0.003 [-0.008, +0.002] **tie-equivalent** (4M-ridgeL) | **tie with the schema-matched baseline (tie-equivalent)** |
| EB3 | v0p_schema | -0.040 [-0.046, -0.033] **reversed** (8M-ridgeL) | -0.040 [-0.046, -0.033] **reversed** (8M-ridgeL) | **reversed by the schema-matched baseline** |
| EB3 | v1 | -0.062 [-0.072, -0.053] **reversed** (16M-ridgeL) | -0.062 [-0.072, -0.053] **reversed** (16M-ridgeL) | **not applicable (schema-free candidate; shown for information)** |

## 2. Frozen predictions: held / refuted

Judged by the registered reading (PREDICTIONS.json `judging`): held iff the observed category equals the predicted one ('tie' matches either tie subtype). Holm = Holm-Bonferroni adjusted two-sided paired-t p over the primary predictions (multiplicity column only; categories use the per-comparison intervals).

| id | prediction | observed | n | held | Holm p |
|---|---|---|---|---|---|
| P-R6-EB4-1 | mech-layout - replay@1M: advantage (point forecast +0.150) | cand-mech-layout − 1M-replay: +0.202 [+0.172, +0.232] **advantage** | 10 | held | – |
| P-R6-EB4-2 (primary) | mech-layout - replay@2M: advantage (point forecast +0.150); replay's buffer already exceeds the 2,560-row stream at 1 MiB, so 2 MiB adds nothing it can use | cand-mech-layout − 2M-replay: +0.202 [+0.172, +0.232] **advantage** | 10 | held | 1.2e-06 |
| P-R6-EB4-3 | mech-layout - best_sized@2M: advantage (point forecast +0.150) | cand-mech-layout − 2M-replay: +0.202 [+0.172, +0.232] **advantage** | 10 | held | – |
| P-R6-EB4-4 | mech-layout max bytes <= 2 MiB in all 10 seeds | mech-layout: 10/10 seeds <= 2M (max 1725 KiB) | – | held | – |
| P-R6-EB4-5 (primary) | mech-layout - replayL@2M: tie (point forecast +0.010); F2: the schema-matched replay closes most of the gap (the gain is the declared layout, not the operator) | cand-mech-layout − 2M-replayL: +0.028 [+0.016, +0.040] **advantage** | 10 | REFUTED | 0.0034 |
| P-R6-EB4-6 | mech-layout - best_schema@2M: tie (point forecast -0.010) | cand-mech-layout − 2M-replayL: +0.028 [+0.016, +0.040] **advantage** | 10 | REFUTED | – |
| P-R6-EB4-7 | replayL - replay@1M: advantage (point forecast +0.120); the layout alone is worth >= 0.10 to the same replay learner | 1M-replayL − 1M-replay: +0.174 [+0.146, +0.203] **advantage** | 10 | held | – |
| P-R6-EB3-1 | crisp-design-schema - ridge@1M: advantage (point forecast +0.090) | cand-crisp-design-schema − 1M-ridge: +0.067 [+0.048, +0.086] **advantage** | 10 | held | – |
| P-R6-EB3-2 | crisp-posthoc100-schema - ridge@1M: advantage (point forecast +0.090) | cand-crisp-posthoc100-schema − 1M-ridge: +0.087 [+0.078, +0.095] **advantage** | 10 | held | – |
| P-R6-EB3-3 (primary) | crisp-design-schema - ridge@4M: advantage (point forecast +0.080) | cand-crisp-design-schema − 4M-ridge: +0.001 [-0.019, +0.022] **tie-inconclusive** | 10 | REFUTED | 1 |
| P-R6-EB3-4 (primary) | crisp-posthoc100-schema - ridge@4M: advantage (point forecast +0.080) | cand-crisp-posthoc100-schema − 4M-ridge: +0.021 [+0.016, +0.026] **advantage** | 10 | held | 4.5e-05 |
| P-R6-EB3-5 (primary) | crisp-design-schema - ridgeL@4M: tie (point forecast +0.020); ridgeL at 4 MiB (D ~ 102, F ~ 721) has about the function class of CRISP's global tensor block | cand-crisp-design-schema − 4M-ridgeL: -0.023 [-0.040, -0.005] **reversed** | 10 | REFUTED | 0.096 |
| P-R6-EB3-6 (primary) | crisp-posthoc100-schema - ridgeL@4M: tie (point forecast +0.020) | cand-crisp-posthoc100-schema − 4M-ridgeL: -0.003 [-0.008, +0.002] **tie-equivalent** | 10 | held | 1 |
| P-R6-EB3-7 (primary) | v0p_schema - ridge@8M: advantage (point forecast +0.050) | cand-v0p_schema − 8M-ridge: -0.022 [-0.028, -0.017] **reversed** | 10 | REFUTED | 7.1e-05 |
| P-R6-EB3-8 (primary) | v0p_schema - ridgeL@8M: tie (point forecast -0.010) | cand-v0p_schema − 8M-ridgeL: -0.040 [-0.046, -0.033] **reversed** | 10 | REFUTED | 1.7e-06 |
| P-R6-EB3-9 | v1 - ridge@1M: advantage (point forecast +0.050) | cand-v1 − 1M-ridge: +0.051 [+0.041, +0.061] **advantage** | 10 | held | – |
| P-R6-EB3-10 (primary) | v1 - ridge@16M: tie (point forecast +0.030) | cand-v1 − 16M-ridge: -0.049 [-0.057, -0.042] **reversed** | 10 | REFUTED | 1.6e-06 |
| P-R6-EB3-11 | ridgeL - ridge@1M: advantage (point forecast +0.050); the declared descriptor block is worth >= 0.04 to exact ridge | 1M-ridgeL − 1M-ridge: +0.031 [+0.023, +0.038] **advantage** | 10 | held | – |
| P-R6-EB3-12 | every E-B3 candidate stays within its matched budget (4 / 4 / 8 / 16 MiB) in all 10 seeds | crisp-design-schema: 10/10 seeds <= 4M (max 3345 KiB); crisp-posthoc100-schema: 10/10 seeds <= 4M (max 2500 KiB); v0p_schema: 10/10 seeds <= 8M (max 7919 KiB); v1: 10/10 seeds <= 16M (max 9336 KiB) | – | held | – |
| P-R6-EB7-1 | certgate - knn@1M: tie (point forecast -0.005) | cand-certgate − 1M-knn: -0.001 [-0.017, +0.014] **tie-equivalent** | 10 | held | – |
| P-R6-EB7-2 (primary) | certgate - knn@128K: tie (point forecast -0.005); kNN holds the whole 3,200-row stream at 128 KiB (capacity 6,460), so knn@128K = knn@1M | cand-certgate − 128K-knn: -0.001 [-0.017, +0.014] **tie-equivalent** | 10 | held | 1 |
| P-R6-EB7-3 (primary) | crisp-posthoc100 - knn@512K: reversed (point forecast -0.150) | cand-crisp-posthoc100 − 512K-knn: -0.137 [-0.192, -0.083] **reversed** | 10 | held | 0.0024 |
| P-R6-EB7-4 | crisp-posthoc100 passes the Level-3 mean-forgetting check (95% upper bound of mean F <= 0.005) | mean_F check: pass (mean F 0.001 [0.000, 0.001]) | – | held | – |
| P-R6-EB7-5 | certgate does not pass the Level-3 mean-forgetting check (R5: mean F 0.017) | mean_F check: ? (mean F 0.012 [0.001, 0.023]) | – | held | – |
| P-R6-EB6-1 | v1 - ridge_disc@1M: tie-equivalent (point forecast +0.002) | cand-v1 − 1M-ridge_disc: +0.007 [+0.002, +0.012] **advantage** | 10 | REFUTED | – |
| P-R6-EB6-2 (primary) | v1 - ridge_disc@4M: tie-equivalent (point forecast +0.000) | cand-v1 − 4M-ridge_disc: -0.000 [-0.004, +0.004] **tie-equivalent** | 10 | held | 1 |
| P-R6-EB6-3 (primary) | rexc-1M - ridge_disc@1M: tie-equivalent (point forecast -0.004) | cand-rexc-1M − 1M-ridge_disc: -0.000 [-0.005, +0.004] **tie-equivalent** | 10 | held | 1 |
| P-R6-EB6-4 | rexc-4M - ridge_disc@4M: tie-equivalent (point forecast -0.004) | cand-rexc-4M − 4M-ridge_disc: -0.003 [-0.006, +0.001] **tie-equivalent** | 10 | held | – |

Tally: 20 held, 8 refuted, 0 not yet judgeable.

## 3. Per family: every arm and budget

Columns: n seeds; primary score; F = mean forgetting, Fw = worst forgetting (§11 C); bytes = mean of the measured max state (KiB) and the max over seeds; ok = within the cell's budget in every seed (candidates: their matched budget); CPU = learner training CPU s (mean); bit = kill-and-restart outputs bitwise in every check (E-B11); Level-3 as registered (mean/worst F, acquired fraction, late acquisition vs fresh, no late decline) and the R5-DEC-8 post-hoc column (trend ≥ −0.005).

### E-B4 hidden recurring mechanisms (calib)

![EB4](figures/EB4.png)

| config | group | n | primary | F | Fw | bytes KiB (mean / max) | ok | CPU | bit | Level-3 | Level-3 post hoc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1M-derpp | baseline | 10 | 0.669 [0.627, 0.711] | 0.050 | 0.156 | 1022 / 1022 | yes | 1.5 | yes | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| 1M-knn | baseline | 10 | 0.549 [0.508, 0.590] | 0.038 | 0.175 | 1019 / 1019 | yes | 0.0 | yes | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| 1M-replay | baseline | 10 | 0.716 [0.680, 0.752] | 0.024 | 0.079 | 1022 / 1022 | yes | 1.2 | yes | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) |
| 1M-ridge | baseline | 10 | 0.551 [0.499, 0.604] | 0.087 | 0.351 | 1021 / 1021 | yes | 0.1 | yes | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| 1M-ridge_disc | baseline | 10 | 0.493 [0.433, 0.554] | 0.106 | 0.389 | 1021 / 1021 | yes | 0.1 | yes | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| 2M-derpp | baseline | 10 | 0.669 [0.627, 0.711] | 0.050 | 0.156 | 2043 / 2043 | yes | 1.5 | yes | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| 2M-knn | baseline | 10 | 0.549 [0.508, 0.590] | 0.038 | 0.175 | 2038 / 2038 | yes | 0.0 | yes | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| 2M-replay | baseline | 10 | 0.716 [0.680, 0.752] | 0.024 | 0.079 | 2044 / 2044 | yes | 1.1 | yes | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) |
| 2M-ridge | baseline | 10 | 0.584 [0.528, 0.640] | 0.075 | 0.310 | 2036 / 2036 | yes | 0.3 | yes | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| 2M-ridge_disc | baseline | 10 | 0.511 [0.449, 0.572] | 0.095 | 0.388 | 2036 / 2036 | yes | 0.2 | yes | fail: mean_F,worst_F,late_vs_fresh,no_late_decline (inconclusive: acquired_frac) | fail: mean_F,worst_F,late_vs_fresh,no_late_decline (inconclusive: acquired_frac) |
| 1M-knnL | schema-matched | 10 | 0.881 [0.845, 0.918] | 0.009 | 0.041 | 1018 / 1018 | yes | 0.0 | yes | not established (inconclusive: mean_F,worst_F) | not established (inconclusive: mean_F,worst_F) |
| 1M-replayL | schema-matched | 10 | 0.891 [0.864, 0.918] | 0.012 | 0.054 | 1022 / 1022 | yes | 1.6 | yes | fail: mean_F (inconclusive: worst_F) | fail: mean_F (inconclusive: worst_F) |
| 1M-ridgeL | schema-matched | 10 | 0.531 [0.415, 0.647] | 0.088 | 0.264 | 1016 / 1016 | yes | 0.2 | yes | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) |
| 2M-knnL | schema-matched | 10 | 0.881 [0.845, 0.918] | 0.009 | 0.041 | 2035 / 2035 | yes | 0.0 | yes | not established (inconclusive: mean_F,worst_F) | not established (inconclusive: mean_F,worst_F) |
| 2M-replayL | schema-matched | 10 | 0.891 [0.864, 0.918] | 0.012 | 0.054 | 2044 / 2044 | yes | 1.7 | yes | fail: mean_F (inconclusive: worst_F) | fail: mean_F (inconclusive: worst_F) |
| 2M-ridgeL | schema-matched | 10 | 0.529 [0.412, 0.647] | 0.088 | 0.274 | 2036 / 2036 | yes | 0.4 | yes | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) |
| cand-mech-layout | candidate | 10 | 0.919 [0.898, 0.939] | 0.041 | 0.136 | 1528 / 1725 | yes | 6.6 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |

Paired differences (candidate − arm), mean [95% CI] and category, at 1 MiB and at the candidate's matched budget:

| candidate | vs | @1M | @matched |
|---|---|---|---|
| cand-mech-layout | replay | +0.202 [+0.172, +0.232] **advantage** | +0.202 [+0.172, +0.232] **advantage** (2M) |
| cand-mech-layout | derpp | +0.249 [+0.217, +0.282] **advantage** | +0.249 [+0.217, +0.282] **advantage** (2M) |
| cand-mech-layout | ridge | +0.367 [+0.322, +0.412] **advantage** | +0.335 [+0.286, +0.383] **advantage** (2M) |
| cand-mech-layout | ridge_disc | +0.425 [+0.371, +0.479] **advantage** | +0.408 [+0.353, +0.463] **advantage** (2M) |
| cand-mech-layout | knn | +0.369 [+0.336, +0.402] **advantage** | +0.369 [+0.336, +0.402] **advantage** (2M) |
| cand-mech-layout | ridgeL | +0.388 [+0.288, +0.488] **advantage** | +0.389 [+0.288, +0.491] **advantage** (2M) |
| cand-mech-layout | replayL | +0.028 [+0.016, +0.040] **advantage** | +0.028 [+0.016, +0.040] **advantage** (2M) |
| cand-mech-layout | knnL | +0.037 [+0.020, +0.055] **advantage** | +0.037 [+0.020, +0.055] **advantage** (2M) |

Family metrics (sealed, mean [95% CI]):

| config | trained_final_mean | novel_comp_mean | novelslot_mean | bayes_trained_mean |
|---|---|---|---|---|
| 1M-derpp | 0.669 [0.627, 0.711] | 0.099 [-0.058, 0.257] | -0.155 [-0.414, 0.105] | 0.961 [0.939, 0.982] |
| 1M-knn | 0.549 [0.508, 0.590] | -0.087 [-0.239, 0.064] | -0.254 [-0.526, 0.018] | 0.961 [0.939, 0.982] |
| 1M-replay | 0.716 [0.680, 0.752] | 0.060 [-0.115, 0.235] | -0.188 [-0.454, 0.079] | 0.961 [0.939, 0.982] |
| 1M-ridge | 0.551 [0.499, 0.604] | 0.019 [-0.160, 0.197] | -0.292 [-0.568, -0.015] | 0.961 [0.939, 0.982] |
| 1M-ridge_disc | 0.493 [0.433, 0.554] | -0.070 [-0.240, 0.100] | -0.380 [-0.647, -0.113] | 0.961 [0.939, 0.982] |
| 2M-derpp | 0.669 [0.627, 0.711] | 0.099 [-0.058, 0.257] | -0.155 [-0.414, 0.105] | 0.961 [0.939, 0.982] |
| 2M-knn | 0.549 [0.508, 0.590] | -0.087 [-0.239, 0.064] | -0.254 [-0.526, 0.018] | 0.961 [0.939, 0.982] |
| 2M-replay | 0.716 [0.680, 0.752] | 0.060 [-0.115, 0.235] | -0.188 [-0.454, 0.079] | 0.961 [0.939, 0.982] |
| 2M-ridge | 0.584 [0.528, 0.640] | 0.017 [-0.179, 0.213] | -0.284 [-0.563, -0.005] | 0.961 [0.939, 0.982] |
| 2M-ridge_disc | 0.511 [0.449, 0.572] | -0.088 [-0.271, 0.094] | -0.396 [-0.656, -0.137] | 0.961 [0.939, 0.982] |
| 1M-knnL | 0.881 [0.845, 0.918] | 0.859 [0.800, 0.917] | 0.864 [0.807, 0.920] | 0.961 [0.939, 0.982] |
| 1M-replayL | 0.891 [0.864, 0.918] | 0.879 [0.847, 0.911] | 0.878 [0.841, 0.915] | 0.961 [0.939, 0.982] |
| 1M-ridgeL | 0.531 [0.415, 0.647] | 0.488 [0.340, 0.637] | 0.497 [0.349, 0.645] | 0.961 [0.939, 0.982] |
| 2M-knnL | 0.881 [0.845, 0.918] | 0.859 [0.800, 0.917] | 0.864 [0.807, 0.920] | 0.961 [0.939, 0.982] |
| 2M-replayL | 0.891 [0.864, 0.918] | 0.879 [0.847, 0.911] | 0.878 [0.841, 0.915] | 0.961 [0.939, 0.982] |
| 2M-ridgeL | 0.529 [0.412, 0.647] | 0.489 [0.339, 0.639] | 0.498 [0.342, 0.655] | 0.961 [0.939, 0.982] |
| cand-mech-layout | 0.919 [0.898, 0.939] | 0.897 [0.863, 0.930] | 0.892 [0.869, 0.915] | 0.961 [0.939, 0.982] |

### E-B3 generalisation under protected updates (calib)

![EB3](figures/EB3.png)

| config | group | n | primary | F | Fw | bytes KiB (mean / max) | ok | CPU | bit | Level-3 | Level-3 post hoc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1M-derpp | baseline | 10 | 0.446 [0.316, 0.577] | 0.218 | 1.062 | 1021 / 1021 | yes | 1.3 | yes | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| 1M-knn | baseline | 10 | 0.773 [0.764, 0.781] | 0.003 | 0.069 | 1021 / 1021 | yes | 0.0 | yes | not established (inconclusive: mean_F,worst_F,no_late_decline) | not established (inconclusive: mean_F,worst_F,no_late_decline) |
| 1M-replay | baseline | 10 | 0.731 [0.662, 0.801] | 0.094 | 0.486 | 1022 / 1022 | yes | 0.9 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 1M-ridge | baseline | 10 | 0.845 [0.830, 0.861] | 0.053 | 0.230 | 1018 / 1018 | yes | 0.1 | yes | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| 1M-ridge_disc | baseline | 10 | 0.837 [0.821, 0.852] | 0.082 | 0.371 | 1018 / 1018 | yes | 0.1 | yes | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| 4M-derpp | baseline | 10 | 0.446 [0.316, 0.577] | 0.218 | 1.062 | 4085 / 4085 | yes | 1.3 | yes | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| 4M-knn | baseline | 10 | 0.773 [0.764, 0.781] | 0.003 | 0.069 | 4085 / 4085 | yes | 0.0 | yes | not established (inconclusive: mean_F,worst_F,no_late_decline) | not established (inconclusive: mean_F,worst_F,no_late_decline) |
| 4M-replay | baseline | 10 | 0.731 [0.662, 0.801] | 0.094 | 0.486 | 4088 / 4088 | yes | 1.0 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 4M-ridge | baseline | 10 | 0.911 [0.902, 0.920] | 0.027 | 0.112 | 4084 / 4084 | yes | 0.5 | yes | fail: mean_F,worst_F,no_late_decline (inconclusive: late_vs_fresh) | fail: mean_F,worst_F,no_late_decline (inconclusive: late_vs_fresh) |
| 4M-ridge_disc | baseline | 10 | 0.906 [0.897, 0.915] | 0.042 | 0.196 | 4084 / 4084 | yes | 0.5 | yes | fail: mean_F,worst_F,no_late_decline (inconclusive: late_vs_fresh) | fail: mean_F,worst_F,no_late_decline (inconclusive: late_vs_fresh) |
| 8M-derpp | baseline | 10 | 0.446 [0.316, 0.577] | 0.218 | 1.062 | 8170 / 8170 | yes | 1.3 | yes | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| 8M-knn | baseline | 10 | 0.773 [0.764, 0.781] | 0.003 | 0.069 | 8170 / 8170 | yes | 0.0 | yes | not established (inconclusive: mean_F,worst_F,no_late_decline) | not established (inconclusive: mean_F,worst_F,no_late_decline) |
| 8M-replay | baseline | 10 | 0.731 [0.662, 0.801] | 0.094 | 0.486 | 8136 / 8136 | yes | 1.0 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 8M-ridge | baseline | 10 | 0.931 [0.923, 0.938] | 0.019 | 0.091 | 8160 / 8160 | yes | 1.1 | yes | fail: mean_F,worst_F,no_late_decline | fail: mean_F,worst_F,no_late_decline |
| 8M-ridge_disc | baseline | 10 | 0.929 [0.922, 0.935] | 0.028 | 0.133 | 8160 / 8160 | yes | 0.8 | yes | fail: mean_F,worst_F,no_late_decline | fail: mean_F,worst_F,no_late_decline |
| 16M-derpp | baseline | 10 | 0.446 [0.316, 0.577] | 0.218 | 1.062 | 16341 / 16341 | yes | 1.3 | yes | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| 16M-knn | baseline | 10 | 0.773 [0.764, 0.781] | 0.003 | 0.069 | 16340 / 16340 | yes | 0.0 | yes | not established (inconclusive: mean_F,worst_F,no_late_decline) | not established (inconclusive: mean_F,worst_F,no_late_decline) |
| 16M-replay | baseline | 10 | 0.731 [0.662, 0.801] | 0.094 | 0.486 | 16271 / 16271 | yes | 1.0 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 16M-ridge | baseline | 10 | 0.945 [0.940, 0.951] | 0.014 | 0.059 | 16335 / 16335 | yes | 2.3 | yes | fail: mean_F,worst_F,no_late_decline | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| 16M-ridge_disc | baseline | 10 | 0.943 [0.938, 0.949] | 0.020 | 0.084 | 16335 / 16335 | yes | 1.5 | yes | fail: mean_F,worst_F,no_late_decline | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| 1M-replayL | schema-matched | 10 | 0.738 [0.674, 0.802] | 0.095 | 0.609 | 1022 / 1022 | yes | 1.2 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 1M-ridgeL | schema-matched | 10 | 0.876 [0.863, 0.889] | 0.030 | 0.135 | 1002 / 1002 | yes | 0.1 | yes | fail: mean_F,worst_F,no_late_decline (inconclusive: late_vs_fresh) | fail: mean_F,worst_F,no_late_decline (inconclusive: late_vs_fresh) |
| 4M-replayL | schema-matched | 10 | 0.738 [0.674, 0.802] | 0.095 | 0.609 | 4088 / 4088 | yes | 1.1 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 4M-ridgeL | schema-matched | 10 | 0.935 [0.927, 0.943] | 0.012 | 0.053 | 4073 / 4073 | yes | 0.5 | yes | fail: mean_F,worst_F (inconclusive: no_late_decline) | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| 8M-replayL | schema-matched | 10 | 0.738 [0.674, 0.802] | 0.095 | 0.609 | 8176 / 8176 | yes | 1.2 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 8M-ridgeL | schema-matched | 10 | 0.948 [0.942, 0.955] | 0.008 | 0.044 | 8065 / 8065 | yes | 1.1 | yes | fail: mean_F,worst_F (inconclusive: no_late_decline) | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| 16M-replayL | schema-matched | 10 | 0.738 [0.674, 0.802] | 0.095 | 0.609 | 16351 / 16351 | yes | 1.3 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 16M-ridgeL | schema-matched | 10 | 0.959 [0.954, 0.963] | 0.005 | 0.032 | 16268 / 16268 | yes | 2.1 | yes | fail: worst_F (inconclusive: mean_F,no_late_decline) | fail: worst_F (inconclusive: mean_F,no_late_decline) |
| cand-crisp-design-schema | candidate | 10 | 0.912 [0.892, 0.932] | 0.021 | 0.101 | 2573 / 3345 | yes | 17.8 | yes | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| cand-crisp-posthoc100-schema | candidate | 10 | 0.932 [0.922, 0.942] | 0.013 | 0.071 | 2486 / 2500 | yes | 18.1 | yes | fail: mean_F,worst_F (inconclusive: no_late_decline) | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| cand-v0p_schema | candidate | 10 | 0.909 [0.900, 0.917] | 0.026 | 0.124 | 7919 / 7919 | yes | 20.6 | yes | fail: mean_F,worst_F,no_late_decline (inconclusive: late_vs_fresh) | fail: mean_F,worst_F,no_late_decline (inconclusive: late_vs_fresh) |
| cand-v1 | candidate | 10 | 0.896 [0.885, 0.908] | 0.030 | 0.260 | 7749 / 9336 | yes | 14.6 | yes | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |

Paired differences (candidate − arm), mean [95% CI] and category, at 1 MiB and at the candidate's matched budget:

| candidate | vs | @1M | @matched |
|---|---|---|---|
| cand-crisp-design-schema | replay | +0.181 [+0.113, +0.248] **advantage** | +0.181 [+0.113, +0.248] **advantage** (4M) |
| cand-crisp-design-schema | derpp | +0.466 [+0.342, +0.589] **advantage** | +0.466 [+0.342, +0.589] **advantage** (4M) |
| cand-crisp-design-schema | ridge | +0.067 [+0.048, +0.086] **advantage** | +0.001 [-0.019, +0.022] **tie-inconclusive** (4M) |
| cand-crisp-design-schema | ridge_disc | +0.075 [+0.054, +0.097] **advantage** | +0.006 [-0.016, +0.027] **tie-inconclusive** (4M) |
| cand-crisp-design-schema | knn | +0.140 [+0.121, +0.158] **advantage** | +0.140 [+0.121, +0.158] **advantage** (4M) |
| cand-crisp-design-schema | ridgeL | +0.036 [+0.019, +0.053] **advantage** | -0.023 [-0.040, -0.005] **reversed** (4M) |
| cand-crisp-design-schema | replayL | +0.174 [+0.111, +0.238] **advantage** | +0.174 [+0.111, +0.238] **advantage** (4M) |
| cand-crisp-posthoc100-schema | replay | +0.201 [+0.136, +0.266] **advantage** | +0.201 [+0.136, +0.266] **advantage** (4M) |
| cand-crisp-posthoc100-schema | derpp | +0.486 [+0.359, +0.612] **advantage** | +0.486 [+0.359, +0.612] **advantage** (4M) |
| cand-crisp-posthoc100-schema | ridge | +0.087 [+0.078, +0.095] **advantage** | +0.021 [+0.016, +0.026] **advantage** (4M) |
| cand-crisp-posthoc100-schema | ridge_disc | +0.095 [+0.085, +0.105] **advantage** | +0.026 [+0.019, +0.032] **advantage** (4M) |
| cand-crisp-posthoc100-schema | knn | +0.160 [+0.155, +0.164] **advantage** | +0.160 [+0.155, +0.164] **advantage** (4M) |
| cand-crisp-posthoc100-schema | ridgeL | +0.056 [+0.047, +0.065] **advantage** | -0.003 [-0.008, +0.002] **tie-equivalent** (4M) |
| cand-crisp-posthoc100-schema | replayL | +0.194 [+0.135, +0.254] **advantage** | +0.194 [+0.135, +0.254] **advantage** (4M) |
| cand-v0p_schema | replay | +0.177 [+0.112, +0.242] **advantage** | +0.177 [+0.112, +0.242] **advantage** (8M) |
| cand-v0p_schema | derpp | +0.462 [+0.336, +0.589] **advantage** | +0.462 [+0.336, +0.589] **advantage** (8M) |
| cand-v0p_schema | ridge | +0.063 [+0.054, +0.073] **advantage** | -0.022 [-0.028, -0.017] **reversed** (8M) |
| cand-v0p_schema | ridge_disc | +0.072 [+0.061, +0.083] **advantage** | -0.020 [-0.026, -0.014] **reversed** (8M) |
| cand-v0p_schema | knn | +0.136 [+0.130, +0.142] **advantage** | +0.136 [+0.130, +0.142] **advantage** (8M) |
| cand-v0p_schema | ridgeL | +0.033 [+0.025, +0.040] **advantage** | -0.040 [-0.046, -0.033] **reversed** (8M) |
| cand-v0p_schema | replayL | +0.171 [+0.112, +0.230] **advantage** | +0.171 [+0.112, +0.230] **advantage** (8M) |
| cand-v1 | replay | +0.165 [+0.098, +0.232] **advantage** | +0.165 [+0.098, +0.232] **advantage** (16M) |
| cand-v1 | derpp | +0.450 [+0.320, +0.580] **advantage** | +0.450 [+0.320, +0.580] **advantage** (16M) |
| cand-v1 | ridge | +0.051 [+0.041, +0.061] **advantage** | -0.049 [-0.057, -0.042] **reversed** (16M) |
| cand-v1 | ridge_disc | +0.059 [+0.050, +0.069] **advantage** | -0.047 [-0.055, -0.040] **reversed** (16M) |
| cand-v1 | knn | +0.124 [+0.116, +0.131] **advantage** | +0.124 [+0.116, +0.131] **advantage** (16M) |
| cand-v1 | ridgeL | +0.020 [+0.013, +0.027] **advantage** | -0.062 [-0.072, -0.053] **reversed** (16M) |
| cand-v1 | replayL | +0.158 [+0.097, +0.220] **advantage** | +0.158 [+0.097, +0.220] **advantage** (16M) |

Family metrics (sealed, mean [95% CI]):

| config | fresh_final_mean | boundary_final_mean | unseen_region_final_mean | novel_zero_shot | protected_minus_fresh_gap |
|---|---|---|---|---|---|
| 1M-derpp | 0.446 [0.316, 0.577] | 0.529 [0.469, 0.590] | 0.050 [-0.157, 0.257] | 0.368 [0.250, 0.486] | -0.001 [-0.025, 0.022] |
| 1M-knn | 0.773 [0.764, 0.781] | 0.579 [0.556, 0.602] | -0.260 [-0.399, -0.122] | -0.242 [-0.408, -0.076] | 0.115 [0.107, 0.123] |
| 1M-replay | 0.731 [0.662, 0.801] | 0.704 [0.665, 0.744] | 0.227 [0.027, 0.426] | 0.514 [0.407, 0.622] | 0.011 [-0.002, 0.023] |
| 1M-ridge | 0.845 [0.830, 0.861] | 0.739 [0.713, 0.764] | 0.254 [0.104, 0.404] | 0.558 [0.418, 0.699] | 0.042 [0.033, 0.051] |
| 1M-ridge_disc | 0.837 [0.821, 0.852] | 0.721 [0.693, 0.749] | 0.201 [0.036, 0.367] | 0.512 [0.372, 0.652] | 0.044 [0.032, 0.056] |
| 4M-derpp | 0.446 [0.316, 0.577] | 0.529 [0.469, 0.590] | 0.050 [-0.157, 0.257] | 0.368 [0.250, 0.486] | -0.001 [-0.025, 0.022] |
| 4M-knn | 0.773 [0.764, 0.781] | 0.579 [0.556, 0.602] | -0.260 [-0.399, -0.122] | -0.242 [-0.408, -0.076] | 0.115 [0.107, 0.123] |
| 4M-replay | 0.731 [0.662, 0.801] | 0.704 [0.665, 0.744] | 0.227 [0.027, 0.426] | 0.514 [0.407, 0.622] | 0.011 [-0.002, 0.023] |
| 4M-ridge | 0.911 [0.902, 0.920] | 0.813 [0.796, 0.829] | 0.295 [0.084, 0.507] | 0.607 [0.495, 0.718] | 0.046 [0.040, 0.052] |
| 4M-ridge_disc | 0.906 [0.897, 0.915] | 0.800 [0.781, 0.819] | 0.266 [0.062, 0.471] | 0.554 [0.422, 0.687] | 0.050 [0.044, 0.055] |
| 8M-derpp | 0.446 [0.316, 0.577] | 0.529 [0.469, 0.590] | 0.050 [-0.157, 0.257] | 0.368 [0.250, 0.486] | -0.001 [-0.025, 0.022] |
| 8M-knn | 0.773 [0.764, 0.781] | 0.579 [0.556, 0.602] | -0.260 [-0.399, -0.122] | -0.242 [-0.408, -0.076] | 0.115 [0.107, 0.123] |
| 8M-replay | 0.731 [0.662, 0.801] | 0.704 [0.665, 0.744] | 0.227 [0.027, 0.426] | 0.514 [0.407, 0.622] | 0.011 [-0.002, 0.023] |
| 8M-ridge | 0.931 [0.923, 0.938] | 0.841 [0.825, 0.857] | 0.416 [0.243, 0.589] | 0.658 [0.562, 0.755] | 0.043 [0.037, 0.048] |
| 8M-ridge_disc | 0.929 [0.922, 0.935] | 0.833 [0.817, 0.850] | 0.379 [0.197, 0.562] | 0.625 [0.516, 0.734] | 0.045 [0.040, 0.050] |
| 16M-derpp | 0.446 [0.316, 0.577] | 0.529 [0.469, 0.590] | 0.050 [-0.157, 0.257] | 0.368 [0.250, 0.486] | -0.001 [-0.025, 0.022] |
| 16M-knn | 0.773 [0.764, 0.781] | 0.579 [0.556, 0.602] | -0.260 [-0.399, -0.122] | -0.242 [-0.408, -0.076] | 0.115 [0.107, 0.123] |
| 16M-replay | 0.731 [0.662, 0.801] | 0.704 [0.665, 0.744] | 0.227 [0.027, 0.426] | 0.514 [0.407, 0.622] | 0.011 [-0.002, 0.023] |
| 16M-ridge | 0.945 [0.940, 0.951] | 0.864 [0.850, 0.878] | 0.431 [0.228, 0.633] | 0.724 [0.660, 0.787] | 0.040 [0.036, 0.043] |
| 16M-ridge_disc | 0.943 [0.938, 0.949] | 0.856 [0.842, 0.870] | 0.401 [0.183, 0.620] | 0.696 [0.620, 0.773] | 0.042 [0.038, 0.046] |
| 1M-replayL | 0.738 [0.674, 0.802] | 0.712 [0.677, 0.747] | 0.186 [-0.032, 0.405] | 0.513 [0.417, 0.608] | 0.019 [0.007, 0.030] |
| 1M-ridgeL | 0.876 [0.863, 0.889] | 0.774 [0.749, 0.799] | 0.230 [-0.027, 0.487] | 0.756 [0.673, 0.840] | 0.032 [0.025, 0.039] |
| 4M-replayL | 0.738 [0.674, 0.802] | 0.712 [0.677, 0.747] | 0.186 [-0.032, 0.405] | 0.513 [0.417, 0.608] | 0.019 [0.007, 0.030] |
| 4M-ridgeL | 0.935 [0.927, 0.943] | 0.849 [0.832, 0.867] | 0.296 [0.042, 0.549] | 0.765 [0.654, 0.876] | 0.030 [0.025, 0.034] |
| 8M-replayL | 0.738 [0.674, 0.802] | 0.712 [0.677, 0.747] | 0.186 [-0.032, 0.405] | 0.513 [0.417, 0.608] | 0.019 [0.007, 0.030] |
| 8M-ridgeL | 0.948 [0.942, 0.955] | 0.867 [0.854, 0.881] | 0.330 [0.115, 0.545] | 0.809 [0.730, 0.887] | 0.029 [0.025, 0.033] |
| 16M-replayL | 0.738 [0.674, 0.802] | 0.712 [0.677, 0.747] | 0.186 [-0.032, 0.405] | 0.513 [0.417, 0.608] | 0.019 [0.007, 0.030] |
| 16M-ridgeL | 0.959 [0.954, 0.963] | 0.886 [0.871, 0.901] | 0.401 [0.199, 0.603] | 0.803 [0.720, 0.887] | 0.028 [0.024, 0.032] |
| cand-crisp-design-schema | 0.912 [0.892, 0.932] | 0.812 [0.754, 0.869] | 0.305 [0.056, 0.554] | 0.761 [0.649, 0.873] | 0.032 [0.017, 0.047] |
| cand-crisp-posthoc100-schema | 0.932 [0.922, 0.942] | 0.849 [0.817, 0.880] | 0.326 [0.083, 0.570] | 0.836 [0.774, 0.898] | 0.030 [0.017, 0.043] |
| cand-v0p_schema | 0.909 [0.900, 0.917] | 0.779 [0.756, 0.802] | 0.055 [-0.219, 0.329] | 0.634 [0.498, 0.770] | 0.046 [0.039, 0.053] |
| cand-v1 | 0.896 [0.885, 0.908] | 0.730 [0.699, 0.762] | -0.104 [-0.280, 0.071] | -0.174 [-0.317, -0.031] | 0.047 [0.038, 0.056] |

### E-B7 feature expansion (zero)

![EB7](figures/EB7.png)

| config | group | n | primary | F | Fw | bytes KiB (mean / max) | ok | CPU | bit | Level-3 | Level-3 post hoc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128K-derpp | baseline | 10 | -0.209 [-0.245, -0.174] | 1.145 | 1.900 | 127 / 127 | yes | 2.1 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 128K-knn | baseline | 10 | 0.908 [0.890, 0.927] | 0.001 | 0.004 | 126 / 126 | yes | 0.0 | yes | not established (inconclusive: no_late_decline) | not established (inconclusive: no_late_decline) |
| 128K-replay | baseline | 10 | 0.028 [-0.163, 0.219] | 0.962 | 1.921 | 127 / 127 | yes | 1.4 | yes | fail: mean_F,worst_F (inconclusive: no_late_decline) | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| 128K-ridge | baseline | 10 | -0.051 [-0.180, 0.078] | 1.069 | 1.973 | 125 / 125 | yes | 0.0 | yes | fail: mean_F,worst_F,no_late_decline | fail: mean_F,worst_F,no_late_decline |
| 128K-ridge_disc | baseline | 10 | -0.169 [-0.219, -0.118] | 1.200 | 1.973 | 125 / 125 | yes | 0.0 | yes | fail: mean_F,worst_F,no_late_decline | fail: mean_F,worst_F,no_late_decline |
| 512K-derpp | baseline | 10 | -0.207 [-0.244, -0.171] | 1.190 | 1.936 | 510 / 510 | yes | 2.1 | yes | fail: mean_F,worst_F (inconclusive: no_late_decline) | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| 512K-knn | baseline | 10 | 0.908 [0.890, 0.927] | 0.001 | 0.004 | 509 / 509 | yes | 0.0 | yes | not established (inconclusive: no_late_decline) | not established (inconclusive: no_late_decline) |
| 512K-replay | baseline | 10 | 0.097 [-0.132, 0.325] | 0.893 | 1.841 | 511 / 511 | yes | 1.4 | yes | fail: mean_F,worst_F (inconclusive: no_late_decline) | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| 512K-ridge | baseline | 10 | 0.146 [-0.110, 0.401] | 0.858 | 1.781 | 510 / 510 | yes | 0.1 | yes | fail: mean_F,worst_F,no_late_decline | fail: mean_F,worst_F,no_late_decline |
| 512K-ridge_disc | baseline | 10 | -0.098 [-0.209, 0.013] | 1.128 | 1.974 | 510 / 510 | yes | 0.1 | yes | fail: mean_F,worst_F,no_late_decline | fail: mean_F,worst_F,no_late_decline |
| 1M-derpp | baseline | 10 | -0.208 [-0.243, -0.173] | 1.194 | 1.939 | 1021 / 1021 | yes | 2.3 | yes | fail: mean_F,worst_F (inconclusive: no_late_decline) | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| 1M-knn | baseline | 10 | 0.908 [0.890, 0.927] | 0.001 | 0.004 | 1017 / 1017 | yes | 0.0 | yes | not established (inconclusive: no_late_decline) | not established (inconclusive: no_late_decline) |
| 1M-replay | baseline | 10 | 0.124 [-0.084, 0.333] | 0.863 | 1.912 | 1018 / 1018 | yes | 1.7 | yes | fail: mean_F,worst_F (inconclusive: no_late_decline) | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| 1M-ridge | baseline | 10 | 0.265 [0.004, 0.526] | 0.730 | 1.646 | 1021 / 1021 | yes | 0.2 | yes | fail: mean_F,worst_F,no_late_decline | fail: mean_F,worst_F,no_late_decline |
| 1M-ridge_disc | baseline | 10 | -0.043 [-0.175, 0.089] | 1.069 | 1.974 | 1021 / 1021 | yes | 0.2 | yes | fail: mean_F,worst_F,no_late_decline | fail: mean_F,worst_F,no_late_decline |
| 2M-derpp | baseline | 10 | -0.208 [-0.243, -0.173] | 1.194 | 1.939 | 2042 / 2042 | yes | 2.3 | yes | fail: mean_F,worst_F (inconclusive: no_late_decline) | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| 2M-knn | baseline | 10 | 0.908 [0.890, 0.927] | 0.001 | 0.004 | 2035 / 2035 | yes | 0.0 | yes | not established (inconclusive: no_late_decline) | not established (inconclusive: no_late_decline) |
| 2M-replay | baseline | 10 | 0.124 [-0.084, 0.333] | 0.863 | 1.912 | 2044 / 2044 | yes | 1.7 | yes | fail: mean_F,worst_F (inconclusive: no_late_decline) | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| 2M-ridge | baseline | 10 | 0.286 [0.011, 0.561] | 0.711 | 1.592 | 2036 / 2036 | yes | 0.5 | yes | fail: mean_F,worst_F,no_late_decline | fail: mean_F,worst_F,no_late_decline |
| 2M-ridge_disc | baseline | 10 | 0.031 [-0.142, 0.204] | 0.992 | 1.973 | 2036 / 2036 | yes | 0.4 | yes | fail: mean_F,worst_F,no_late_decline | fail: mean_F,worst_F,no_late_decline |
| cand-certgate | candidate | 10 | 0.907 [0.876, 0.938] | 0.012 | 0.055 | 84 / 84 | yes | 0.6 | yes | fail: no_late_decline (inconclusive: mean_F,worst_F) | fail: no_late_decline (inconclusive: mean_F,worst_F) |
| cand-crisp-posthoc100 | candidate | 10 | 0.771 [0.719, 0.823] | 0.001 | 0.007 | 533 / 1190 | NO (5/10) | 6.2 | yes | fail: no_late_decline (inconclusive: late_vs_fresh) | fail: no_late_decline (inconclusive: late_vs_fresh) |

Paired differences (candidate − arm), mean [95% CI] and category, at 1 MiB and at the candidate's matched budget:

| candidate | vs | @1M | @matched |
|---|---|---|---|
| cand-certgate | replay | +0.783 [+0.599, +0.967] **advantage** | +0.879 [+0.715, +1.043] **advantage** (128K) |
| cand-certgate | derpp | +1.115 [+1.100, +1.131] **advantage** | +1.116 [+1.103, +1.130] **advantage** (128K) |
| cand-certgate | ridge | +0.642 [+0.405, +0.879] **advantage** | +0.958 [+0.855, +1.062] **advantage** (128K) |
| cand-certgate | ridge_disc | +0.950 [+0.845, +1.055] **advantage** | +1.076 [+1.047, +1.104] **advantage** (128K) |
| cand-certgate | knn | -0.001 [-0.017, +0.014] **tie-equivalent** | -0.001 [-0.017, +0.014] **tie-equivalent** (128K) |
| cand-crisp-posthoc100 | replay | +0.647 [+0.438, +0.856] **advantage** | +0.674 [+0.449, +0.900] **advantage** (512K) |
| cand-crisp-posthoc100 | derpp | +0.979 [+0.914, +1.044] **advantage** | +0.978 [+0.908, +1.049] **advantage** (512K) |
| cand-crisp-posthoc100 | ridge | +0.506 [+0.243, +0.769] **advantage** | +0.625 [+0.362, +0.889] **advantage** (512K) |
| cand-crisp-posthoc100 | ridge_disc | +0.814 [+0.672, +0.955] **advantage** | +0.869 [+0.736, +1.003] **advantage** (512K) |
| cand-crisp-posthoc100 | knn | -0.137 [-0.192, -0.083] **reversed** | -0.137 [-0.192, -0.083] **reversed** (512K) |

Family metrics (sealed, mean [95% CI]):

| config | phase1_final_mean | phase2_final_mean | phase1_forgetting_mean | shell_final |
|---|---|---|---|---|
| 128K-derpp | -0.987 [-1.012, -0.963] | 0.825 [0.766, 0.883] | 1.808 [1.722, 1.894] | 0.852 [0.797, 0.907] |
| 128K-knn | 0.911 [0.893, 0.928] | 0.903 [0.878, 0.929] | 0.001 [0.000, 0.001] | 0.916 [0.897, 0.936] |
| 128K-replay | -0.590 [-0.888, -0.291] | 0.849 [0.795, 0.903] | 1.521 [1.249, 1.794] | 0.871 [0.819, 0.922] |
| 128K-ridge | -0.729 [-0.922, -0.535] | 0.849 [0.796, 0.903] | 1.691 [1.511, 1.872] | 0.873 [0.825, 0.921] |
| 128K-ridge_disc | -0.936 [-0.992, -0.880] | 0.852 [0.799, 0.905] | 1.898 [1.852, 1.944] | 0.873 [0.825, 0.922] |
| 512K-derpp | -0.987 [-1.017, -0.956] | 0.829 [0.773, 0.885] | 1.877 [1.825, 1.929] | 0.855 [0.801, 0.908] |
| 512K-knn | 0.911 [0.893, 0.928] | 0.903 [0.878, 0.929] | 0.001 [0.000, 0.001] | 0.916 [0.897, 0.936] |
| 512K-replay | -0.473 [-0.842, -0.103] | 0.853 [0.801, 0.904] | 1.413 [1.062, 1.763] | 0.877 [0.833, 0.922] |
| 512K-ridge | -0.394 [-0.811, 0.023] | 0.863 [0.814, 0.912] | 1.358 [0.955, 1.761] | 0.885 [0.838, 0.932] |
| 512K-ridge_disc | -0.819 [-0.982, -0.656] | 0.860 [0.810, 0.910] | 1.783 [1.631, 1.935] | 0.882 [0.834, 0.929] |
| 1M-derpp | -0.982 [-1.004, -0.960] | 0.821 [0.761, 0.881] | 1.880 [1.837, 1.923] | 0.847 [0.789, 0.906] |
| 1M-knn | 0.911 [0.893, 0.928] | 0.903 [0.878, 0.929] | 0.001 [0.000, 0.001] | 0.916 [0.897, 0.936] |
| 1M-replay | -0.426 [-0.761, -0.092] | 0.856 [0.807, 0.905] | 1.365 [1.053, 1.677] | 0.876 [0.833, 0.919] |
| 1M-ridge | -0.191 [-0.618, 0.237] | 0.870 [0.819, 0.920] | 1.155 [0.743, 1.568] | 0.892 [0.849, 0.935] |
| 1M-ridge_disc | -0.726 [-0.923, -0.529] | 0.866 [0.815, 0.917] | 1.691 [1.507, 1.874] | 0.888 [0.843, 0.932] |
| 2M-derpp | -0.982 [-1.004, -0.960] | 0.821 [0.761, 0.881] | 1.880 [1.837, 1.923] | 0.847 [0.789, 0.906] |
| 2M-knn | 0.911 [0.893, 0.928] | 0.903 [0.878, 0.929] | 0.001 [0.000, 0.001] | 0.916 [0.897, 0.936] |
| 2M-replay | -0.426 [-0.761, -0.092] | 0.856 [0.807, 0.905] | 1.365 [1.053, 1.677] | 0.876 [0.833, 0.919] |
| 2M-ridge | -0.161 [-0.618, 0.296] | 0.879 [0.832, 0.927] | 1.125 [0.683, 1.568] | 0.900 [0.860, 0.940] |
| 2M-ridge_disc | -0.603 [-0.879, -0.326] | 0.874 [0.825, 0.923] | 1.568 [1.304, 1.831] | 0.895 [0.854, 0.937] |
| cand-certgate | 0.950 [0.930, 0.970] | 0.846 [0.793, 0.900] | 0.016 [0.000, 0.031] | 0.874 [0.828, 0.921] |
| cand-crisp-posthoc100 | 0.966 [0.951, 0.980] | 0.506 [0.382, 0.629] | 0.000 [0.000, 0.000] | 0.554 [0.456, 0.653] |

### E-B6 mechanism revision and recurrence (calib)

![EB6](figures/EB6.png)

| config | group | n | primary | F | Fw | bytes KiB (mean / max) | ok | CPU | bit | Level-3 | Level-3 post hoc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1M-derpp | baseline | 10 | 0.823 [0.793, 0.854] | – | – | 1021 / 1021 | yes | 3.0 | yes | fail: acquired_frac,late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) | fail: acquired_frac,late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) |
| 1M-knn | baseline | 10 | 0.327 [0.201, 0.453] | – | – | 1021 / 1021 | yes | 0.0 | yes | fail: late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) | fail: late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) |
| 1M-replay | baseline | 10 | 0.699 [0.649, 0.750] | – | – | 1022 / 1022 | yes | 0.7 | yes | fail: late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) | fail: late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) |
| 1M-ridge | baseline | 10 | 0.347 [0.233, 0.460] | – | – | 1018 / 1018 | yes | 0.3 | yes | fail: late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) | fail: late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) |
| 1M-ridge_disc | baseline | 10 | 0.974 [0.965, 0.984] | – | – | 1018 / 1018 | yes | 0.3 | yes | not established (inconclusive: mean_F,worst_F,no_late_decline) | not established (inconclusive: mean_F,worst_F,no_late_decline) |
| 4M-derpp | baseline | 10 | 0.823 [0.793, 0.854] | – | – | 4084 / 4084 | yes | 3.1 | yes | fail: acquired_frac,late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) | fail: acquired_frac,late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) |
| 4M-knn | baseline | 10 | 0.327 [0.201, 0.453] | – | – | 4082 / 4082 | yes | 0.1 | yes | fail: late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) | fail: late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) |
| 4M-replay | baseline | 10 | 0.699 [0.649, 0.750] | – | – | 4088 / 4088 | yes | 0.7 | yes | fail: late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) | fail: late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) |
| 4M-ridge | baseline | 10 | 0.346 [0.229, 0.464] | – | – | 4084 / 4084 | yes | 1.2 | yes | fail: late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) | fail: late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) |
| 4M-ridge_disc | baseline | 10 | 0.981 [0.976, 0.987] | – | – | 4084 / 4084 | yes | 0.9 | yes | not established (inconclusive: mean_F,worst_F,no_late_decline) | not established (inconclusive: mean_F,worst_F,no_late_decline) |
| cand-rexc-1M | candidate | 10 | 0.974 [0.966, 0.982] | – | – | 625 / 626 | yes | 3.7 | yes | not established (inconclusive: mean_F,worst_F,acquired_frac,no_late_decline) | not established (inconclusive: mean_F,worst_F,acquired_frac,no_late_decline) |
| cand-rexc-4M | candidate | 10 | 0.979 [0.974, 0.984] | – | – | 2693 / 2693 | yes | 6.3 | yes | not established (inconclusive: mean_F,worst_F,acquired_frac,no_late_decline) | not established (inconclusive: mean_F,worst_F,acquired_frac,no_late_decline) |
| cand-v1 | candidate | 10 | 0.981 [0.975, 0.988] | – | – | 3680 / 4497 | NO (8/10) | 23.2 | yes | fail: acquired_frac (inconclusive: mean_F,worst_F,no_late_decline) | fail: acquired_frac (inconclusive: mean_F,worst_F,no_late_decline) |

Paired differences (candidate − arm), mean [95% CI] and category, at 1 MiB and at the candidate's matched budget:

| candidate | vs | @1M | @matched |
|---|---|---|---|
| cand-v1 | replay | +0.282 [+0.236, +0.328] **advantage** | +0.282 [+0.236, +0.328] **advantage** (4M) |
| cand-v1 | derpp | +0.158 [+0.131, +0.184] **advantage** | +0.158 [+0.131, +0.184] **advantage** (4M) |
| cand-v1 | ridge | +0.635 [+0.523, +0.746] **advantage** | +0.635 [+0.518, +0.751] **advantage** (4M) |
| cand-v1 | ridge_disc | +0.007 [+0.002, +0.012] **advantage** | -0.000 [-0.004, +0.004] **tie-equivalent** (4M) |
| cand-v1 | knn | +0.654 [+0.530, +0.779] **advantage** | +0.654 [+0.530, +0.779] **advantage** (4M) |
| cand-rexc-1M | replay | +0.275 [+0.229, +0.321] **advantage** | +0.275 [+0.229, +0.321] **advantage** (1M) |
| cand-rexc-1M | derpp | +0.150 [+0.125, +0.176] **advantage** | +0.150 [+0.125, +0.176] **advantage** (1M) |
| cand-rexc-1M | ridge | +0.627 [+0.515, +0.739] **advantage** | +0.627 [+0.515, +0.739] **advantage** (1M) |
| cand-rexc-1M | ridge_disc | -0.000 [-0.005, +0.004] **tie-equivalent** | -0.000 [-0.005, +0.004] **tie-equivalent** (1M) |
| cand-rexc-1M | knn | +0.647 [+0.523, +0.771] **advantage** | +0.647 [+0.523, +0.771] **advantage** (1M) |
| cand-rexc-4M | replay | +0.280 [+0.232, +0.327] **advantage** | +0.280 [+0.232, +0.327] **advantage** (4M) |
| cand-rexc-4M | derpp | +0.155 [+0.128, +0.182] **advantage** | +0.155 [+0.128, +0.182] **advantage** (4M) |
| cand-rexc-4M | ridge | +0.632 [+0.520, +0.744] **advantage** | +0.632 [+0.516, +0.749] **advantage** (4M) |
| cand-rexc-4M | ridge_disc | +0.005 [-0.001, +0.010] **tie-equivalent** | -0.003 [-0.006, +0.001] **tie-equivalent** (4M) |
| cand-rexc-4M | knn | +0.652 [+0.528, +0.776] **advantage** | +0.652 [+0.528, +0.776] **advantage** (4M) |

Family metrics (sealed, mean [95% CI]):

| config | current_regime_final | mean_over_phase_ends | savings | final_on_same_regime_old_phases | final_on_other_regimes |
|---|---|---|---|---|---|
| 1M-derpp | 0.823 [0.793, 0.854] | 0.829 [0.811, 0.847] | 0.011 [-0.072, 0.094] | 0.823 [0.795, 0.851] | -0.516 [-0.727, -0.304] |
| 1M-knn | 0.327 [0.201, 0.453] | 0.474 [0.415, 0.533] | 0.253 [0.212, 0.293] | 0.336 [0.226, 0.446] | 0.168 [0.047, 0.289] |
| 1M-replay | 0.699 [0.649, 0.750] | 0.729 [0.695, 0.763] | -0.044 [-0.153, 0.066] | 0.705 [0.661, 0.750] | -0.302 [-0.484, -0.120] |
| 1M-ridge | 0.347 [0.233, 0.460] | 0.494 [0.436, 0.553] | 0.266 [0.223, 0.308] | 0.358 [0.240, 0.476] | 0.183 [0.057, 0.310] |
| 1M-ridge_disc | 0.974 [0.965, 0.984] | 0.972 [0.965, 0.980] | -0.406 [-0.614, -0.197] | 0.978 [0.970, 0.987] | -0.878 [-1.028, -0.727] |
| 4M-derpp | 0.823 [0.793, 0.854] | 0.829 [0.811, 0.847] | 0.011 [-0.072, 0.094] | 0.823 [0.795, 0.851] | -0.516 [-0.727, -0.304] |
| 4M-knn | 0.327 [0.201, 0.453] | 0.474 [0.415, 0.533] | 0.253 [0.212, 0.293] | 0.336 [0.226, 0.446] | 0.168 [0.047, 0.289] |
| 4M-replay | 0.699 [0.649, 0.750] | 0.729 [0.695, 0.763] | -0.044 [-0.153, 0.066] | 0.705 [0.661, 0.750] | -0.302 [-0.484, -0.120] |
| 4M-ridge | 0.346 [0.229, 0.464] | 0.501 [0.443, 0.559] | 0.264 [0.222, 0.307] | 0.361 [0.244, 0.478] | 0.183 [0.056, 0.309] |
| 4M-ridge_disc | 0.981 [0.976, 0.987] | 0.981 [0.976, 0.985] | -0.429 [-0.660, -0.198] | 0.984 [0.979, 0.988] | -0.871 [-1.030, -0.713] |
| cand-rexc-1M | 0.974 [0.966, 0.982] | 0.961 [0.953, 0.969] | 0.569 [0.479, 0.658] | 0.976 [0.971, 0.981] | -0.888 [-1.031, -0.746] |
| cand-rexc-4M | 0.979 [0.974, 0.984] | 0.970 [0.964, 0.977] | 0.581 [0.514, 0.649] | 0.980 [0.976, 0.984] | -0.885 [-1.029, -0.742] |
| cand-v1 | 0.981 [0.975, 0.988] | 0.975 [0.965, 0.984] | 0.900 [0.877, 0.924] | 0.982 [0.975, 0.989] | -0.887 [-1.028, -0.746] |

## 4. Bytes-vs-score Pareto tables

Every arm × budget and every candidate; sorted by measured bytes; **P** = Pareto-optimal (no other row has ≤ bytes and ≥ score with one strict).

**EB4**

| config | group | bytes KiB | primary | Pareto |
|---|---|---|---|---|
| 1M-ridgeL | schema-matched | 1016 | 0.531 [0.415, 0.647] | **P** |
| 1M-knnL | schema-matched | 1018 | 0.881 [0.845, 0.918] | **P** |
| 1M-knn | baseline | 1019 | 0.549 [0.508, 0.590] |  |
| 1M-ridge | baseline | 1021 | 0.551 [0.499, 0.604] |  |
| 1M-ridge_disc | baseline | 1021 | 0.493 [0.433, 0.554] |  |
| 1M-derpp | baseline | 1022 | 0.669 [0.627, 0.711] |  |
| 1M-replay | baseline | 1022 | 0.716 [0.680, 0.752] |  |
| 1M-replayL | schema-matched | 1022 | 0.891 [0.864, 0.918] | **P** |
| cand-mech-layout | candidate | 1528 | 0.919 [0.898, 0.939] | **P** |
| 2M-knnL | schema-matched | 2035 | 0.881 [0.845, 0.918] |  |
| 2M-ridge | baseline | 2036 | 0.584 [0.528, 0.640] |  |
| 2M-ridge_disc | baseline | 2036 | 0.511 [0.449, 0.572] |  |
| 2M-ridgeL | schema-matched | 2036 | 0.529 [0.412, 0.647] |  |
| 2M-knn | baseline | 2038 | 0.549 [0.508, 0.590] |  |
| 2M-derpp | baseline | 2043 | 0.669 [0.627, 0.711] |  |
| 2M-replay | baseline | 2044 | 0.716 [0.680, 0.752] |  |
| 2M-replayL | schema-matched | 2044 | 0.891 [0.864, 0.918] |  |

**EB3**

| config | group | bytes KiB | primary | Pareto |
|---|---|---|---|---|
| 1M-ridgeL | schema-matched | 1002 | 0.876 [0.863, 0.889] | **P** |
| 1M-ridge | baseline | 1018 | 0.845 [0.830, 0.861] |  |
| 1M-ridge_disc | baseline | 1018 | 0.837 [0.821, 0.852] |  |
| 1M-knn | baseline | 1021 | 0.773 [0.764, 0.781] |  |
| 1M-derpp | baseline | 1021 | 0.446 [0.316, 0.577] |  |
| 1M-replayL | schema-matched | 1022 | 0.738 [0.674, 0.802] |  |
| 1M-replay | baseline | 1022 | 0.731 [0.662, 0.801] |  |
| cand-crisp-posthoc100-schema | candidate | 2486 | 0.932 [0.922, 0.942] | **P** |
| cand-crisp-design-schema | candidate | 2573 | 0.912 [0.892, 0.932] |  |
| 4M-ridgeL | schema-matched | 4073 | 0.935 [0.927, 0.943] | **P** |
| 4M-ridge | baseline | 4084 | 0.911 [0.902, 0.920] |  |
| 4M-ridge_disc | baseline | 4084 | 0.906 [0.897, 0.915] |  |
| 4M-knn | baseline | 4085 | 0.773 [0.764, 0.781] |  |
| 4M-derpp | baseline | 4085 | 0.446 [0.316, 0.577] |  |
| 4M-replayL | schema-matched | 4088 | 0.738 [0.674, 0.802] |  |
| 4M-replay | baseline | 4088 | 0.731 [0.662, 0.801] |  |
| cand-v1 | candidate | 7749 | 0.896 [0.885, 0.908] |  |
| cand-v0p_schema | candidate | 7919 | 0.909 [0.900, 0.917] |  |
| 8M-ridgeL | schema-matched | 8065 | 0.948 [0.942, 0.955] | **P** |
| 8M-replay | baseline | 8136 | 0.731 [0.662, 0.801] |  |
| 8M-ridge | baseline | 8160 | 0.931 [0.923, 0.938] |  |
| 8M-ridge_disc | baseline | 8160 | 0.929 [0.922, 0.935] |  |
| 8M-knn | baseline | 8170 | 0.773 [0.764, 0.781] |  |
| 8M-derpp | baseline | 8170 | 0.446 [0.316, 0.577] |  |
| 8M-replayL | schema-matched | 8176 | 0.738 [0.674, 0.802] |  |
| 16M-ridgeL | schema-matched | 16268 | 0.959 [0.954, 0.963] | **P** |
| 16M-replay | baseline | 16271 | 0.731 [0.662, 0.801] |  |
| 16M-ridge | baseline | 16335 | 0.945 [0.940, 0.951] |  |
| 16M-ridge_disc | baseline | 16335 | 0.943 [0.938, 0.949] |  |
| 16M-knn | baseline | 16340 | 0.773 [0.764, 0.781] |  |
| 16M-derpp | baseline | 16341 | 0.446 [0.316, 0.577] |  |
| 16M-replayL | schema-matched | 16351 | 0.738 [0.674, 0.802] |  |

**EB7**

| config | group | bytes KiB | primary | Pareto |
|---|---|---|---|---|
| cand-certgate | candidate | 84 | 0.907 [0.876, 0.938] | **P** |
| 128K-ridge | baseline | 125 | -0.051 [-0.180, 0.078] |  |
| 128K-ridge_disc | baseline | 125 | -0.169 [-0.219, -0.118] |  |
| 128K-knn | baseline | 126 | 0.908 [0.890, 0.927] | **P** |
| 128K-derpp | baseline | 127 | -0.209 [-0.245, -0.174] |  |
| 128K-replay | baseline | 127 | 0.028 [-0.163, 0.219] |  |
| 512K-knn | baseline | 509 | 0.908 [0.890, 0.927] |  |
| 512K-ridge | baseline | 510 | 0.146 [-0.110, 0.401] |  |
| 512K-ridge_disc | baseline | 510 | -0.098 [-0.209, 0.013] |  |
| 512K-derpp | baseline | 510 | -0.207 [-0.244, -0.171] |  |
| 512K-replay | baseline | 511 | 0.097 [-0.132, 0.325] |  |
| cand-crisp-posthoc100 | candidate | 533 | 0.771 [0.719, 0.823] |  |
| 1M-knn | baseline | 1017 | 0.908 [0.890, 0.927] |  |
| 1M-replay | baseline | 1018 | 0.124 [-0.084, 0.333] |  |
| 1M-derpp | baseline | 1021 | -0.208 [-0.243, -0.173] |  |
| 1M-ridge | baseline | 1021 | 0.265 [0.004, 0.526] |  |
| 1M-ridge_disc | baseline | 1021 | -0.043 [-0.175, 0.089] |  |
| 2M-knn | baseline | 2035 | 0.908 [0.890, 0.927] |  |
| 2M-ridge | baseline | 2036 | 0.286 [0.011, 0.561] |  |
| 2M-ridge_disc | baseline | 2036 | 0.031 [-0.142, 0.204] |  |
| 2M-derpp | baseline | 2042 | -0.208 [-0.243, -0.173] |  |
| 2M-replay | baseline | 2044 | 0.124 [-0.084, 0.333] |  |

**EB6**

| config | group | bytes KiB | primary | Pareto |
|---|---|---|---|---|
| cand-rexc-1M | candidate | 625 | 0.974 [0.966, 0.982] | **P** |
| 1M-ridge | baseline | 1018 | 0.347 [0.233, 0.460] |  |
| 1M-ridge_disc | baseline | 1018 | 0.974 [0.965, 0.984] | **P** |
| 1M-knn | baseline | 1021 | 0.327 [0.201, 0.453] |  |
| 1M-derpp | baseline | 1021 | 0.823 [0.793, 0.854] |  |
| 1M-replay | baseline | 1022 | 0.699 [0.649, 0.750] |  |
| cand-rexc-4M | candidate | 2693 | 0.979 [0.974, 0.984] | **P** |
| cand-v1 | candidate | 3680 | 0.981 [0.975, 0.988] | **P** |
| 4M-knn | baseline | 4082 | 0.327 [0.201, 0.453] |  |
| 4M-derpp | baseline | 4084 | 0.823 [0.793, 0.854] |  |
| 4M-ridge | baseline | 4084 | 0.346 [0.229, 0.464] |  |
| 4M-ridge_disc | baseline | 4084 | 0.981 [0.976, 0.987] | **P** |
| 4M-replay | baseline | 4088 | 0.699 [0.649, 0.750] |  |

## 5. Tuning of the schema-matched baselines (dev seed 1000, 8 configurations each; D-R6-DEV-1)

- `results/R6-CONFIRM/tuning/EB3L/SELECTION.json` (sha256 `64a88516ab5e7f46`): calib/replayL → cfg7 {"lr": 0.003, "replay_batch": 64, "steps_per_batch": 4} (dev C.final_mean 0.757); calib/ridgeL → cfg3 {"lam": 0.1, "scale": 0.5} (dev C.final_mean 0.824)
- `results/R6-CONFIRM/tuning/EB4L/SELECTION.json` (sha256 `832e74f6bedf33e1`): calib/knnL → cfg4 {"k": 7} (dev C.final_mean 0.911); calib/replayL → cfg7 {"lr": 0.003, "replay_batch": 64, "steps_per_batch": 4} (dev C.final_mean 0.911); calib/ridgeL → cfg4 {"lam": 1.0, "scale": 1.0} (dev C.final_mean 0.678)

## 6. Run status, failures, flags

| manifest | done | finally failed | pending |
|---|---|---|---|
| R6-CONF-EB4 | 170 | 0 | 0 |
| R6-CONF-EB3 | 320 | 0 | 0 |
| R6-CONF-EB7 | 220 | 0 | 0 |
| R6-CONF-EB6 | 130 | 0 | 0 |

Evaluator flags other than the expected performance flags (forgetting_above_L3, over_budget, plasticity_below_fresh, no_acquisition), per family, with the count of R5 screening cells of the same family carrying the same flag (R5 comparison computed from results/R5-SCREEN-*/*/metrics.json):

- `bytes_underreported` on EB4: 4 R6 cells, arms cand-mech-layout; R5 EB4: 9 / 145 cells
- `privileged_context_in_x` on EB3: 320 R6 cells, arms 16M-derpp, 16M-knn, 16M-replay, 16M-replayL, 16M-ridge, 16M-ridgeL, 16M-ridge_disc, 1M-derpp …; R5 EB3: 95 / 165 cells
- `routing_impure` on EB3: 20 R6 cells, arms cand-v0p_schema, cand-v1; R5 EB3: 45 / 165 cells
- `routing_impure` on EB6: 10 R6 cells, arms cand-v1; R5 EB6: 20 / 70 cells
- `train_eval_overlap` on EB7: 22 R6 cells, arms 128K-derpp, 128K-knn, 128K-replay, 128K-ridge, 128K-ridge_disc, 1M-derpp, 1M-knn, 1M-replay …; R5 EB7: 54 / 135 cells

## 7. Provenance

- `experiments/R6-CONF-EB4/manifest.json` sha256 `05dcd81ec9484b06…` — registry: registered 2026-12-09T06:08:43, started 2026-12-09T06:09:01, completed 2026-12-09T07:31:19
- `experiments/R6-CONF-EB3/manifest.json` sha256 `686074870e0c72a2…` — registry: registered 2026-12-09T06:08:43, started 2026-12-09T06:09:01, completed 2026-12-09T07:31:21
- `experiments/R6-CONF-EB7/manifest.json` sha256 `37fcc66174f05345…` — registry: registered 2026-12-09T06:08:44, started 2026-12-09T06:09:01, completed 2026-12-09T07:31:22
- `experiments/R6-CONF-EB6/manifest.json` sha256 `7feacdea690e2a7b…` — registry: registered 2026-12-09T06:08:44, started 2026-12-09T06:09:01, completed 2026-12-09T07:31:22
- `experiments/R6-TUNE-EB3L/manifest.json` sha256 `c4d012e5d180ec87…` — registry: registered 2026-12-09T06:08:43, started 2026-12-09T06:09:01, completed 2026-12-09T07:31:21
- `experiments/R6-TUNE-EB4L/manifest.json` sha256 `b60168b73295e7b3…` — registry: registered 2026-12-09T06:08:42, started 2026-12-09T06:09:01, completed 2026-12-09T07:31:19
- `experiments/R6-PLAN/learners/r6lb.py` sha256 `6f9dbe28eddaefe0…` (pinned in the manifests; every cell's `r6_env.json` records it)
- Level-3 functions and metric extraction: reviews/R5/make_report.py (level3, l3_label, R5-DEC-8 TREND_TOL) and experiments/R5-PLAN/famx.py, imported unchanged; per-seed values: reviews/R6/report_data/<FAM>.json.
