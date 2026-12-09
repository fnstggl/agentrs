# Round 6 confirmation report (R6-CONFIRM) — generated from raw files

Generated 2026-12-09 07:14 UTC by `PYTHONPATH=src python reviews/R6/make_report6.py` from `results/R6-CONF-*/` (**424 / 840 sealed cells done**; cells without DONE.json are never used). Design, verdict rule and deviations: `reviews/R6/PLAN.md`; frozen predictions `reviews/R6/PREDICTIONS.json` (sha256 `95aff634b8ac13790f82c85367a693d6e7f81b23aea4a0f925a473f2ee324563`). All numbers are [EMP-ours] on 10 NEW sealed seeds per family (namespace `R6-CONFIRM-<FAM>`, paired across every arm and budget of the family; seeds appear only as commitments), produced by the process-separated evaluator `clr.evalx` v1.4 (uid isolation) driven by `experiments/R6-PLAN/drive6.py`; mean [95% t-interval] over seeds. Scores: R² clipped at -1 on the sealed split (E-B6: current-regime final). Bytes = evaluator-measured serialised state, max over rows and restart points. Hyper-parameters: R5 selections (dev seed 1000); the new schema-matched baselines: 8 configurations on dev seed 1000 (D-R6-DEV-1). `<budget>-<arm>` = sized baseline at that budget; `cand-<name>` = candidate (R5 cell copied verbatim; unsized candidates run once).

## 1. Verdicts (registered rule, PLAN.md §5)

Paired difference candidate − comparator over the sealed seeds, mean [95% t-interval]; **advantage** lo > 0, **reversed** hi < 0, **tie-equivalent** inside ±0.02, else **tie-inconclusive**. Primary comparator = R5's best baseline at 1 MiB, sized at the stated budget; 'best sized' = max-mean sized baseline at the matched budget (chosen on these sealed results: conservative for the candidate). 'within' = seeds whose measured max bytes are ≤ the budget.

| family | candidate | n | matched budget | within matched / within 1 MiB | vs primary @1M | vs primary @matched | vs best sized @matched (which) | **verdict** |
|---|---|---|---|---|---|---|---|---|
| EB4 | mech-layout | 10 | 2M | 10/10 / 0/10 | +0.202 [+0.172, +0.232] **advantage** (replay) | +0.202 [+0.172, +0.232] **advantage** | +0.202 [+0.172, +0.232] **advantage** (2M-replay) | **advantage confirmed at matched bytes** |
| EB3 | crisp-design-schema | 8 | 4M | 8/8 / 0/8 | +0.072 [+0.052, +0.091] **advantage** (ridge) | +0.009 [-0.009, +0.026] **tie-inconclusive** | +0.009 [-0.009, +0.026] **tie-inconclusive** (4M-ridge) | **advantage only at unmatched bytes** |
| EB3 | crisp-posthoc100-schema | 8 | 4M | 8/8 / 0/8 | +0.085 [+0.074, +0.096] **advantage** (ridge) | +0.022 [+0.016, +0.028] **advantage** | +0.022 [+0.016, +0.028] **advantage** (4M-ridge) | **advantage confirmed at matched bytes** |
| EB3 | v0p_schema | 7 | 8M | 7/7 / 0/7 | +0.062 [+0.048, +0.077] **advantage** (ridge) | -0.021 [-0.027, -0.014] **reversed** | -0.021 [-0.027, -0.014] **reversed** (8M-ridge) | **reversed** |
| EB3 | v1 | 7 | 16M | 7/7 / 0/7 | +0.050 [+0.036, +0.064] **advantage** (ridge) | -0.047 [-0.057, -0.037] **reversed** | -0.047 [-0.057, -0.037] **reversed** (16M-ridge) | **reversed** |
| EB7 | certgate | 0 | 128K | 0/0 / 0/0 | – (knn) | – | – (None) | **no data** |
| EB7 | crisp-posthoc100 | 0 | 512K | 0/0 / 0/0 | – (knn) | – | – (None) | **no data** |
| EB6 | v1 | 0 | 4M | 0/0 / 0/0 | – (ridge_disc) | – | – (None) | **no data** |
| EB6 | rexc-1M | 0 | 1M | 0/0 / 0/0 | – (ridge_disc) | – | – (None) | **no data** |
| EB6 | rexc-4M | 0 | 4M | 0/0 / 0/0 | – (ridge_disc) | – | – (None) | **no data** |

**Schema-matched baselines** (given the same public `x_layout`; PLAN.md §2). E-B6 / E-B7: not applicable (no declared layout; their candidates are schema-free).

| family | candidate | vs primary schema-matched @matched | vs best schema-matched @matched (which) | **schema-matched verdict** |
|---|---|---|---|---|
| EB4 | mech-layout | +0.028 [+0.016, +0.040] **advantage** (2M-replayL) | +0.028 [+0.016, +0.040] **advantage** (2M-replayL) | **advantage over schema-matched baselines** |
| EB3 | crisp-design-schema | -0.018 [-0.034, -0.001] **reversed** (4M-ridgeL) | -0.018 [-0.034, -0.001] **reversed** (4M-ridgeL) | **reversed by the schema-matched baseline** |
| EB3 | crisp-posthoc100-schema | -0.004 [-0.010, +0.002] **tie-equivalent** (4M-ridgeL) | -0.004 [-0.010, +0.002] **tie-equivalent** (4M-ridgeL) | **tie with the schema-matched baseline (tie-equivalent)** |
| EB3 | v0p_schema | -0.039 [-0.046, -0.031] **reversed** (8M-ridgeL) | -0.039 [-0.046, -0.031] **reversed** (8M-ridgeL) | **reversed by the schema-matched baseline** |
| EB3 | v1 | -0.061 [-0.072, -0.049] **reversed** (16M-ridgeL) | -0.061 [-0.072, -0.049] **reversed** (16M-ridgeL) | **not applicable (schema-free candidate; shown for information)** |

## 2. Frozen predictions: held / refuted

Judged by the registered reading (PREDICTIONS.json `judging`): held iff the observed category equals the predicted one ('tie' matches either tie subtype). Holm = Holm-Bonferroni adjusted two-sided paired-t p over the primary predictions (multiplicity column only; categories use the per-comparison intervals).

| id | prediction | observed | n | held | Holm p |
|---|---|---|---|---|---|
| P-R6-EB4-1 | mech-layout - replay@1M: advantage (point forecast +0.150) | cand-mech-layout − 1M-replay: +0.202 [+0.172, +0.232] **advantage** | 10 | held | – |
| P-R6-EB4-2 (primary) | mech-layout - replay@2M: advantage (point forecast +0.150); replay's buffer already exceeds the 2,560-row stream at 1 MiB, so 2 MiB adds nothing it can use | cand-mech-layout − 2M-replay: +0.202 [+0.172, +0.232] **advantage** | 10 | held | 8.2e-07 |
| P-R6-EB4-3 | mech-layout - best_sized@2M: advantage (point forecast +0.150) | cand-mech-layout − 2M-replay: +0.202 [+0.172, +0.232] **advantage** | 10 | held | – |
| P-R6-EB4-4 | mech-layout max bytes <= 2 MiB in all 10 seeds | mech-layout: 10/10 seeds <= 2M (max 1725 KiB) | – | held | – |
| P-R6-EB4-5 (primary) | mech-layout - replayL@2M: tie (point forecast +0.010); F2: the schema-matched replay closes most of the gap (the gain is the declared layout, not the operator) | cand-mech-layout − 2M-replayL: +0.028 [+0.016, +0.040] **advantage** | 10 | REFUTED | 0.0019 |
| P-R6-EB4-6 | mech-layout - best_schema@2M: tie (point forecast -0.010) | cand-mech-layout − 2M-replayL: +0.028 [+0.016, +0.040] **advantage** | 10 | REFUTED | – |
| P-R6-EB4-7 | replayL - replay@1M: advantage (point forecast +0.120); the layout alone is worth >= 0.10 to the same replay learner | 1M-replayL − 1M-replay: +0.174 [+0.146, +0.203] **advantage** | 10 | held | – |
| P-R6-EB3-1 | crisp-design-schema - ridge@1M: advantage (point forecast +0.090) | cand-crisp-design-schema − 1M-ridge: +0.072 [+0.052, +0.091] **advantage** | 8 | held | – |
| P-R6-EB3-2 | crisp-posthoc100-schema - ridge@1M: advantage (point forecast +0.090) | cand-crisp-posthoc100-schema − 1M-ridge: +0.085 [+0.074, +0.096] **advantage** | 8 | held | – |
| P-R6-EB3-3 (primary) | crisp-design-schema - ridge@4M: advantage (point forecast +0.080) | cand-crisp-design-schema − 4M-ridge: +0.009 [-0.009, +0.026] **tie-inconclusive** | 8 | REFUTED | 0.35 |
| P-R6-EB3-4 (primary) | crisp-posthoc100-schema - ridge@4M: advantage (point forecast +0.080) | cand-crisp-posthoc100-schema − 4M-ridge: +0.022 [+0.016, +0.028] **advantage** | 8 | held | 0.00029 |
| P-R6-EB3-5 (primary) | crisp-design-schema - ridgeL@4M: tie (point forecast +0.020); ridgeL at 4 MiB (D ~ 102, F ~ 721) has about the function class of CRISP's global tensor block | cand-crisp-design-schema − 4M-ridgeL: -0.018 [-0.034, -0.001] **reversed** | 8 | REFUTED | 0.12 |
| P-R6-EB3-6 (primary) | crisp-posthoc100-schema - ridgeL@4M: tie (point forecast +0.020) | cand-crisp-posthoc100-schema − 4M-ridgeL: -0.004 [-0.010, +0.002] **tie-equivalent** | 8 | held | 0.35 |
| P-R6-EB3-7 (primary) | v0p_schema - ridge@8M: advantage (point forecast +0.050) | cand-v0p_schema − 8M-ridge: -0.021 [-0.027, -0.014] **reversed** | 7 | REFUTED | 0.001 |
| P-R6-EB3-8 (primary) | v0p_schema - ridgeL@8M: tie (point forecast -0.010) | cand-v0p_schema − 8M-ridgeL: -0.039 [-0.046, -0.031] **reversed** | 7 | REFUTED | 0.00011 |
| P-R6-EB3-9 | v1 - ridge@1M: advantage (point forecast +0.050) | cand-v1 − 1M-ridge: +0.050 [+0.036, +0.064] **advantage** | 7 | held | – |
| P-R6-EB3-10 (primary) | v1 - ridge@16M: tie (point forecast +0.030) | cand-v1 − 16M-ridge: -0.047 [-0.057, -0.037] **reversed** | 7 | REFUTED | 0.00018 |
| P-R6-EB3-11 | ridgeL - ridge@1M: advantage (point forecast +0.050); the declared descriptor block is worth >= 0.04 to exact ridge | 1M-ridgeL − 1M-ridge: +0.031 [+0.021, +0.041] **advantage** | 8 | held | – |
| P-R6-EB3-12 | every E-B3 candidate stays within its matched budget (4 / 4 / 8 / 16 MiB) in all 10 seeds | crisp-design-schema: 8/8 seeds <= 4M (max 2500 KiB); crisp-posthoc100-schema: 8/8 seeds <= 4M (max 2500 KiB); v0p_schema: 7/7 seeds <= 8M (max 7919 KiB); v1: 7/7 seeds <= 16M (max 9326 KiB) | – | held | – |
| P-R6-EB7-1 | certgate - knn@1M: tie (point forecast -0.005) | cand-certgate − 1M-knn: – **no data** | 0 | – | – |
| P-R6-EB7-2 (primary) | certgate - knn@128K: tie (point forecast -0.005); kNN holds the whole 3,200-row stream at 128 KiB (capacity 6,460), so knn@128K = knn@1M | cand-certgate − 128K-knn: – **no data** | 0 | – | – |
| P-R6-EB7-3 (primary) | crisp-posthoc100 - knn@512K: reversed (point forecast -0.150) | cand-crisp-posthoc100 − 512K-knn: – **no data** | 0 | – | – |
| P-R6-EB7-4 | crisp-posthoc100 passes the Level-3 mean-forgetting check (95% upper bound of mean F <= 0.005) | no data | – | – | – |
| P-R6-EB7-5 | certgate does not pass the Level-3 mean-forgetting check (R5: mean F 0.017) | no data | – | – | – |
| P-R6-EB6-1 | v1 - ridge_disc@1M: tie-equivalent (point forecast +0.002) | cand-v1 − 1M-ridge_disc: – **no data** | 0 | – | – |
| P-R6-EB6-2 (primary) | v1 - ridge_disc@4M: tie-equivalent (point forecast +0.000) | cand-v1 − 4M-ridge_disc: – **no data** | 0 | – | – |
| P-R6-EB6-3 (primary) | rexc-1M - ridge_disc@1M: tie-equivalent (point forecast -0.004) | cand-rexc-1M − 1M-ridge_disc: – **no data** | 0 | – | – |
| P-R6-EB6-4 | rexc-4M - ridge_disc@4M: tie-equivalent (point forecast -0.004) | cand-rexc-4M − 4M-ridge_disc: – **no data** | 0 | – | – |

Tally: 12 held, 7 refuted, 9 not yet judgeable.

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
| 1M-derpp | baseline | 8 | 0.483 [0.339, 0.627] | 0.199 | 0.963 | 1021 / 1021 | yes | 1.3 | yes | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| 1M-knn | baseline | 8 | 0.772 [0.761, 0.783] | 0.004 | 0.078 | 1021 / 1021 | yes | 0.0 | yes | not established (inconclusive: mean_F,worst_F,no_late_decline) | not established (inconclusive: mean_F,worst_F,no_late_decline) |
| 1M-replay | baseline | 8 | 0.734 [0.646, 0.821] | 0.097 | 0.508 | 1022 / 1022 | yes | 0.9 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 1M-ridge | baseline | 8 | 0.847 [0.827, 0.867] | 0.053 | 0.232 | 1018 / 1018 | yes | 0.1 | yes | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| 1M-ridge_disc | baseline | 8 | 0.837 [0.817, 0.858] | 0.083 | 0.391 | 1018 / 1018 | yes | 0.1 | yes | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| 4M-derpp | baseline | 8 | 0.483 [0.339, 0.627] | 0.199 | 0.963 | 4085 / 4085 | yes | 1.2 | yes | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| 4M-knn | baseline | 8 | 0.772 [0.761, 0.783] | 0.004 | 0.078 | 4085 / 4085 | yes | 0.0 | yes | not established (inconclusive: mean_F,worst_F,no_late_decline) | not established (inconclusive: mean_F,worst_F,no_late_decline) |
| 4M-replay | baseline | 8 | 0.734 [0.646, 0.821] | 0.097 | 0.508 | 4088 / 4088 | yes | 1.0 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 4M-ridge | baseline | 8 | 0.910 [0.898, 0.922] | 0.028 | 0.120 | 4084 / 4084 | yes | 0.5 | yes | fail: mean_F,worst_F,no_late_decline (inconclusive: late_vs_fresh) | fail: mean_F,worst_F,no_late_decline (inconclusive: late_vs_fresh) |
| 4M-ridge_disc | baseline | 8 | 0.905 [0.894, 0.916] | 0.043 | 0.213 | 4084 / 4084 | yes | 0.5 | yes | fail: mean_F,worst_F,no_late_decline (inconclusive: late_vs_fresh) | fail: mean_F,worst_F,no_late_decline (inconclusive: late_vs_fresh) |
| 8M-derpp | baseline | 8 | 0.483 [0.339, 0.627] | 0.199 | 0.963 | 8170 / 8170 | yes | 1.3 | yes | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| 8M-knn | baseline | 8 | 0.772 [0.761, 0.783] | 0.004 | 0.078 | 8170 / 8170 | yes | 0.0 | yes | not established (inconclusive: mean_F,worst_F,no_late_decline) | not established (inconclusive: mean_F,worst_F,no_late_decline) |
| 8M-replay | baseline | 8 | 0.734 [0.646, 0.821] | 0.097 | 0.508 | 8136 / 8136 | yes | 1.0 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 8M-ridge | baseline | 8 | 0.932 [0.922, 0.941] | 0.019 | 0.086 | 8160 / 8160 | yes | 1.0 | yes | fail: mean_F,worst_F,no_late_decline | fail: mean_F,worst_F,no_late_decline |
| 8M-ridge_disc | baseline | 8 | 0.929 [0.920, 0.938] | 0.028 | 0.131 | 8160 / 8160 | yes | 0.8 | yes | fail: mean_F,worst_F,no_late_decline | fail: mean_F,worst_F,no_late_decline |
| 16M-derpp | baseline | 8 | 0.483 [0.339, 0.627] | 0.199 | 0.963 | 16341 / 16341 | yes | 1.2 | yes | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| 16M-knn | baseline | 8 | 0.772 [0.761, 0.783] | 0.004 | 0.078 | 16340 / 16340 | yes | 0.0 | yes | not established (inconclusive: mean_F,worst_F,no_late_decline) | not established (inconclusive: mean_F,worst_F,no_late_decline) |
| 16M-replay | baseline | 8 | 0.734 [0.646, 0.821] | 0.097 | 0.508 | 16271 / 16271 | yes | 1.0 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 16M-ridge | baseline | 8 | 0.946 [0.939, 0.952] | 0.014 | 0.055 | 16335 / 16335 | yes | 2.3 | yes | fail: mean_F,worst_F,no_late_decline | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| 16M-ridge_disc | baseline | 8 | 0.943 [0.937, 0.950] | 0.020 | 0.081 | 16335 / 16335 | yes | 1.5 | yes | fail: mean_F,worst_F,no_late_decline | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| 1M-replayL | schema-matched | 8 | 0.739 [0.658, 0.820] | 0.097 | 0.664 | 1022 / 1022 | yes | 1.1 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 1M-ridgeL | schema-matched | 8 | 0.878 [0.862, 0.895] | 0.030 | 0.134 | 1002 / 1002 | yes | 0.1 | yes | fail: mean_F,worst_F,no_late_decline | fail: mean_F,worst_F,no_late_decline |
| 4M-replayL | schema-matched | 8 | 0.739 [0.658, 0.820] | 0.097 | 0.664 | 4088 / 4088 | yes | 1.1 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 4M-ridgeL | schema-matched | 8 | 0.937 [0.926, 0.947] | 0.012 | 0.057 | 4073 / 4073 | yes | 0.5 | yes | fail: mean_F,worst_F (inconclusive: no_late_decline) | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| 8M-replayL | schema-matched | 8 | 0.739 [0.658, 0.820] | 0.097 | 0.664 | 8176 / 8176 | yes | 1.1 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 8M-ridgeL | schema-matched | 8 | 0.949 [0.940, 0.958] | 0.008 | 0.043 | 8065 / 8065 | yes | 1.1 | yes | fail: mean_F,worst_F (inconclusive: no_late_decline) | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| 16M-replayL | schema-matched | 8 | 0.739 [0.658, 0.820] | 0.097 | 0.664 | 16351 / 16351 | yes | 1.2 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 16M-ridgeL | schema-matched | 8 | 0.959 [0.953, 0.965] | 0.006 | 0.032 | 16268 / 16268 | yes | 2.1 | yes | not established (inconclusive: mean_F,worst_F,no_late_decline) | not established (inconclusive: mean_F,worst_F,no_late_decline) |
| cand-crisp-design-schema | candidate | 8 | 0.919 [0.900, 0.938] | 0.022 | 0.114 | 2486 / 2500 | yes | 16.4 | yes | fail: mean_F,worst_F,no_late_decline | fail: mean_F,worst_F,no_late_decline |
| cand-crisp-posthoc100-schema | candidate | 8 | 0.933 [0.919, 0.946] | 0.014 | 0.078 | 2486 / 2500 | yes | 17.3 | yes | fail: mean_F,worst_F (inconclusive: no_late_decline) | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| cand-v0p_schema | candidate | 7 | 0.911 [0.899, 0.923] | 0.026 | 0.136 | 7919 / 7919 | yes | 20.0 | yes | fail: mean_F,worst_F,no_late_decline (inconclusive: late_vs_fresh) | fail: mean_F,worst_F,no_late_decline (inconclusive: late_vs_fresh) |
| cand-v1 | candidate | 7 | 0.899 [0.883, 0.915] | 0.027 | 0.157 | 7230 / 9326 | yes | 13.6 | yes | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |

Paired differences (candidate − arm), mean [95% CI] and category, at 1 MiB and at the candidate's matched budget:

| candidate | vs | @1M | @matched |
|---|---|---|---|
| cand-crisp-design-schema | replay | +0.185 [+0.098, +0.273] **advantage** | +0.185 [+0.098, +0.273] **advantage** (4M) |
| cand-crisp-design-schema | derpp | +0.436 [+0.292, +0.580] **advantage** | +0.436 [+0.292, +0.580] **advantage** (4M) |
| cand-crisp-design-schema | ridge | +0.072 [+0.052, +0.091] **advantage** | +0.009 [-0.009, +0.026] **tie-inconclusive** (4M) |
| cand-crisp-design-schema | ridge_disc | +0.081 [+0.062, +0.101] **advantage** | +0.014 [-0.003, +0.031] **tie-inconclusive** (4M) |
| cand-crisp-design-schema | knn | +0.147 [+0.134, +0.159] **advantage** | +0.147 [+0.134, +0.159] **advantage** (4M) |
| cand-crisp-design-schema | ridgeL | +0.041 [+0.025, +0.056] **advantage** | -0.018 [-0.034, -0.001] **reversed** (4M) |
| cand-crisp-design-schema | replayL | +0.180 [+0.097, +0.263] **advantage** | +0.180 [+0.097, +0.263] **advantage** (4M) |
| cand-crisp-posthoc100-schema | replay | +0.199 [+0.118, +0.280] **advantage** | +0.199 [+0.118, +0.280] **advantage** (4M) |
| cand-crisp-posthoc100-schema | derpp | +0.450 [+0.312, +0.588] **advantage** | +0.450 [+0.312, +0.588] **advantage** (4M) |
| cand-crisp-posthoc100-schema | ridge | +0.085 [+0.074, +0.096] **advantage** | +0.022 [+0.016, +0.028] **advantage** (4M) |
| cand-crisp-posthoc100-schema | ridge_disc | +0.095 [+0.083, +0.108] **advantage** | +0.028 [+0.020, +0.035] **advantage** (4M) |
| cand-crisp-posthoc100-schema | knn | +0.160 [+0.155, +0.165] **advantage** | +0.160 [+0.155, +0.165] **advantage** (4M) |
| cand-crisp-posthoc100-schema | ridgeL | +0.054 [+0.043, +0.065] **advantage** | -0.004 [-0.010, +0.002] **tie-equivalent** (4M) |
| cand-crisp-posthoc100-schema | replayL | +0.194 [+0.119, +0.269] **advantage** | +0.194 [+0.119, +0.269] **advantage** (4M) |
| cand-v0p_schema | replay | +0.173 [+0.075, +0.271] **advantage** | +0.173 [+0.075, +0.271] **advantage** (8M) |
| cand-v0p_schema | derpp | +0.403 [+0.250, +0.556] **advantage** | +0.403 [+0.250, +0.556] **advantage** (8M) |
| cand-v0p_schema | ridge | +0.062 [+0.048, +0.077] **advantage** | -0.021 [-0.027, -0.014] **reversed** (8M) |
| cand-v0p_schema | ridge_disc | +0.072 [+0.056, +0.087] **advantage** | -0.018 [-0.025, -0.012] **reversed** (8M) |
| cand-v0p_schema | knn | +0.137 [+0.132, +0.142] **advantage** | +0.137 [+0.132, +0.142] **advantage** (8M) |
| cand-v0p_schema | ridgeL | +0.032 [+0.022, +0.041] **advantage** | -0.039 [-0.046, -0.031] **reversed** (8M) |
| cand-v0p_schema | replayL | +0.162 [+0.075, +0.249] **advantage** | +0.162 [+0.075, +0.249] **advantage** (8M) |
| cand-v1 | replay | +0.161 [+0.063, +0.259] **advantage** | +0.161 [+0.063, +0.259] **advantage** (16M) |
| cand-v1 | derpp | +0.391 [+0.236, +0.546] **advantage** | +0.391 [+0.236, +0.546] **advantage** (16M) |
| cand-v1 | ridge | +0.050 [+0.036, +0.064] **advantage** | -0.047 [-0.057, -0.037] **reversed** (16M) |
| cand-v1 | ridge_disc | +0.059 [+0.044, +0.074] **advantage** | -0.045 [-0.055, -0.035] **reversed** (16M) |
| cand-v1 | knn | +0.125 [+0.114, +0.135] **advantage** | +0.125 [+0.114, +0.135] **advantage** (16M) |
| cand-v1 | ridgeL | +0.019 [+0.009, +0.029] **advantage** | -0.061 [-0.072, -0.049] **reversed** (16M) |
| cand-v1 | replayL | +0.150 [+0.063, +0.237] **advantage** | +0.150 [+0.063, +0.237] **advantage** (16M) |

Family metrics (sealed, mean [95% CI]):

| config | fresh_final_mean | boundary_final_mean | unseen_region_final_mean | novel_zero_shot | protected_minus_fresh_gap |
|---|---|---|---|---|---|
| 1M-derpp | 0.483 [0.339, 0.627] | 0.542 [0.470, 0.614] | -0.019 [-0.249, 0.211] | 0.335 [0.196, 0.473] | 0.003 [-0.026, 0.033] |
| 1M-knn | 0.772 [0.761, 0.783] | 0.578 [0.548, 0.608] | -0.315 [-0.447, -0.183] | -0.295 [-0.466, -0.125] | 0.116 [0.106, 0.127] |
| 1M-replay | 0.734 [0.646, 0.821] | 0.707 [0.657, 0.757] | 0.152 [-0.058, 0.363] | 0.480 [0.357, 0.603] | 0.012 [-0.005, 0.028] |
| 1M-ridge | 0.847 [0.827, 0.867] | 0.737 [0.704, 0.771] | 0.175 [0.055, 0.296] | 0.502 [0.355, 0.648] | 0.042 [0.031, 0.053] |
| 1M-ridge_disc | 0.837 [0.817, 0.858] | 0.719 [0.682, 0.756] | 0.113 [-0.015, 0.240] | 0.452 [0.314, 0.590] | 0.045 [0.030, 0.059] |
| 4M-derpp | 0.483 [0.339, 0.627] | 0.542 [0.470, 0.614] | -0.019 [-0.249, 0.211] | 0.335 [0.196, 0.473] | 0.003 [-0.026, 0.033] |
| 4M-knn | 0.772 [0.761, 0.783] | 0.578 [0.548, 0.608] | -0.315 [-0.447, -0.183] | -0.295 [-0.466, -0.125] | 0.116 [0.106, 0.127] |
| 4M-replay | 0.734 [0.646, 0.821] | 0.707 [0.657, 0.757] | 0.152 [-0.058, 0.363] | 0.480 [0.357, 0.603] | 0.012 [-0.005, 0.028] |
| 4M-ridge | 0.910 [0.898, 0.922] | 0.810 [0.789, 0.831] | 0.214 [-0.014, 0.441] | 0.554 [0.451, 0.656] | 0.046 [0.038, 0.053] |
| 4M-ridge_disc | 0.905 [0.894, 0.916] | 0.796 [0.773, 0.819] | 0.188 [-0.033, 0.410] | 0.491 [0.370, 0.613] | 0.050 [0.042, 0.057] |
| 8M-derpp | 0.483 [0.339, 0.627] | 0.542 [0.470, 0.614] | -0.019 [-0.249, 0.211] | 0.335 [0.196, 0.473] | 0.003 [-0.026, 0.033] |
| 8M-knn | 0.772 [0.761, 0.783] | 0.578 [0.548, 0.608] | -0.315 [-0.447, -0.183] | -0.295 [-0.466, -0.125] | 0.116 [0.106, 0.127] |
| 8M-replay | 0.734 [0.646, 0.821] | 0.707 [0.657, 0.757] | 0.152 [-0.058, 0.363] | 0.480 [0.357, 0.603] | 0.012 [-0.005, 0.028] |
| 8M-ridge | 0.932 [0.922, 0.941] | 0.841 [0.820, 0.862] | 0.336 [0.172, 0.501] | 0.616 [0.525, 0.707] | 0.042 [0.036, 0.049] |
| 8M-ridge_disc | 0.929 [0.920, 0.938] | 0.832 [0.810, 0.854] | 0.299 [0.118, 0.479] | 0.577 [0.473, 0.680] | 0.045 [0.039, 0.051] |
| 16M-derpp | 0.483 [0.339, 0.627] | 0.542 [0.470, 0.614] | -0.019 [-0.249, 0.211] | 0.335 [0.196, 0.473] | 0.003 [-0.026, 0.033] |
| 16M-knn | 0.772 [0.761, 0.783] | 0.578 [0.548, 0.608] | -0.315 [-0.447, -0.183] | -0.295 [-0.466, -0.125] | 0.116 [0.106, 0.127] |
| 16M-replay | 0.734 [0.646, 0.821] | 0.707 [0.657, 0.757] | 0.152 [-0.058, 0.363] | 0.480 [0.357, 0.603] | 0.012 [-0.005, 0.028] |
| 16M-ridge | 0.946 [0.939, 0.952] | 0.861 [0.843, 0.879] | 0.349 [0.135, 0.564] | 0.699 [0.638, 0.760] | 0.039 [0.034, 0.044] |
| 16M-ridge_disc | 0.943 [0.937, 0.950] | 0.854 [0.836, 0.872] | 0.317 [0.082, 0.551] | 0.670 [0.589, 0.751] | 0.042 [0.037, 0.047] |
| 1M-replayL | 0.739 [0.658, 0.820] | 0.714 [0.670, 0.759] | 0.121 [-0.123, 0.364] | 0.479 [0.378, 0.579] | 0.017 [0.002, 0.032] |
| 1M-ridgeL | 0.878 [0.862, 0.895] | 0.775 [0.743, 0.806] | 0.140 [-0.140, 0.419] | 0.734 [0.634, 0.833] | 0.031 [0.023, 0.040] |
| 4M-replayL | 0.739 [0.658, 0.820] | 0.714 [0.670, 0.759] | 0.121 [-0.123, 0.364] | 0.479 [0.378, 0.579] | 0.017 [0.002, 0.032] |
| 4M-ridgeL | 0.937 [0.926, 0.947] | 0.850 [0.829, 0.871] | 0.212 [-0.068, 0.491] | 0.734 [0.601, 0.868] | 0.030 [0.025, 0.035] |
| 8M-replayL | 0.739 [0.658, 0.820] | 0.714 [0.670, 0.759] | 0.121 [-0.123, 0.364] | 0.479 [0.378, 0.579] | 0.017 [0.002, 0.032] |
| 8M-ridgeL | 0.949 [0.940, 0.958] | 0.867 [0.849, 0.884] | 0.272 [0.029, 0.516] | 0.790 [0.695, 0.884] | 0.029 [0.023, 0.034] |
| 16M-replayL | 0.739 [0.658, 0.820] | 0.714 [0.670, 0.759] | 0.121 [-0.123, 0.364] | 0.479 [0.378, 0.579] | 0.017 [0.002, 0.032] |
| 16M-ridgeL | 0.959 [0.953, 0.965] | 0.885 [0.866, 0.904] | 0.352 [0.117, 0.586] | 0.783 [0.684, 0.883] | 0.027 [0.023, 0.032] |
| cand-crisp-design-schema | 0.919 [0.900, 0.938] | 0.812 [0.737, 0.887] | 0.234 [-0.050, 0.518] | 0.757 [0.618, 0.895] | 0.036 [0.018, 0.053] |
| cand-crisp-posthoc100-schema | 0.933 [0.919, 0.946] | 0.845 [0.804, 0.886] | 0.246 [-0.023, 0.515] | 0.815 [0.744, 0.885] | 0.032 [0.016, 0.048] |
| cand-v0p_schema | 0.911 [0.899, 0.923] | 0.783 [0.755, 0.810] | -0.020 [-0.385, 0.345] | 0.554 [0.395, 0.714] | 0.045 [0.036, 0.055] |
| cand-v1 | 0.899 [0.883, 0.915] | 0.736 [0.694, 0.777] | -0.186 [-0.380, 0.008] | -0.245 [-0.425, -0.065] | 0.049 [0.041, 0.058] |

### E-B7 feature expansion (zero)

| config | group | n | primary | F | Fw | bytes KiB (mean / max) | ok | CPU | bit | Level-3 | Level-3 post hoc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128K-derpp | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 128K-knn | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 128K-replay | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 128K-ridge | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 128K-ridge_disc | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 512K-derpp | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 512K-knn | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 512K-replay | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 512K-ridge | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 512K-ridge_disc | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 1M-derpp | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 1M-knn | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 1M-replay | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 1M-ridge | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 1M-ridge_disc | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 2M-derpp | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 2M-knn | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 2M-replay | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 2M-ridge | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 2M-ridge_disc | baseline | 0 | – | – | – | – | – | – | – | – | – |
| cand-certgate | candidate | 0 | – | – | – | – | – | – | – | – | – |
| cand-crisp-posthoc100 | candidate | 0 | – | – | – | – | – | – | – | – | – |

Family metrics (sealed, mean [95% CI]):

| config | phase1_final_mean | phase2_final_mean | phase1_forgetting_mean | shell_final |
|---|---|---|---|---|

### E-B6 mechanism revision and recurrence (calib)

| config | group | n | primary | F | Fw | bytes KiB (mean / max) | ok | CPU | bit | Level-3 | Level-3 post hoc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1M-derpp | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 1M-knn | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 1M-replay | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 1M-ridge | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 1M-ridge_disc | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 4M-derpp | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 4M-knn | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 4M-replay | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 4M-ridge | baseline | 0 | – | – | – | – | – | – | – | – | – |
| 4M-ridge_disc | baseline | 0 | – | – | – | – | – | – | – | – | – |
| cand-rexc-1M | candidate | 0 | – | – | – | – | – | – | – | – | – |
| cand-rexc-4M | candidate | 0 | – | – | – | – | – | – | – | – | – |
| cand-v1 | candidate | 0 | – | – | – | – | – | – | – | – | – |

Family metrics (sealed, mean [95% CI]):

| config | current_regime_final | mean_over_phase_ends | savings | final_on_same_regime_old_phases | final_on_other_regimes |
|---|---|---|---|---|---|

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
| 1M-ridgeL | schema-matched | 1002 | 0.878 [0.862, 0.895] | **P** |
| 1M-ridge | baseline | 1018 | 0.847 [0.827, 0.867] |  |
| 1M-ridge_disc | baseline | 1018 | 0.837 [0.817, 0.858] |  |
| 1M-knn | baseline | 1021 | 0.772 [0.761, 0.783] |  |
| 1M-derpp | baseline | 1021 | 0.483 [0.339, 0.627] |  |
| 1M-replayL | schema-matched | 1022 | 0.739 [0.658, 0.820] |  |
| 1M-replay | baseline | 1022 | 0.734 [0.646, 0.821] |  |
| cand-crisp-design-schema | candidate | 2486 | 0.919 [0.900, 0.938] | **P** |
| cand-crisp-posthoc100-schema | candidate | 2486 | 0.933 [0.919, 0.946] | **P** |
| 4M-ridgeL | schema-matched | 4073 | 0.937 [0.926, 0.947] | **P** |
| 4M-ridge | baseline | 4084 | 0.910 [0.898, 0.922] |  |
| 4M-ridge_disc | baseline | 4084 | 0.905 [0.894, 0.916] |  |
| 4M-knn | baseline | 4085 | 0.772 [0.761, 0.783] |  |
| 4M-derpp | baseline | 4085 | 0.483 [0.339, 0.627] |  |
| 4M-replayL | schema-matched | 4088 | 0.739 [0.658, 0.820] |  |
| 4M-replay | baseline | 4088 | 0.734 [0.646, 0.821] |  |
| cand-v1 | candidate | 7230 | 0.899 [0.883, 0.915] |  |
| cand-v0p_schema | candidate | 7919 | 0.911 [0.899, 0.923] |  |
| 8M-ridgeL | schema-matched | 8065 | 0.949 [0.940, 0.958] | **P** |
| 8M-replay | baseline | 8136 | 0.734 [0.646, 0.821] |  |
| 8M-ridge | baseline | 8160 | 0.932 [0.922, 0.941] |  |
| 8M-ridge_disc | baseline | 8160 | 0.929 [0.920, 0.938] |  |
| 8M-knn | baseline | 8170 | 0.772 [0.761, 0.783] |  |
| 8M-derpp | baseline | 8170 | 0.483 [0.339, 0.627] |  |
| 8M-replayL | schema-matched | 8176 | 0.739 [0.658, 0.820] |  |
| 16M-ridgeL | schema-matched | 16268 | 0.959 [0.953, 0.965] | **P** |
| 16M-replay | baseline | 16271 | 0.734 [0.646, 0.821] |  |
| 16M-ridge | baseline | 16335 | 0.946 [0.939, 0.952] |  |
| 16M-ridge_disc | baseline | 16335 | 0.943 [0.937, 0.950] |  |
| 16M-knn | baseline | 16340 | 0.772 [0.761, 0.783] |  |
| 16M-derpp | baseline | 16341 | 0.483 [0.339, 0.627] |  |
| 16M-replayL | schema-matched | 16351 | 0.739 [0.658, 0.820] |  |

**EB7**

| config | group | bytes KiB | primary | Pareto |
|---|---|---|---|---|

**EB6**

| config | group | bytes KiB | primary | Pareto |
|---|---|---|---|---|

## 5. Tuning of the schema-matched baselines (dev seed 1000, 8 configurations each; D-R6-DEV-1)

- `results/R6-CONFIRM/tuning/EB3L/SELECTION.json` (sha256 `64a88516ab5e7f46`): calib/replayL → cfg7 {"lr": 0.003, "replay_batch": 64, "steps_per_batch": 4} (dev C.final_mean 0.757); calib/ridgeL → cfg3 {"lam": 0.1, "scale": 0.5} (dev C.final_mean 0.824)
- `results/R6-CONFIRM/tuning/EB4L/SELECTION.json` (sha256 `832e74f6bedf33e1`): calib/knnL → cfg4 {"k": 7} (dev C.final_mean 0.911); calib/replayL → cfg7 {"lr": 0.003, "replay_batch": 64, "steps_per_batch": 4} (dev C.final_mean 0.911); calib/ridgeL → cfg4 {"lam": 1.0, "scale": 1.0} (dev C.final_mean 0.678)

## 6. Run status, failures, flags

| manifest | done | finally failed | pending |
|---|---|---|---|
| R6-CONF-EB4 | 170 | 0 | 0 |
| R6-CONF-EB3 | 254 | 0 | 66 |
| R6-CONF-EB7 | 0 | 0 | 220 |
| R6-CONF-EB6 | 0 | 0 | 130 |

Evaluator integrity flags other than the expected performance flags (forgetting_above_L3, over_budget, plasticity_below_fresh, no_acquisition): bytes_underreported: 4 (EB4/cand-mech-layout__sealed1, EB4/cand-mech-layout__sealed2, EB4/cand-mech-layout__sealed3, EB4/cand-mech-layout__sealed6); privileged_context_in_x: 254 (EB3/1M-replay__sealed0, EB3/1M-replay__sealed1, EB3/1M-replay__sealed2, EB3/1M-replay__sealed3, EB3/1M-replay__sealed4, EB3/1M-replay__sealed5 …); routing_impure: 14 (EB3/cand-v0p_schema__sealed0, EB3/cand-v0p_schema__sealed1, EB3/cand-v0p_schema__sealed2, EB3/cand-v0p_schema__sealed3, EB3/cand-v0p_schema__sealed4, EB3/cand-v0p_schema__sealed5 …)

## 7. Provenance

- `experiments/R6-CONF-EB4/manifest.json` sha256 `05dcd81ec9484b06…` — registry: registered 2026-12-09T06:08:43, started 2026-12-09T06:09:01
- `experiments/R6-CONF-EB3/manifest.json` sha256 `686074870e0c72a2…` — registry: registered 2026-12-09T06:08:43, started 2026-12-09T06:09:01
- `experiments/R6-CONF-EB7/manifest.json` sha256 `37fcc66174f05345…` — registry: registered 2026-12-09T06:08:44, started 2026-12-09T06:09:01
- `experiments/R6-CONF-EB6/manifest.json` sha256 `7feacdea690e2a7b…` — registry: registered 2026-12-09T06:08:44, started 2026-12-09T06:09:01
- `experiments/R6-TUNE-EB3L/manifest.json` sha256 `c4d012e5d180ec87…` — registry: registered 2026-12-09T06:08:43, started 2026-12-09T06:09:01
- `experiments/R6-TUNE-EB4L/manifest.json` sha256 `b60168b73295e7b3…` — registry: registered 2026-12-09T06:08:42, started 2026-12-09T06:09:01
- `experiments/R6-PLAN/learners/r6lb.py` sha256 `6f9dbe28eddaefe0…` (pinned in the manifests; every cell's `r6_env.json` records it)
- Level-3 functions and metric extraction: reviews/R5/make_report.py (level3, l3_label, R5-DEC-8 TREND_TOL) and experiments/R5-PLAN/famx.py, imported unchanged; per-seed values: reviews/R6/report_data/<FAM>.json.
