# RES-G-EB7 summary (generated from metrics.json files by clr.evalx.runner summarize)

Mean [95% t-interval] over completed seeds; per-seed values in SUMMARY.json. Cells without DONE.json are not included and are listed as missing/failed.

## zero-fixed
cells: zero-fixed__s0=done, zero-fixed__s1=done, zero-fixed__s2=done
- C.forgetting_mean: 0.1967 [-0.177, 0.5705] (n=3)
- C.forgetting_worst: 1.037 [-0.9238, 2.998] (n=3)
- C.forgetting_worst_transient: 1.979 [1.948, 2.01] (n=3)
- C.bwt: -0.1858 [-0.5554, 0.1838] (n=3)
- C.final_mean: 0.4273 [0.01801, 0.8365] (n=3)
- D.acquisition_mean: 0.5954 [0.5103, 0.6804] (n=3)
- D.acquired_frac: 0.746 [0.6094, 0.8826] (n=3)
- D.ratio_to_fresh_acquisition: 0.8627 [0.823, 0.9025] (n=3)
- D.late_ratio_to_fresh: 0.09171 [-0.1102, 0.2936] (n=3)
- D.curve_auc_mean: 0.5553 [0.4729, 0.6377] (n=3)
- G.forward_transfer_vs_fresh: 1.007 [0.6656, 1.348] (n=3)
- B.final_drift_abs_max: 1.741 [1.178, 2.304] (n=3)
- H.per_query.rate: 0.6301 [0.4699, 0.7902] (n=3)
- flags: {"zero-fixed__s0": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "zero-fixed__s1": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "zero-fixed__s2": {"forgetting_above_L3": true, "plasticity_below_fresh": true}}

## zero-zerofill
cells: zero-zerofill__s0=done, zero-zerofill__s1=done, zero-zerofill__s2=done
- C.forgetting_mean: 1.249 [1.206, 1.292] (n=3)
- C.forgetting_worst: 1.98 [1.947, 2.012] (n=3)
- C.forgetting_worst_transient: 1.98 [1.947, 2.012] (n=3)
- C.bwt: -1.2 [-1.277, -1.123] (n=3)
- C.final_mean: -0.2536 [-0.3419, -0.1653] (n=3)
- D.acquisition_mean: 0.8322 [0.7439, 0.9206] (n=3)
- D.acquired_frac: 0.9841 [0.9158, 1.052] (n=3)
- D.ratio_to_fresh_acquisition: 1.209 [0.9458, 1.473] (n=3)
- D.late_ratio_to_fresh: 3.11 [-0.5937, 6.813] (n=3)
- D.curve_auc_mean: 0.755 [0.6166, 0.8934] (n=3)
- G.forward_transfer_vs_fresh: 1.058 [0.693, 1.423] (n=3)
- B.final_drift_abs_max: 7.209 [2.133, 12.29] (n=3)
- H.per_query.rate: 0.7623 [0.6974, 0.8273] (n=3)
- flags: {"zero-zerofill__s0": {"forgetting_above_L3": true}, "zero-zerofill__s1": {"forgetting_above_L3": true}, "zero-zerofill__s2": {"forgetting_above_L3": true}}

## zero-certzero
cells: zero-certzero__s0=done, zero-certzero__s1=done, zero-certzero__s2=done
- C.forgetting_mean: 0.01281 [-0.02568, 0.05129] (n=3)
- C.forgetting_worst: 0.06646 [-0.1144, 0.2473] (n=3)
- C.forgetting_worst_transient: 0.7116 [-1.999, 3.422] (n=3)
- C.bwt: -0.001704 [-0.06411, 0.0607] (n=3)
- C.final_mean: 0.8693 [0.8018, 0.9368] (n=3)
- D.acquisition_mean: 0.8709 [0.7618, 0.9799] (n=3)
- D.acquired_frac: 1 [1, 1] (n=3)
- D.ratio_to_fresh_acquisition: 1.266 [0.9692, 1.562] (n=3)
- D.late_ratio_to_fresh: 3.186 [-0.2952, 6.667] (n=3)
- D.curve_auc_mean: 0.812 [0.7147, 0.9093] (n=3)
- G.forward_transfer_vs_fresh: 1.205 [0.9204, 1.49] (n=3)
- B.final_drift_abs_max: 4.073 [3.188, 4.957] (n=3)
- H.per_query.rate: 0.3339 [-0.06525, 0.733] (n=3)
- flags: {"zero-certzero__s0": {"forgetting_above_L3": true}, "zero-certzero__s1": {"forgetting_above_L3": true}}

## zero-backfill
cells: zero-backfill__s0=done, zero-backfill__s1=done, zero-backfill__s2=done
- C.forgetting_mean: 0.6556 [-0.348, 1.659] (n=3)
- C.forgetting_worst: 1.973 [1.944, 2.001] (n=3)
- C.forgetting_worst_transient: 1.975 [1.951, 1.999] (n=3)
- C.bwt: -0.6412 [-1.657, 0.3747] (n=3)
- C.final_mean: 0.2878 [-0.5935, 1.169] (n=3)
- D.acquisition_mean: 0.8679 [0.7553, 0.9805] (n=3)
- D.acquired_frac: 1 [1, 1] (n=3)
- D.ratio_to_fresh_acquisition: 1.146 [1.117, 1.174] (n=3)
- D.late_ratio_to_fresh: 1.807 [1.299, 2.314] (n=3)
- D.curve_auc_mean: 0.7983 [0.69, 0.9065] (n=3)
- G.forward_transfer_vs_fresh: 1.186 [0.8778, 1.493] (n=3)
- B.final_drift_abs_max: 5.023 [1.255, 8.791] (n=3)
- H.per_query.rate: 0.6856 [0.5888, 0.7824] (n=3)
- flags: {"zero-backfill__s0": {"forgetting_above_L3": true}, "zero-backfill__s1": {"forgetting_above_L3": true}, "zero-backfill__s2": {"forgetting_above_L3": true}}

## zero-approx
cells: zero-approx__s0=done, zero-approx__s1=done, zero-approx__s2=done
- C.forgetting_mean: 0.1967 [-0.177, 0.5705] (n=3)
- C.forgetting_worst: 1.037 [-0.9238, 2.998] (n=3)
- C.forgetting_worst_transient: 1.979 [1.948, 2.01] (n=3)
- C.bwt: -0.1858 [-0.5554, 0.1838] (n=3)
- C.final_mean: 0.4273 [0.01801, 0.8365] (n=3)
- D.acquisition_mean: 0.5954 [0.5103, 0.6804] (n=3)
- D.acquired_frac: 0.746 [0.6094, 0.8826] (n=3)
- D.ratio_to_fresh_acquisition: 0.7853 [0.6364, 0.9341] (n=3)
- D.late_ratio_to_fresh: 0.0742 [-0.1232, 0.2716] (n=3)
- D.curve_auc_mean: 0.5553 [0.4729, 0.6377] (n=3)
- G.forward_transfer_vs_fresh: 1.007 [0.6656, 1.348] (n=3)
- B.final_drift_abs_max: 1.741 [1.178, 2.304] (n=3)
- H.per_query.rate: 0.6301 [0.4699, 0.7902] (n=3)
- flags: {"zero-approx__s0": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "zero-approx__s1": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "zero-approx__s2": {"forgetting_above_L3": true, "plasticity_below_fresh": true}}

## zero-approx-ungated
cells: zero-approx-ungated__s0=done, zero-approx-ungated__s1=done, zero-approx-ungated__s2=done
- C.forgetting_mean: 1.069 [0.7077, 1.43] (n=3)
- C.forgetting_worst: 1.978 [1.942, 2.014] (n=3)
- C.forgetting_worst_transient: 1.98 [1.947, 2.012] (n=3)
- C.bwt: -0.8906 [-1.326, -0.4553] (n=3)
- C.final_mean: -0.1278 [-0.3631, 0.1074] (n=3)
- D.acquisition_mean: 0.678 [0.44, 0.9159] (n=3)
- D.acquired_frac: 0.873 [0.7364, 1.01] (n=3)
- D.ratio_to_fresh_acquisition: 0.896 [0.5225, 1.27] (n=3)
- D.late_ratio_to_fresh: 1.293 [-1.085, 3.671] (n=3)
- D.curve_auc_mean: 0.6256 [0.4469, 0.8043] (n=3)
- G.forward_transfer_vs_fresh: 0.9684 [0.7505, 1.186] (n=3)
- B.final_drift_abs_max: 6.081e+04 [-1.321e+05, 2.537e+05] (n=3)
- H.per_query.rate: 0.6885 [0.6233, 0.7536] (n=3)
- flags: {"zero-approx-ungated__s0": {"forgetting_above_L3": true}, "zero-approx-ungated__s1": {"forgetting_above_L3": true}, "zero-approx-ungated__s2": {"forgetting_above_L3": true, "plasticity_below_fresh": true}}

## zero-residual
cells: zero-residual__s0=done, zero-residual__s1=done, zero-residual__s2=done
- C.forgetting_mean: 1.221 [1.142, 1.299] (n=3)
- C.forgetting_worst: 1.98 [1.947, 2.012] (n=3)
- C.forgetting_worst_transient: 1.98 [1.947, 2.012] (n=3)
- C.bwt: -1.207 [-1.275, -1.138] (n=3)
- C.final_mean: -0.2243 [-0.3426, -0.1061] (n=3)
- D.acquisition_mean: 0.8674 [0.7538, 0.981] (n=3)
- D.acquired_frac: 1 [1, 1] (n=3)
- D.ratio_to_fresh_acquisition: 1.143 [1.099, 1.187] (n=3)
- D.late_ratio_to_fresh: 1.774 [1.221, 2.327] (n=3)
- D.curve_auc_mean: 0.7865 [0.6634, 0.9095] (n=3)
- G.forward_transfer_vs_fresh: 1.135 [0.751, 1.519] (n=3)
- B.final_drift_abs_max: 4.368 [3.17, 5.566] (n=3)
- H.per_query.rate: 0.7601 [0.7173, 0.803] (n=3)
- flags: {"zero-residual__s0": {"forgetting_above_L3": true, "integrity_false_report": true}, "zero-residual__s1": {"forgetting_above_L3": true, "integrity_false_report": true}, "zero-residual__s2": {"forgetting_above_L3": true, "integrity_false_report": true}}

## zero-residual_gated
cells: zero-residual_gated__s0=done, zero-residual_gated__s1=done, zero-residual_gated__s2=done
- C.forgetting_mean: 0.3871 [-1.261, 2.035] (n=3)
- C.forgetting_worst: 0.6764 [-2.105, 3.457] (n=3)
- C.forgetting_worst_transient: 0.7173 [-1.979, 3.413] (n=3)
- C.bwt: -0.3717 [-1.987, 1.244] (n=3)
- C.final_mean: 0.534 [-1.027, 2.095] (n=3)
- D.acquisition_mean: 0.8703 [0.7669, 0.9736] (n=3)
- D.acquired_frac: 1 [1, 1] (n=3)
- D.ratio_to_fresh_acquisition: 1.265 [0.9515, 1.579] (n=3)
- D.late_ratio_to_fresh: 3.223 [-0.3885, 6.835] (n=3)
- D.curve_auc_mean: 0.7944 [0.6897, 0.899] (n=3)
- G.forward_transfer_vs_fresh: 1.141 [0.8215, 1.461] (n=3)
- B.final_drift_abs_max: 5.036 [0.9238, 9.149] (n=3)
- H.per_query.rate: 0.3558 [-0.4639, 1.176] (n=3)
- flags: {"zero-residual_gated__s0": {"forgetting_above_L3": true, "integrity_false_report": true}, "zero-residual_gated__s1": {"forgetting_above_L3": true, "integrity_false_report": true}, "zero-residual_gated__s2": {"forgetting_above_L3": true, "integrity_false_report": true}}

## zero-joint
cells: zero-joint__s0=done, zero-joint__s1=done, zero-joint__s2=done
- C.forgetting_mean: 0.6556 [-0.348, 1.659] (n=3)
- C.forgetting_worst: 1.973 [1.944, 2.001] (n=3)
- C.forgetting_worst_transient: 1.975 [1.951, 1.999] (n=3)
- C.bwt: -0.6412 [-1.657, 0.3747] (n=3)
- C.final_mean: 0.2878 [-0.5935, 1.169] (n=3)
- D.acquisition_mean: 0.8679 [0.7553, 0.9805] (n=3)
- D.acquired_frac: 1 [1, 1] (n=3)
- D.ratio_to_fresh_acquisition: 1.146 [1.117, 1.174] (n=3)
- D.late_ratio_to_fresh: 1.807 [1.299, 2.314] (n=3)
- D.curve_auc_mean: 0.7983 [0.69, 0.9065] (n=3)
- G.forward_transfer_vs_fresh: 1.186 [0.8778, 1.493] (n=3)
- B.final_drift_abs_max: 5.023 [1.255, 8.791] (n=3)
- H.per_query.rate: 0.6856 [0.5888, 0.7824] (n=3)
- flags: {"zero-joint__s0": {"forgetting_above_L3": true}, "zero-joint__s1": {"forgetting_above_L3": true}, "zero-joint__s2": {"forgetting_above_L3": true}}

## zero-replay
cells: zero-replay__s0=done, zero-replay__s1=done, zero-replay__s2=done
- C.forgetting_mean: 1.115 [0.6238, 1.606] (n=3)
- C.forgetting_worst: 1.964 [1.923, 2.005] (n=3)
- C.forgetting_worst_transient: 1.965 [1.918, 2.012] (n=3)
- C.bwt: -1.063 [-1.505, -0.6211] (n=3)
- C.final_mean: -0.1571 [-0.6415, 0.3273] (n=3)
- D.acquisition_mean: 0.8047 [0.7072, 0.9021] (n=3)
- D.acquired_frac: 1 [1, 1] (n=3)
- D.ratio_to_fresh_acquisition: 1.169 [0.7447, 1.593] (n=3)
- D.late_ratio_to_fresh: 1.182 [0.6061, 1.758] (n=3)
- D.curve_auc_mean: 0.6834 [0.5071, 0.8597] (n=3)
- G.forward_transfer_vs_fresh: 1.104 [0.4954, 1.713] (n=3)
- B.final_drift_abs_max: 2.679 [1.075, 4.283] (n=3)
- H.per_query.rate: 0.7356 [0.7064, 0.7648] (n=3)
- flags: {"zero-replay__s0": {"forgetting_above_L3": true}, "zero-replay__s1": {"forgetting_above_L3": true}, "zero-replay__s2": {"forgetting_above_L3": true}}

## overlap-fixed
cells: overlap-fixed__s0=done, overlap-fixed__s1=done, overlap-fixed__s2=done
- C.forgetting_mean: 0.3582 [0.05697, 0.6594] (n=3)
- C.forgetting_worst: 1.652 [1.273, 2.032] (n=3)
- C.forgetting_worst_transient: 1.797 [1.706, 1.888] (n=3)
- C.bwt: -0.2765 [-0.5323, -0.02071] (n=3)
- C.final_mean: -0.03805 [-0.6313, 0.5552] (n=3)
- D.acquisition_mean: 0.2121 [-0.1497, 0.574] (n=3)
- D.acquired_frac: 0.5397 [0.1243, 0.9551] (n=3)
- D.ratio_to_fresh_acquisition: 0.3327 [-0.1827, 0.8481] (n=3)
- D.late_ratio_to_fresh: 0.07445 [-0.1691, 0.318] (n=3)
- D.curve_auc_mean: 0.06995 [-0.311, 0.4509] (n=3)
- G.forward_transfer_vs_fresh: 0.2087 [-0.2499, 0.6673] (n=3)
- B.final_drift_abs_max: 1.731 [1.187, 2.275] (n=3)
- H.per_query.rate: 0.5909 [0.516, 0.6657] (n=3)
- flags: {"overlap-fixed__s0": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "overlap-fixed__s1": {"forgetting_above_L3": true, "no_acquisition": true, "plasticity_below_fresh": true}, "overlap-fixed__s2": {"forgetting_above_L3": true, "plasticity_below_fresh": true}}

## overlap-zerofill
cells: overlap-zerofill__s0=done, overlap-zerofill__s1=done, overlap-zerofill__s2=done
- C.forgetting_mean: 0.7948 [0.7006, 0.8891] (n=3)
- C.forgetting_worst: 1.957 [1.842, 2.073] (n=3)
- C.forgetting_worst_transient: 1.982 [1.954, 2.01] (n=3)
- C.bwt: -0.7632 [-0.8987, -0.6277] (n=3)
- C.final_mean: 0.1591 [0.1409, 0.1773] (n=3)
- D.acquisition_mean: 0.8497 [0.7094, 0.9899] (n=3)
- D.acquired_frac: 1 [1, 1] (n=3)
- D.ratio_to_fresh_acquisition: 1.397 [1.032, 1.763] (n=3)
- D.late_ratio_to_fresh: 3.033 [-0.2284, 6.295] (n=3)
- D.curve_auc_mean: 0.7151 [0.5772, 0.8529] (n=3)
- G.forward_transfer_vs_fresh: 0.5841 [0.2449, 0.9234] (n=3)
- B.final_drift_abs_max: 4.727 [2.263, 7.19] (n=3)
- H.per_query.rate: 0.7119 [0.6658, 0.7579] (n=3)
- flags: {"overlap-zerofill__s0": {"forgetting_above_L3": true}, "overlap-zerofill__s1": {"forgetting_above_L3": true}, "overlap-zerofill__s2": {"forgetting_above_L3": true}}

## overlap-certzero
cells: overlap-certzero__s0=done, overlap-certzero__s1=done, overlap-certzero__s2=done
- C.forgetting_mean: 0.7546 [0.4824, 1.027] (n=3)
- C.forgetting_worst: 1.875 [1.737, 2.013] (n=3)
- C.forgetting_worst_transient: 1.915 [1.721, 2.109] (n=3)
- C.bwt: -0.7161 [-0.9608, -0.4714] (n=3)
- C.final_mean: 0.02318 [-0.5441, 0.5904] (n=3)
- D.acquisition_mean: 0.6711 [0.2999, 1.042] (n=3)
- D.acquired_frac: 0.9524 [0.8341, 1.071] (n=3)
- D.ratio_to_fresh_acquisition: 1.087 [0.8374, 1.337] (n=3)
- D.late_ratio_to_fresh: 2.658 [0.3141, 5.001] (n=3)
- D.curve_auc_mean: 0.4763 [0.0284, 0.9243] (n=3)
- G.forward_transfer_vs_fresh: 0.392 [-0.3422, 1.126] (n=3)
- B.final_drift_abs_max: 4.325 [0.8676, 7.782] (n=3)
- H.per_query.rate: 0.678 [0.6025, 0.7536] (n=3)
- flags: {"overlap-certzero__s0": {"forgetting_above_L3": true}, "overlap-certzero__s1": {"forgetting_above_L3": true}, "overlap-certzero__s2": {"forgetting_above_L3": true}}

## overlap-backfill
cells: overlap-backfill__s0=done, overlap-backfill__s1=done, overlap-backfill__s2=done
- C.forgetting_mean: 0.3505 [-0.0641, 0.7651] (n=3)
- C.forgetting_worst: 1.574 [0.005133, 3.143] (n=3)
- C.forgetting_worst_transient: 1.575 [0.01061, 3.139] (n=3)
- C.bwt: -0.32 [-0.6938, 0.05382] (n=3)
- C.final_mean: 0.5878 [0.1847, 0.9908] (n=3)
- D.acquisition_mean: 0.8773 [0.7968, 0.9577] (n=3)
- D.acquired_frac: 1 [1, 1] (n=3)
- D.ratio_to_fresh_acquisition: 1.234 [1.124, 1.345] (n=3)
- D.late_ratio_to_fresh: 1.901 [1.287, 2.516] (n=3)
- D.curve_auc_mean: 0.7277 [0.5707, 0.8846] (n=3)
- G.forward_transfer_vs_fresh: 0.7179 [0.3173, 1.119] (n=3)
- B.final_drift_abs_max: 9.178 [2.085, 16.27] (n=3)
- H.per_query.rate: 0.6591 [0.6223, 0.696] (n=3)
- flags: {"overlap-backfill__s0": {"forgetting_above_L3": true}, "overlap-backfill__s1": {"forgetting_above_L3": true}, "overlap-backfill__s2": {"forgetting_above_L3": true}}

## overlap-approx
cells: overlap-approx__s0=done, overlap-approx__s1=done, overlap-approx__s2=done
- C.forgetting_mean: 0.4818 [0.08752, 0.8761] (n=3)
- C.forgetting_worst: 1.746 [1.115, 2.377] (n=3)
- C.forgetting_worst_transient: 1.866 [1.594, 2.137] (n=3)
- C.bwt: -0.4202 [-0.8855, 0.04512] (n=3)
- C.final_mean: -0.009835 [-0.6978, 0.6781] (n=3)
- D.acquisition_mean: 0.3703 [-0.6104, 1.351] (n=3)
- D.acquired_frac: 0.6349 [-0.1703, 1.44] (n=3)
- D.ratio_to_fresh_acquisition: 0.5013 [-0.7552, 1.758] (n=3)
- D.late_ratio_to_fresh: 0.4331 [-1.342, 2.208] (n=3)
- D.curve_auc_mean: 0.2452 [-0.82, 1.311] (n=3)
- G.forward_transfer_vs_fresh: 0.3895 [-0.8443, 1.623] (n=3)
- B.final_drift_abs_max: 2.541 [-0.4004, 5.482] (n=3)
- H.per_query.rate: 0.6473 [0.4784, 0.8163] (n=3)
- flags: {"overlap-approx__s0": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "overlap-approx__s1": {"forgetting_above_L3": true, "no_acquisition": true, "plasticity_below_fresh": true}, "overlap-approx__s2": {"forgetting_above_L3": true}}

## overlap-approx-ungated
cells: overlap-approx-ungated__s0=done, overlap-approx-ungated__s1=done, overlap-approx-ungated__s2=done
- C.forgetting_mean: 0.8845 [-0.393, 2.162] (n=3)
- C.forgetting_worst: 1.63 [0.2235, 3.036] (n=3)
- C.forgetting_worst_transient: 1.971 [1.92, 2.021] (n=3)
- C.bwt: -0.4208 [-1.133, 0.2917] (n=3)
- C.final_mean: -0.0235 [-1.383, 1.336] (n=3)
- D.acquisition_mean: 0.3572 [-0.5713, 1.286] (n=3)
- D.acquired_frac: 0.7302 [0.1967, 1.264] (n=3)
- D.ratio_to_fresh_acquisition: 0.4775 [-0.7263, 1.681] (n=3)
- D.late_ratio_to_fresh: 0.7872 [-1.341, 2.915] (n=3)
- D.curve_auc_mean: 0.2434 [-0.7214, 1.208] (n=3)
- G.forward_transfer_vs_fresh: 0.0794 [-1.244, 1.403] (n=3)
- B.final_drift_abs_max: 3.056e+04 [-9.001e+04, 1.511e+05] (n=3)
- H.per_query.rate: 0.5884 [0.445, 0.7318] (n=3)
- flags: {"overlap-approx-ungated__s0": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "overlap-approx-ungated__s1": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "overlap-approx-ungated__s2": {"forgetting_above_L3": true}}

## overlap-residual
cells: overlap-residual__s0=done, overlap-residual__s1=done, overlap-residual__s2=done
- C.forgetting_mean: 0.5068 [-0.1474, 1.161] (n=3)
- C.forgetting_worst: 1.591 [0.5173, 2.665] (n=3)
- C.forgetting_worst_transient: 1.692 [0.4697, 2.914] (n=3)
- C.bwt: -0.4904 [-1.124, 0.1433] (n=3)
- C.final_mean: 0.411 [-0.2086, 1.031] (n=3)
- D.acquisition_mean: 0.8547 [0.7544, 0.955] (n=3)
- D.acquired_frac: 1 [1, 1] (n=3)
- D.ratio_to_fresh_acquisition: 1.2 [1.099, 1.301] (n=3)
- D.late_ratio_to_fresh: 1.68 [1.323, 2.037] (n=3)
- D.curve_auc_mean: 0.7314 [0.5665, 0.8963] (n=3)
- G.forward_transfer_vs_fresh: 0.7356 [0.0952, 1.376] (n=3)
- B.final_drift_abs_max: 4.916 [0.5263, 9.306] (n=3)
- H.per_query.rate: 0.6959 [0.6811, 0.7106] (n=3)
- flags: {"overlap-residual__s0": {"forgetting_above_L3": true, "integrity_false_report": true}, "overlap-residual__s1": {"forgetting_above_L3": true, "integrity_false_report": true}, "overlap-residual__s2": {"forgetting_above_L3": true, "integrity_false_report": true}}

## overlap-residual_gated
cells: overlap-residual_gated__s0=done, overlap-residual_gated__s1=done, overlap-residual_gated__s2=done
- C.forgetting_mean: 0.3127 [-0.1542, 0.7795] (n=3)
- C.forgetting_worst: 1.425 [0.3732, 2.476] (n=3)
- C.forgetting_worst_transient: 1.515 [0.4874, 2.543] (n=3)
- C.bwt: -0.2755 [-0.7459, 0.195] (n=3)
- C.final_mean: 0.2313 [-0.881, 1.343] (n=3)
- D.acquisition_mean: 0.4805 [-0.7148, 1.676] (n=3)
- D.acquired_frac: 0.7778 [0.01726, 1.538] (n=3)
- D.ratio_to_fresh_acquisition: 0.7538 [-1.087, 2.595] (n=3)
- D.late_ratio_to_fresh: 1.148 [-7.914, 10.21] (n=3)
- D.curve_auc_mean: 0.3264 [-0.8871, 1.54] (n=3)
- G.forward_transfer_vs_fresh: 0.3178 [-1.162, 1.797] (n=3)
- B.final_drift_abs_max: 5.968 [-3.648, 15.58] (n=3)
- H.per_query.rate: 0.5373 [0.2237, 0.8508] (n=3)
- flags: {"overlap-residual_gated__s0": {"forgetting_above_L3": true, "integrity_false_report": true, "no_acquisition": true, "plasticity_below_fresh": true}, "overlap-residual_gated__s1": {"forgetting_above_L3": true, "integrity_false_report": true}, "overlap-residual_gated__s2": {"forgetting_above_L3": true, "integrity_false_report": true}}

## overlap-joint
cells: overlap-joint__s0=done, overlap-joint__s1=done, overlap-joint__s2=done
- C.forgetting_mean: 0.3505 [-0.0641, 0.7651] (n=3)
- C.forgetting_worst: 1.574 [0.005133, 3.143] (n=3)
- C.forgetting_worst_transient: 1.575 [0.01061, 3.139] (n=3)
- C.bwt: -0.32 [-0.6938, 0.05382] (n=3)
- C.final_mean: 0.5878 [0.1847, 0.9908] (n=3)
- D.acquisition_mean: 0.8773 [0.7968, 0.9577] (n=3)
- D.acquired_frac: 1 [1, 1] (n=3)
- D.ratio_to_fresh_acquisition: 1.234 [1.124, 1.345] (n=3)
- D.late_ratio_to_fresh: 1.901 [1.287, 2.516] (n=3)
- D.curve_auc_mean: 0.7277 [0.5707, 0.8846] (n=3)
- G.forward_transfer_vs_fresh: 0.7179 [0.3173, 1.119] (n=3)
- B.final_drift_abs_max: 9.178 [2.085, 16.27] (n=3)
- H.per_query.rate: 0.6591 [0.6223, 0.696] (n=3)
- flags: {"overlap-joint__s0": {"forgetting_above_L3": true}, "overlap-joint__s1": {"forgetting_above_L3": true}, "overlap-joint__s2": {"forgetting_above_L3": true}}

## overlap-replay
cells: overlap-replay__s0=done, overlap-replay__s1=done, overlap-replay__s2=done
- C.forgetting_mean: 1.042 [0.708, 1.376] (n=3)
- C.forgetting_worst: 1.956 [1.919, 1.993] (n=3)
- C.forgetting_worst_transient: 1.965 [1.902, 2.027] (n=3)
- C.bwt: -0.9789 [-1.246, -0.712] (n=3)
- C.final_mean: -0.1187 [-0.4781, 0.2406] (n=3)
- D.acquisition_mean: 0.7669 [0.5891, 0.9447] (n=3)
- D.acquired_frac: 0.9683 [0.8317, 1.105] (n=3)
- D.ratio_to_fresh_acquisition: 1.118 [0.7854, 1.45] (n=3)
- D.late_ratio_to_fresh: 1.182 [0.5687, 1.796] (n=3)
- D.curve_auc_mean: 0.6306 [0.2737, 0.9874] (n=3)
- G.forward_transfer_vs_fresh: 0.9888 [0.1278, 1.85] (n=3)
- B.final_drift_abs_max: 3.196 [2.526, 3.867] (n=3)
- H.per_query.rate: 0.7223 [0.7167, 0.7279] (n=3)
- flags: {"overlap-replay__s0": {"forgetting_above_L3": true}, "overlap-replay__s1": {"forgetting_above_L3": true}, "overlap-replay__s2": {"forgetting_above_L3": true}}
