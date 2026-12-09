# R5-SCREEN-EB7 summary (generated from metrics.json files by clr.evalx.runner summarize)

Mean [95% t-interval] over completed seeds; per-seed values in SUMMARY.json. Cells without DONE.json are not included and are listed as missing/failed.

## zero-replay
cells: zero-replay__sealed0=done, zero-replay__sealed1=done, zero-replay__sealed2=done, zero-replay__sealed3=done, zero-replay__sealed4=done
- C.forgetting_mean: 1.069 [0.7738, 1.364] (n=5)
- C.forgetting_worst: 1.954 [1.913, 1.995] (n=5)
- C.forgetting_worst_transient: 1.955 [1.913, 1.997] (n=5)
- C.bwt: -0.985 [-1.266, -0.704] (n=5)
- C.final_mean: -0.07864 [-0.3925, 0.2352] (n=5)
- D.acquisition_mean: 0.8125 [0.6379, 0.9872] (n=5)
- D.acquired_frac: 0.9905 [0.964, 1.017] (n=5)
- D.ratio_to_fresh_acquisition: 1.342 [0.7203, 1.964] (n=5)
- D.late_ratio_to_fresh: 1.109 [1.043, 1.175] (n=5)
- D.curve_auc_mean: 0.6777 [0.4752, 0.8801] (n=5)
- G.forward_transfer_vs_fresh: 1.117 [0.8434, 1.391] (n=5)
- B.final_drift_abs_max: 3.069 [1.886, 4.251] (n=5)
- H.per_query.rate: 0.6739 [0.619, 0.7289] (n=5)
- M.max_state_bytes: 1.042e+06 [1.042e+06, 1.042e+06] (n=5)
- M.cpu_train_s: 1.648 [1.46, 1.836] (n=5)
- M.cpu_total_s: 14.25 [12.36, 16.13] (n=5)
- flags: {"zero-replay__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "zero-replay__sealed1": {"forgetting_above_L3": true}, "zero-replay__sealed2": {"forgetting_above_L3": true, "train_eval_overlap": true}, "zero-replay__sealed3": {"forgetting_above_L3": true}, "zero-replay__sealed4": {"forgetting_above_L3": true}}

## zero-derpp
cells: zero-derpp__sealed0=done, zero-derpp__sealed1=done, zero-derpp__sealed2=done, zero-derpp__sealed3=done, zero-derpp__sealed4=done
- C.forgetting_mean: 1.174 [1.03, 1.317] (n=5)
- C.forgetting_worst: 1.927 [1.855, 1.998] (n=5)
- C.forgetting_worst_transient: 1.927 [1.855, 1.998] (n=5)
- C.bwt: -1.108 [-1.302, -0.9134] (n=5)
- C.final_mean: -0.223 [-0.2639, -0.1821] (n=5)
- D.acquisition_mean: 0.7794 [0.5762, 0.9826] (n=5)
- D.acquired_frac: 0.9714 [0.8921, 1.051] (n=5)
- D.ratio_to_fresh_acquisition: 1.315 [0.7293, 1.9] (n=5)
- D.late_ratio_to_fresh: 1.144 [1.061, 1.226] (n=5)
- D.curve_auc_mean: 0.6393 [0.3448, 0.9338] (n=5)
- G.forward_transfer_vs_fresh: 1.046 [0.7193, 1.373] (n=5)
- B.final_drift_abs_max: 2.374 [1.429, 3.319] (n=5)
- H.per_query.rate: 0.7436 [0.7397, 0.7475] (n=5)
- M.max_state_bytes: 1.045e+06 [1.045e+06, 1.045e+06] (n=5)
- M.cpu_train_s: 2.099 [1.71, 2.488] (n=5)
- M.cpu_total_s: 13.68 [11.09, 16.27] (n=5)
- flags: {"zero-derpp__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "zero-derpp__sealed1": {"forgetting_above_L3": true}, "zero-derpp__sealed2": {"forgetting_above_L3": true, "train_eval_overlap": true}, "zero-derpp__sealed3": {"forgetting_above_L3": true}, "zero-derpp__sealed4": {"forgetting_above_L3": true}}

## zero-ridge
cells: zero-ridge__sealed0=done, zero-ridge__sealed1=done, zero-ridge__sealed2=done, zero-ridge__sealed3=done, zero-ridge__sealed4=done
- C.forgetting_mean: 0.9397 [0.5799, 1.3] (n=5)
- C.forgetting_worst: 1.968 [1.947, 1.989] (n=5)
- C.forgetting_worst_transient: 1.968 [1.947, 1.989] (n=5)
- C.bwt: -0.9345 [-1.293, -0.5758] (n=5)
- C.final_mean: 0.06686 [-0.3026, 0.4363] (n=5)
- D.acquisition_mean: 0.9124 [0.8503, 0.9744] (n=5)
- D.acquired_frac: 1 [1, 1] (n=5)
- D.ratio_to_fresh_acquisition: 1.047 [1.004, 1.09] (n=5)
- D.late_ratio_to_fresh: 1.18 [0.9951, 1.366] (n=5)
- D.curve_auc_mean: 0.8729 [0.8034, 0.9424] (n=5)
- G.forward_transfer_vs_fresh: 1.233 [1.105, 1.361] (n=5)
- B.final_drift_abs_max: 1.767 [0.1828, 3.351] (n=5)
- H.per_query.rate: 0.6507 [0.5887, 0.7128] (n=5)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=5)
- M.cpu_train_s: 0.2072 [0.179, 0.2355] (n=5)
- M.cpu_total_s: 7.548 [7.146, 7.95] (n=5)
- flags: {"zero-ridge__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "zero-ridge__sealed1": {"forgetting_above_L3": true}, "zero-ridge__sealed2": {"forgetting_above_L3": true, "train_eval_overlap": true}, "zero-ridge__sealed3": {"forgetting_above_L3": true}, "zero-ridge__sealed4": {"forgetting_above_L3": true}}

## zero-ridge_disc
cells: zero-ridge_disc__sealed0=done, zero-ridge_disc__sealed1=done, zero-ridge_disc__sealed2=done, zero-ridge_disc__sealed3=done, zero-ridge_disc__sealed4=done
- C.forgetting_mean: 1.117 [0.9349, 1.298] (n=5)
- C.forgetting_worst: 1.972 [1.948, 1.995] (n=5)
- C.forgetting_worst_transient: 1.972 [1.948, 1.995] (n=5)
- C.bwt: -1.113 [-1.293, -0.9322] (n=5)
- C.final_mean: -0.09394 [-0.2968, 0.1089] (n=5)
- D.acquisition_mean: 0.9129 [0.8505, 0.9754] (n=5)
- D.acquired_frac: 1 [1, 1] (n=5)
- D.ratio_to_fresh_acquisition: 1.047 [1.008, 1.087] (n=5)
- D.late_ratio_to_fresh: 1.177 [1.008, 1.346] (n=5)
- D.curve_auc_mean: 0.8742 [0.804, 0.9444] (n=5)
- G.forward_transfer_vs_fresh: 1.233 [1.102, 1.364] (n=5)
- B.final_drift_abs_max: 1.743 [0.5074, 2.979] (n=5)
- H.per_query.rate: 0.7049 [0.6664, 0.7433] (n=5)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=5)
- M.cpu_train_s: 0.1763 [0.1294, 0.2232] (n=5)
- M.cpu_total_s: 6.866 [5.005, 8.727] (n=5)
- flags: {"zero-ridge_disc__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "zero-ridge_disc__sealed1": {"forgetting_above_L3": true}, "zero-ridge_disc__sealed2": {"forgetting_above_L3": true, "train_eval_overlap": true}, "zero-ridge_disc__sealed3": {"forgetting_above_L3": true}, "zero-ridge_disc__sealed4": {"forgetting_above_L3": true}}

## zero-knn
cells: zero-knn__sealed0=done, zero-knn__sealed1=done, zero-knn__sealed2=done, zero-knn__sealed3=done, zero-knn__sealed4=done
- C.forgetting_mean: 0.0005057 [-0.0001035, 0.001115] (n=5)
- C.forgetting_worst: 0.004438 [0.00117, 0.007705] (n=5)
- C.forgetting_worst_transient: 0.005895 [0.001705, 0.01009] (n=5)
- C.bwt: 0.01845 [0.01368, 0.02323] (n=5)
- C.final_mean: 0.8981 [0.8508, 0.9454] (n=5)
- D.acquisition_mean: 0.8814 [0.8314, 0.9314] (n=5)
- D.acquired_frac: 1 [1, 1] (n=5)
- D.ratio_to_fresh_acquisition: 1.091 [1.067, 1.115] (n=5)
- D.late_ratio_to_fresh: 1.303 [1.178, 1.428] (n=5)
- D.curve_auc_mean: 0.7665 [0.7138, 0.8193] (n=5)
- G.forward_transfer_vs_fresh: 0.8348 [0.699, 0.9706] (n=5)
- B.final_drift_abs_max: 2.776 [1.915, 3.637] (n=5)
- H.per_query.rate: 0.1174 [0.09571, 0.1392] (n=5)
- M.max_state_bytes: 1.042e+06 [1.042e+06, 1.042e+06] (n=5)
- M.cpu_train_s: 0.02355 [0.01981, 0.02729] (n=5)
- M.cpu_total_s: 7.88 [6.765, 8.995] (n=5)
- flags: {"zero-knn__sealed0": {"train_eval_overlap": true}, "zero-knn__sealed2": {"train_eval_overlap": true}}

## zero-fresh
cells: zero-fresh__sealed0=done, zero-fresh__sealed1=done, zero-fresh__sealed2=done, zero-fresh__sealed3=done, zero-fresh__sealed4=done
- C.forgetting_mean: 0.1896 [0.1258, 0.2533] (n=5)
- C.forgetting_worst: 1.166 [0.8878, 1.445] (n=5)
- C.forgetting_worst_transient: 1.288 [1.074, 1.503] (n=5)
- C.bwt: -0.02566 [-0.109, 0.05765] (n=5)
- C.final_mean: -0.758 [-0.8423, -0.6737] (n=5)
- D.acquisition_mean: -0.7348 [-0.7961, -0.6734] (n=5)
- D.acquired_frac: 0.05714 [-0.007627, 0.1219] (n=5)
- D.curve_auc_mean: 0.05897 [-0.1719, 0.2898] (n=5)
- B.final_drift_abs_max: 7.248 [4.901, 9.595] (n=5)
- H.per_query.rate: 0.4965 [0.3804, 0.6126] (n=5)
- M.max_state_bytes: 7.464e+04 [7.464e+04, 7.464e+04] (n=5)
- M.cpu_train_s: 1.052 [0.8085, 1.296] (n=5)
- M.cpu_total_s: 12.65 [9.561, 15.74] (n=5)
- flags: {"zero-fresh__sealed0": {"forgetting_above_L3": true, "no_acquisition": true, "train_eval_overlap": true}, "zero-fresh__sealed1": {"forgetting_above_L3": true, "no_acquisition": true}, "zero-fresh__sealed2": {"forgetting_above_L3": true, "no_acquisition": true, "train_eval_overlap": true}, "zero-fresh__sealed3": {"forgetting_above_L3": true, "no_acquisition": true}, "zero-fresh__sealed4": {"forgetting_above_L3": true, "no_acquisition": true}}

## zero-joint
cells: zero-joint__sealed0=done, zero-joint__sealed1=done, zero-joint__sealed2=done, zero-joint__sealed3=done, zero-joint__sealed4=done
- C.forgetting_mean: 0.919 [0.5904, 1.248] (n=5)
- C.forgetting_worst: 1.94 [1.893, 1.987] (n=5)
- C.forgetting_worst_transient: 1.948 [1.897, 1.998] (n=5)
- C.bwt: -0.823 [-1.11, -0.5362] (n=5)
- C.final_mean: 0.04577 [-0.317, 0.4085] (n=5)
- D.acquisition_mean: 0.7904 [0.593, 0.9877] (n=5)
- D.acquired_frac: 0.981 [0.9281, 1.034] (n=5)
- D.curve_auc_mean: 0.4605 [0.1504, 0.7705] (n=5)
- B.final_drift_abs_max: 3.085 [1.439, 4.731] (n=5)
- H.per_query.rate: 0.6538 [0.5835, 0.7241] (n=5)
- M.max_state_bytes: 2.769e+05 [2.769e+05, 2.769e+05] (n=5)
- M.cpu_train_s: 12.62 [9.206, 16.04] (n=5)
- M.cpu_total_s: 24.38 [18.06, 30.7] (n=5)
- flags: {"zero-joint__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "zero-joint__sealed1": {"forgetting_above_L3": true}, "zero-joint__sealed2": {"forgetting_above_L3": true, "train_eval_overlap": true}, "zero-joint__sealed3": {"forgetting_above_L3": true}, "zero-joint__sealed4": {"forgetting_above_L3": true}}

## zero-rex0
cells: zero-rex0__sealed0=done, zero-rex0__sealed1=done, zero-rex0__sealed2=done, zero-rex0__sealed3=done, zero-rex0__sealed4=done
- C.forgetting_mean: 1.09 [0.8613, 1.318] (n=5)
- C.forgetting_worst: 1.972 [1.949, 1.995] (n=5)
- C.forgetting_worst_transient: 1.973 [1.95, 1.997] (n=5)
- C.bwt: -1.078 [-1.308, -0.8486] (n=5)
- C.final_mean: -0.0761 [-0.3267, 0.1745] (n=5)
- D.acquisition_mean: 0.8997 [0.8368, 0.9625] (n=5)
- D.acquired_frac: 1 [1, 1] (n=5)
- D.ratio_to_fresh_acquisition: 1.06 [1.014, 1.106] (n=5)
- D.late_ratio_to_fresh: 1.263 [1.058, 1.469] (n=5)
- D.curve_auc_mean: 0.8651 [0.8011, 0.929] (n=5)
- G.forward_transfer_vs_fresh: 1.285 [1.211, 1.359] (n=5)
- B.final_drift_abs_max: 2.581 [0.8095, 4.353] (n=5)
- H.per_query.rate: 0.6854 [0.6402, 0.7305] (n=5)
- M.max_state_bytes: 1.014e+06 [1.014e+06, 1.014e+06] (n=5)
- M.cpu_train_s: 1.476 [1.219, 1.733] (n=5)
- M.cpu_total_s: 14.75 [12, 17.5] (n=5)
- flags: {"zero-rex0__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "zero-rex0__sealed1": {"forgetting_above_L3": true}, "zero-rex0__sealed2": {"forgetting_above_L3": true, "train_eval_overlap": true}, "zero-rex0__sealed3": {"forgetting_above_L3": true}, "zero-rex0__sealed4": {"forgetting_above_L3": true}}

## zero-rexc
cells: zero-rexc__sealed0=done, zero-rexc__sealed1=done, zero-rexc__sealed2=done, zero-rexc__sealed3=done, zero-rexc__sealed4=done
- C.forgetting_mean: 1.09 [0.8613, 1.318] (n=5)
- C.forgetting_worst: 1.972 [1.949, 1.995] (n=5)
- C.forgetting_worst_transient: 1.973 [1.95, 1.997] (n=5)
- C.bwt: -1.078 [-1.308, -0.8486] (n=5)
- C.final_mean: -0.0761 [-0.3267, 0.1745] (n=5)
- D.acquisition_mean: 0.8997 [0.8368, 0.9625] (n=5)
- D.acquired_frac: 1 [1, 1] (n=5)
- D.ratio_to_fresh_acquisition: 1.06 [1.014, 1.106] (n=5)
- D.late_ratio_to_fresh: 1.263 [1.058, 1.469] (n=5)
- D.curve_auc_mean: 0.8651 [0.8011, 0.929] (n=5)
- G.forward_transfer_vs_fresh: 1.285 [1.211, 1.359] (n=5)
- B.final_drift_abs_max: 2.581 [0.8095, 4.353] (n=5)
- H.per_query.rate: 0.6854 [0.6402, 0.7305] (n=5)
- M.max_state_bytes: 5.008e+05 [5.006e+05, 5.01e+05] (n=5)
- M.cpu_train_s: 2.317 [1.665, 2.968] (n=5)
- M.cpu_total_s: 15.58 [13.75, 17.41] (n=5)
- flags: {"zero-rexc__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "zero-rexc__sealed1": {"forgetting_above_L3": true}, "zero-rexc__sealed2": {"forgetting_above_L3": true, "train_eval_overlap": true}, "zero-rexc__sealed3": {"forgetting_above_L3": true}, "zero-rexc__sealed4": {"forgetting_above_L3": true}}

## zero-v0p
cells: zero-v0p__sealed0=done, zero-v0p__sealed1=done, zero-v0p__sealed2=done, zero-v0p__sealed3=done, zero-v0p__sealed4=done
- C.forgetting_mean: 1.027 [0.6942, 1.359] (n=5)
- C.forgetting_worst: 1.973 [1.95, 1.995] (n=5)
- C.forgetting_worst_transient: 1.973 [1.95, 1.995] (n=5)
- C.bwt: -1.022 [-1.351, -0.6925] (n=5)
- C.final_mean: -0.007872 [-0.3435, 0.3277] (n=5)
- D.acquisition_mean: 0.9167 [0.8577, 0.9757] (n=5)
- D.acquired_frac: 1 [1, 1] (n=5)
- D.ratio_to_fresh_acquisition: 1.047 [1.014, 1.081] (n=5)
- D.late_ratio_to_fresh: 1.17 [1.043, 1.297] (n=5)
- D.curve_auc_mean: 0.8699 [0.804, 0.9358] (n=5)
- G.forward_transfer_vs_fresh: 1.271 [1.157, 1.384] (n=5)
- B.final_drift_abs_max: 2.507 [1.247, 3.767] (n=5)
- H.per_query.rate: 0.7091 [0.6617, 0.7566] (n=5)
- M.max_state_bytes: 5.764e+05 [5.764e+05, 5.764e+05] (n=5)
- M.cpu_train_s: 1.117 [0.8253, 1.408] (n=5)
- M.cpu_total_s: 11.75 [9.366, 14.14] (n=5)
- flags: {"zero-v0p__sealed0": {"forgetting_above_L3": true, "routing_impure": true, "train_eval_overlap": true}, "zero-v0p__sealed1": {"forgetting_above_L3": true, "routing_impure": true}, "zero-v0p__sealed2": {"forgetting_above_L3": true, "routing_impure": true, "train_eval_overlap": true}, "zero-v0p__sealed3": {"forgetting_above_L3": true, "routing_impure": true}, "zero-v0p__sealed4": {"forgetting_above_L3": true, "routing_impure": true}}

## zero-v1
cells: zero-v1__sealed0=done, zero-v1__sealed1=done, zero-v1__sealed2=done, zero-v1__sealed3=done, zero-v1__sealed4=done
- C.forgetting_mean: 0.6968 [0.3844, 1.009] (n=5)
- C.forgetting_worst: 1.967 [1.942, 1.993] (n=5)
- C.forgetting_worst_transient: 1.97 [1.944, 1.996] (n=5)
- C.bwt: -0.6611 [-0.9659, -0.3564] (n=5)
- C.final_mean: 0.2131 [-0.1407, 0.5669] (n=5)
- D.acquisition_mean: 0.8113 [0.6763, 0.9462] (n=5)
- D.acquired_frac: 0.981 [0.9281, 1.034] (n=5)
- D.ratio_to_fresh_acquisition: 0.9375 [0.8659, 1.009] (n=5)
- D.late_ratio_to_fresh: 0.8945 [0.7637, 1.025] (n=5)
- D.curve_auc_mean: 0.7397 [0.5971, 0.8822] (n=5)
- G.forward_transfer_vs_fresh: 0.9795 [0.6489, 1.31] (n=5)
- B.final_drift_abs_max: 6.517 [3.779, 9.256] (n=5)
- H.per_query.rate: 0.5572 [0.4339, 0.6805] (n=5)
- M.max_state_bytes: 3.03e+07 [2.744e+07, 3.316e+07] (n=5)
- M.cpu_train_s: 39.07 [29.29, 48.85] (n=5)
- M.cpu_total_s: 65.41 [49.53, 81.28] (n=5)
- flags: {"zero-v1__sealed0": {"batch_dependence": true, "forgetting_above_L3": true, "over_budget": true, "routing_impure": true, "train_eval_overlap": true}, "zero-v1__sealed1": {"batch_dependence": true, "forgetting_above_L3": true, "over_budget": true, "routing_impure": true}, "zero-v1__sealed2": {"batch_dependence": true, "forgetting_above_L3": true, "over_budget": true, "plasticity_below_fresh": true, "routing_impure": true, "train_eval_overlap": true}, "zero-v1__sealed3": {"batch_dependence": true, "forgetting_above_L3": true, "over_budget": true, "plasticity_below_fresh": true, "routing_impure": true}, "zero-v1__sealed4": {"forgetting_above_L3": true, "over_budget": true, "routing_impure": true}}

## zero-v1-routoff
cells: zero-v1-routoff__sealed0=done, zero-v1-routoff__sealed1=done, zero-v1-routoff__sealed2=done, zero-v1-routoff__sealed3=done, zero-v1-routoff__sealed4=done
- C.forgetting_mean: 0.6968 [0.3844, 1.009] (n=5)
- C.forgetting_worst: 1.967 [1.942, 1.993] (n=5)
- C.forgetting_worst_transient: 1.97 [1.944, 1.996] (n=5)
- C.bwt: -0.6611 [-0.9659, -0.3564] (n=5)
- C.final_mean: 0.2131 [-0.1407, 0.5669] (n=5)
- D.acquisition_mean: 0.8113 [0.6763, 0.9462] (n=5)
- D.acquired_frac: 0.981 [0.9281, 1.034] (n=5)
- D.ratio_to_fresh_acquisition: 0.9375 [0.866, 1.009] (n=5)
- D.late_ratio_to_fresh: 0.8945 [0.7637, 1.025] (n=5)
- D.curve_auc_mean: 0.7397 [0.5971, 0.8822] (n=5)
- G.forward_transfer_vs_fresh: 0.9795 [0.6489, 1.31] (n=5)
- B.final_drift_abs_max: 6.517 [3.779, 9.256] (n=5)
- H.per_query.rate: 0.5572 [0.4339, 0.6805] (n=5)
- M.max_state_bytes: 3.03e+07 [2.744e+07, 3.316e+07] (n=5)
- M.cpu_train_s: 36.31 [29.53, 43.1] (n=5)
- M.cpu_total_s: 60.92 [50.75, 71.09] (n=5)
- flags: {"zero-v1-routoff__sealed0": {"batch_dependence": true, "forgetting_above_L3": true, "over_budget": true, "routing_impure": true, "train_eval_overlap": true}, "zero-v1-routoff__sealed1": {"batch_dependence": true, "forgetting_above_L3": true, "over_budget": true, "routing_impure": true}, "zero-v1-routoff__sealed2": {"batch_dependence": true, "forgetting_above_L3": true, "over_budget": true, "plasticity_below_fresh": true, "routing_impure": true, "train_eval_overlap": true}, "zero-v1-routoff__sealed3": {"batch_dependence": true, "forgetting_above_L3": true, "over_budget": true, "plasticity_below_fresh": true, "routing_impure": true}, "zero-v1-routoff__sealed4": {"forgetting_above_L3": true, "over_budget": true, "routing_impure": true}}

## overlap-replay
cells: overlap-replay__sealed0=done, overlap-replay__sealed1=done, overlap-replay__sealed2=done, overlap-replay__sealed3=done, overlap-replay__sealed4=done
- C.forgetting_mean: 0.9753 [0.774, 1.177] (n=5)
- C.forgetting_worst: 1.957 [1.941, 1.973] (n=5)
- C.forgetting_worst_transient: 1.963 [1.948, 1.978] (n=5)
- C.bwt: -0.9071 [-1.1, -0.7144] (n=5)
- C.final_mean: 0.009256 [-0.1922, 0.2107] (n=5)
- D.acquisition_mean: 0.83 [0.7369, 0.9231] (n=5)
- D.acquired_frac: 1 [1, 1] (n=5)
- D.ratio_to_fresh_acquisition: 1.228 [0.9068, 1.55] (n=5)
- D.late_ratio_to_fresh: 1.123 [1.055, 1.191] (n=5)
- D.curve_auc_mean: 0.6704 [0.5151, 0.8257] (n=5)
- G.forward_transfer_vs_fresh: 1.006 [0.8553, 1.156] (n=5)
- B.final_drift_abs_max: 2.902 [1.752, 4.053] (n=5)
- H.per_query.rate: 0.6407 [0.5824, 0.699] (n=5)
- M.max_state_bytes: 1.042e+06 [1.042e+06, 1.042e+06] (n=5)
- M.cpu_train_s: 1.45 [1.104, 1.796] (n=5)
- M.cpu_total_s: 12.98 [9.772, 16.18] (n=5)
- flags: {"overlap-replay__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "overlap-replay__sealed1": {"forgetting_above_L3": true}, "overlap-replay__sealed2": {"forgetting_above_L3": true, "train_eval_overlap": true}, "overlap-replay__sealed3": {"forgetting_above_L3": true}, "overlap-replay__sealed4": {"forgetting_above_L3": true}}

## overlap-derpp
cells: overlap-derpp__sealed0=done, overlap-derpp__sealed1=done, overlap-derpp__sealed2=done, overlap-derpp__sealed3=done, overlap-derpp__sealed4=done
- C.forgetting_mean: 1.168 [1.09, 1.246] (n=5)
- C.forgetting_worst: 1.944 [1.912, 1.975] (n=5)
- C.forgetting_worst_transient: 1.944 [1.912, 1.975] (n=5)
- C.bwt: -1.08 [-1.248, -0.9113] (n=5)
- C.final_mean: -0.2163 [-0.2593, -0.1732] (n=5)
- D.acquisition_mean: 0.7608 [0.5729, 0.9486] (n=5)
- D.acquired_frac: 0.9619 [0.8561, 1.068] (n=5)
- D.ratio_to_fresh_acquisition: 1.142 [1.062, 1.223] (n=5)
- D.late_ratio_to_fresh: 1.142 [1.062, 1.222] (n=5)
- D.curve_auc_mean: 0.6097 [0.3934, 0.826] (n=5)
- G.forward_transfer_vs_fresh: 0.9131 [0.7565, 1.07] (n=5)
- B.final_drift_abs_max: 2.599 [1.573, 3.625] (n=5)
- H.per_query.rate: 0.7414 [0.7177, 0.7652] (n=5)
- M.max_state_bytes: 1.045e+06 [1.045e+06, 1.045e+06] (n=5)
- M.cpu_train_s: 1.991 [1.566, 2.416] (n=5)
- M.cpu_total_s: 12.56 [10.29, 14.84] (n=5)
- flags: {"overlap-derpp__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "overlap-derpp__sealed1": {"forgetting_above_L3": true}, "overlap-derpp__sealed2": {"forgetting_above_L3": true, "train_eval_overlap": true}, "overlap-derpp__sealed3": {"forgetting_above_L3": true}, "overlap-derpp__sealed4": {"forgetting_above_L3": true}}

## overlap-ridge
cells: overlap-ridge__sealed0=done, overlap-ridge__sealed1=done, overlap-ridge__sealed2=done, overlap-ridge__sealed3=done, overlap-ridge__sealed4=done
- C.forgetting_mean: 0.7965 [0.6183, 0.9748] (n=5)
- C.forgetting_worst: 1.942 [1.903, 1.982] (n=5)
- C.forgetting_worst_transient: 1.942 [1.903, 1.982] (n=5)
- C.bwt: -0.7868 [-0.9618, -0.6118] (n=5)
- C.final_mean: 0.1782 [0.004579, 0.3519] (n=5)
- D.acquisition_mean: 0.8901 [0.837, 0.9432] (n=5)
- D.acquired_frac: 1 [1, 1] (n=5)
- D.ratio_to_fresh_acquisition: 1.045 [1, 1.09] (n=5)
- D.late_ratio_to_fresh: 1.18 [0.9951, 1.365] (n=5)
- D.curve_auc_mean: 0.8065 [0.7265, 0.8866] (n=5)
- G.forward_transfer_vs_fresh: 0.9457 [0.7232, 1.168] (n=5)
- B.final_drift_abs_max: 1.721 [0.2366, 3.206] (n=5)
- H.per_query.rate: 0.6223 [0.5766, 0.668] (n=5)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=5)
- M.cpu_train_s: 0.1768 [0.1535, 0.2] (n=5)
- M.cpu_total_s: 7.064 [5.74, 8.388] (n=5)
- flags: {"overlap-ridge__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "overlap-ridge__sealed1": {"forgetting_above_L3": true}, "overlap-ridge__sealed2": {"forgetting_above_L3": true, "train_eval_overlap": true}, "overlap-ridge__sealed3": {"forgetting_above_L3": true}, "overlap-ridge__sealed4": {"forgetting_above_L3": true}}

## overlap-ridge_disc
cells: overlap-ridge_disc__sealed0=done, overlap-ridge_disc__sealed1=done, overlap-ridge_disc__sealed2=done, overlap-ridge_disc__sealed3=done, overlap-ridge_disc__sealed4=done
- C.forgetting_mean: 1.083 [0.9702, 1.195] (n=5)
- C.forgetting_worst: 1.947 [1.908, 1.986] (n=5)
- C.forgetting_worst_transient: 1.957 [1.942, 1.972] (n=5)
- C.bwt: -1.078 [-1.188, -0.9679] (n=5)
- C.final_mean: -0.08649 [-0.1959, 0.02291] (n=5)
- D.acquisition_mean: 0.8888 [0.8361, 0.9414] (n=5)
- D.acquired_frac: 1 [1, 1] (n=5)
- D.ratio_to_fresh_acquisition: 1.044 [1.002, 1.087] (n=5)
- D.late_ratio_to_fresh: 1.177 [1.009, 1.345] (n=5)
- D.curve_auc_mean: 0.8029 [0.7214, 0.8843] (n=5)
- G.forward_transfer_vs_fresh: 0.9227 [0.6858, 1.16] (n=5)
- B.final_drift_abs_max: 1.705 [0.5304, 2.879] (n=5)
- H.per_query.rate: 0.6856 [0.6458, 0.7254] (n=5)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=5)
- M.cpu_train_s: 0.1943 [0.1754, 0.2132] (n=5)
- M.cpu_total_s: 7.43 [6.383, 8.477] (n=5)
- flags: {"overlap-ridge_disc__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "overlap-ridge_disc__sealed1": {"forgetting_above_L3": true}, "overlap-ridge_disc__sealed2": {"forgetting_above_L3": true, "train_eval_overlap": true}, "overlap-ridge_disc__sealed3": {"forgetting_above_L3": true}, "overlap-ridge_disc__sealed4": {"forgetting_above_L3": true}}

## overlap-knn
cells: overlap-knn__sealed0=done, overlap-knn__sealed1=done, overlap-knn__sealed2=done, overlap-knn__sealed3=done, overlap-knn__sealed4=done
- C.forgetting_mean: 0.0003675 [-6.995e-05, 0.000805] (n=5)
- C.forgetting_worst: 0.004238 [0.001606, 0.006869] (n=5)
- C.forgetting_worst_transient: 0.006113 [0.002223, 0.01] (n=5)
- C.bwt: 0.01957 [0.01456, 0.02457] (n=5)
- C.final_mean: 0.9009 [0.8784, 0.9235] (n=5)
- D.acquisition_mean: 0.8832 [0.8575, 0.909] (n=5)
- D.acquired_frac: 1 [1, 1] (n=5)
- D.ratio_to_fresh_acquisition: 1.089 [1.064, 1.115] (n=5)
- D.late_ratio_to_fresh: 1.304 [1.179, 1.429] (n=5)
- D.curve_auc_mean: 0.7625 [0.7219, 0.8031] (n=5)
- G.forward_transfer_vs_fresh: 0.7894 [0.6891, 0.8897] (n=5)
- B.final_drift_abs_max: 2.776 [1.915, 3.637] (n=5)
- H.per_query.rate: 0.1136 [0.09693, 0.1302] (n=5)
- M.max_state_bytes: 1.042e+06 [1.042e+06, 1.042e+06] (n=5)
- M.cpu_train_s: 0.02639 [0.02099, 0.03179] (n=5)
- M.cpu_total_s: 8.648 [6.976, 10.32] (n=5)
- flags: {"overlap-knn__sealed0": {"train_eval_overlap": true}, "overlap-knn__sealed2": {"train_eval_overlap": true}}

## overlap-rex0
cells: overlap-rex0__sealed0=done, overlap-rex0__sealed1=done, overlap-rex0__sealed2=done, overlap-rex0__sealed3=done, overlap-rex0__sealed4=done
- C.forgetting_mean: 1.037 [0.8864, 1.188] (n=5)
- C.forgetting_worst: 1.955 [1.944, 1.965] (n=5)
- C.forgetting_worst_transient: 1.956 [1.945, 1.967] (n=5)
- C.bwt: -1.009 [-1.154, -0.8643] (n=5)
- C.final_mean: -0.05084 [-0.2223, 0.1206] (n=5)
- D.acquisition_mean: 0.862 [0.8017, 0.9222] (n=5)
- D.acquired_frac: 1 [1, 1] (n=5)
- D.ratio_to_fresh_acquisition: 1.047 [0.9961, 1.097] (n=5)
- D.late_ratio_to_fresh: 1.273 [1.045, 1.501] (n=5)
- D.curve_auc_mean: 0.7646 [0.6799, 0.8493] (n=5)
- G.forward_transfer_vs_fresh: 0.8659 [0.673, 1.059] (n=5)
- B.final_drift_abs_max: 2.463 [0.7759, 4.151] (n=5)
- H.per_query.rate: 0.6525 [0.6175, 0.6876] (n=5)
- M.max_state_bytes: 1.014e+06 [1.014e+06, 1.014e+06] (n=5)
- M.cpu_train_s: 1.33 [1.08, 1.581] (n=5)
- M.cpu_total_s: 13.21 [10.75, 15.68] (n=5)
- flags: {"overlap-rex0__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "overlap-rex0__sealed1": {"forgetting_above_L3": true}, "overlap-rex0__sealed2": {"forgetting_above_L3": true, "train_eval_overlap": true}, "overlap-rex0__sealed3": {"forgetting_above_L3": true}, "overlap-rex0__sealed4": {"forgetting_above_L3": true}}

## overlap-rexc
cells: overlap-rexc__sealed0=done, overlap-rexc__sealed1=done, overlap-rexc__sealed2=done, overlap-rexc__sealed3=done, overlap-rexc__sealed4=done
- C.forgetting_mean: 1.038 [0.8858, 1.191] (n=5)
- C.forgetting_worst: 1.955 [1.944, 1.965] (n=5)
- C.forgetting_worst_transient: 1.956 [1.945, 1.967] (n=5)
- C.bwt: -1.01 [-1.157, -0.8635] (n=5)
- C.final_mean: -0.05191 [-0.2244, 0.1206] (n=5)
- D.acquisition_mean: 0.8619 [0.8017, 0.9222] (n=5)
- D.acquired_frac: 1 [1, 1] (n=5)
- D.ratio_to_fresh_acquisition: 1.047 [0.996, 1.097] (n=5)
- D.late_ratio_to_fresh: 1.273 [1.045, 1.5] (n=5)
- D.curve_auc_mean: 0.7646 [0.6799, 0.8493] (n=5)
- G.forward_transfer_vs_fresh: 0.8658 [0.673, 1.059] (n=5)
- B.final_drift_abs_max: 2.505 [0.813, 4.196] (n=5)
- H.per_query.rate: 0.653 [0.6184, 0.6876] (n=5)
- M.max_state_bytes: 5.009e+05 [5.008e+05, 5.009e+05] (n=5)
- M.cpu_train_s: 2.251 [1.421, 3.082] (n=5)
- M.cpu_total_s: 14.92 [11.93, 17.9] (n=5)
- flags: {"overlap-rexc__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "overlap-rexc__sealed1": {"forgetting_above_L3": true}, "overlap-rexc__sealed2": {"forgetting_above_L3": true, "train_eval_overlap": true}, "overlap-rexc__sealed3": {"forgetting_above_L3": true}, "overlap-rexc__sealed4": {"forgetting_above_L3": true}}

## overlap-v0p
cells: overlap-v0p__sealed0=done, overlap-v0p__sealed1=done, overlap-v0p__sealed2=done, overlap-v0p__sealed3=done, overlap-v0p__sealed4=done
- C.forgetting_mean: 0.9699 [0.7355, 1.204] (n=5)
- C.forgetting_worst: 1.957 [1.909, 2.004] (n=5)
- C.forgetting_worst_transient: 1.957 [1.909, 2.005] (n=5)
- C.bwt: -0.9647 [-1.197, -0.7326] (n=5)
- C.final_mean: 0.0458 [-0.1839, 0.2755] (n=5)
- D.acquisition_mean: 0.9186 [0.8786, 0.9587] (n=5)
- D.acquired_frac: 1 [1, 1] (n=5)
- D.ratio_to_fresh_acquisition: 1.043 [1.013, 1.074] (n=5)
- D.late_ratio_to_fresh: 1.169 [1.044, 1.294] (n=5)
- D.curve_auc_mean: 0.8477 [0.7796, 0.9158] (n=5)
- G.forward_transfer_vs_fresh: 0.9951 [0.7744, 1.216] (n=5)
- B.final_drift_abs_max: 2.409 [1.259, 3.559] (n=5)
- H.per_query.rate: 0.7006 [0.6585, 0.7426] (n=5)
- M.max_state_bytes: 5.764e+05 [5.764e+05, 5.764e+05] (n=5)
- M.cpu_train_s: 1.151 [0.8917, 1.411] (n=5)
- M.cpu_total_s: 12.84 [10.18, 15.49] (n=5)
- flags: {"overlap-v0p__sealed0": {"forgetting_above_L3": true, "routing_impure": true, "train_eval_overlap": true}, "overlap-v0p__sealed1": {"forgetting_above_L3": true, "routing_impure": true}, "overlap-v0p__sealed2": {"forgetting_above_L3": true, "routing_impure": true, "train_eval_overlap": true}, "overlap-v0p__sealed3": {"forgetting_above_L3": true, "routing_impure": true}, "overlap-v0p__sealed4": {"forgetting_above_L3": true, "routing_impure": true}}

## overlap-v1
cells: overlap-v1__sealed0=done, overlap-v1__sealed1=done, overlap-v1__sealed2=done, overlap-v1__sealed3=done, overlap-v1__sealed4=done
- C.forgetting_mean: 0.9223 [0.484, 1.361] (n=5)
- C.forgetting_worst: 1.971 [1.954, 1.987] (n=5)
- C.forgetting_worst_transient: 1.976 [1.971, 1.98] (n=5)
- C.bwt: -0.8966 [-1.312, -0.4814] (n=5)
- C.final_mean: -0.01638 [-0.4847, 0.4519] (n=5)
- D.acquisition_mean: 0.7948 [0.6812, 0.9085] (n=5)
- D.acquired_frac: 0.981 [0.9281, 1.034] (n=5)
- D.ratio_to_fresh_acquisition: 0.9173 [0.8471, 0.9874] (n=5)
- D.late_ratio_to_fresh: 0.8874 [0.7687, 1.006] (n=5)
- D.curve_auc_mean: 0.6844 [0.5767, 0.7921] (n=5)
- G.forward_transfer_vs_fresh: 0.6087 [0.3456, 0.8718] (n=5)
- B.final_drift_abs_max: 7.037 [5.221, 8.853] (n=5)
- H.per_query.rate: 0.6962 [0.6304, 0.762] (n=5)
- M.max_state_bytes: 2.41e+07 [2.278e+07, 2.543e+07] (n=5)
- M.cpu_train_s: 28.44 [20.51, 36.36] (n=5)
- M.cpu_total_s: 50.43 [36.94, 63.92] (n=5)
- flags: {"overlap-v1__sealed0": {"batch_dependence": true, "forgetting_above_L3": true, "over_budget": true, "plasticity_below_fresh": true, "routing_impure": true, "train_eval_overlap": true}, "overlap-v1__sealed1": {"forgetting_above_L3": true, "over_budget": true, "plasticity_below_fresh": true, "routing_impure": true}, "overlap-v1__sealed2": {"batch_dependence": true, "forgetting_above_L3": true, "over_budget": true, "plasticity_below_fresh": true, "routing_impure": true, "train_eval_overlap": true}, "overlap-v1__sealed3": {"batch_dependence": true, "forgetting_above_L3": true, "over_budget": true, "plasticity_below_fresh": true, "routing_impure": true}, "overlap-v1__sealed4": {"batch_dependence": true, "forgetting_above_L3": true, "over_budget": true, "routing_impure": true}}
