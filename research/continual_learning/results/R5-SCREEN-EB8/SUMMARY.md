# R5-SCREEN-EB8 summary (generated from metrics.json files by clr.evalx.runner summarize)

Mean [95% t-interval] over completed seeds; per-seed values in SUMMARY.json. Cells without DONE.json are not included and are listed as missing/failed.

## h1000-replay
cells: h1000-replay__sealed0=done, h1000-replay__sealed1=done, h1000-replay__sealed2=done, h1000-replay__sealed3=done, h1000-replay__sealed4=done
- C.forgetting_mean: 0.01565 [0.009921, 0.02138] (n=5)
- C.forgetting_worst: 0.1787 [0.07936, 0.2781] (n=5)
- C.forgetting_worst_transient: 0.4229 [-0.1059, 0.9518] (n=5)
- C.bwt: 0.03099 [0.02171, 0.04026] (n=5)
- C.final_mean: 0.9372 [0.9254, 0.9491] (n=5)
- D.acquisition_mean: 0.9076 [0.8937, 0.9214] (n=5)
- D.acquired_frac: 0.9942 [0.984, 1.004] (n=5)
- D.ratio_to_fresh_acquisition: 1.557 [1.389, 1.724] (n=5)
- D.late_ratio_to_fresh: 1.612 [1.306, 1.918] (n=5)
- D.curve_auc_mean: 0.8739 [0.8602, 0.8876] (n=5)
- G.forward_transfer_vs_fresh: 1.341 [1.189, 1.494] (n=5)
- B.final_drift_abs_max: 1.655 [1.502, 1.808] (n=5)
- H.per_query.rate: 0.3109 [0.2932, 0.3286] (n=5)
- M.max_state_bytes: 1.042e+06 [1.042e+06, 1.042e+06] (n=5)
- M.cpu_train_s: 16.36 [13.56, 19.17] (n=5)
- M.cpu_total_s: 30.2 [24.81, 35.59] (n=5)
- flags: {"h1000-replay__sealed0": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-replay__sealed1": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-replay__sealed2": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-replay__sealed3": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-replay__sealed4": {"forgetting_above_L3": true, "privileged_context_in_x": true}}

## h1000-derpp
cells: h1000-derpp__sealed0=done, h1000-derpp__sealed1=done, h1000-derpp__sealed2=done, h1000-derpp__sealed3=done, h1000-derpp__sealed4=done
- C.forgetting_mean: 0.04101 [0.01049, 0.07153] (n=5)
- C.forgetting_worst: 0.2897 [0.09303, 0.4864] (n=5)
- C.forgetting_worst_transient: 0.4808 [0.3371, 0.6245] (n=5)
- C.bwt: 0.03099 [-0.01065, 0.07263] (n=5)
- C.final_mean: 0.884 [0.8467, 0.9214] (n=5)
- D.acquisition_mean: 0.8542 [0.8303, 0.8782] (n=5)
- D.acquired_frac: 0.9827 [0.9703, 0.9951] (n=5)
- D.ratio_to_fresh_acquisition: 1.426 [1.215, 1.637] (n=5)
- D.late_ratio_to_fresh: 1.487 [1.146, 1.827] (n=5)
- D.curve_auc_mean: 0.8242 [0.8034, 0.8451] (n=5)
- G.forward_transfer_vs_fresh: 1.287 [1.138, 1.437] (n=5)
- B.final_drift_abs_max: 2.411 [1.816, 3.006] (n=5)
- H.per_query.rate: 0.3802 [0.2965, 0.464] (n=5)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=5)
- M.cpu_train_s: 20.82 [17.52, 24.11] (n=5)
- M.cpu_total_s: 33.41 [28.27, 38.55] (n=5)
- flags: {"h1000-derpp__sealed0": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-derpp__sealed1": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-derpp__sealed2": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-derpp__sealed3": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-derpp__sealed4": {"forgetting_above_L3": true, "privileged_context_in_x": true}}

## h1000-ridge
cells: h1000-ridge__sealed0=done, h1000-ridge__sealed1=done, h1000-ridge__sealed2=done, h1000-ridge__sealed3=done, h1000-ridge__sealed4=done
- C.forgetting_mean: 0.03309 [0.0247, 0.04148] (n=5)
- C.forgetting_worst: 0.3984 [0.3298, 0.4671] (n=5)
- C.forgetting_worst_transient: 0.4109 [0.3576, 0.4643] (n=5)
- C.bwt: -0.004465 [-0.007544, -0.001385] (n=5)
- C.final_mean: 0.7273 [0.6932, 0.7615] (n=5)
- D.acquisition_mean: 0.7316 [0.6966, 0.7666] (n=5)
- D.acquired_frac: 0.9219 [0.8847, 0.9591] (n=5)
- D.ratio_to_fresh_acquisition: 0.933 [0.91, 0.956] (n=5)
- D.late_ratio_to_fresh: 0.8949 [0.8409, 0.9488] (n=5)
- D.curve_auc_mean: 0.6896 [0.6485, 0.7307] (n=5)
- G.forward_transfer_vs_fresh: 0.9179 [0.8087, 1.027] (n=5)
- B.final_drift_abs_max: 1.644 [1.135, 2.153] (n=5)
- H.per_query.rate: 0.409 [0.3711, 0.447] (n=5)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=5)
- M.cpu_train_s: 1.779 [1.36, 2.197] (n=5)
- M.cpu_total_s: 11.33 [9.246, 13.41] (n=5)
- flags: {"h1000-ridge__sealed0": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-ridge__sealed1": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "h1000-ridge__sealed2": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "h1000-ridge__sealed3": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "h1000-ridge__sealed4": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}}

## h1000-ridge_disc
cells: h1000-ridge_disc__sealed0=done, h1000-ridge_disc__sealed1=done, h1000-ridge_disc__sealed2=done, h1000-ridge_disc__sealed3=done, h1000-ridge_disc__sealed4=done
- C.forgetting_mean: 0.2104 [0.157, 0.2637] (n=5)
- C.forgetting_worst: 1.225 [0.7028, 1.748] (n=5)
- C.forgetting_worst_transient: 1.525 [1.45, 1.599] (n=5)
- C.bwt: -0.174 [-0.2302, -0.1178] (n=5)
- C.final_mean: 0.5806 [0.5268, 0.6344] (n=5)
- D.acquisition_mean: 0.747 [0.7053, 0.7888] (n=5)
- D.acquired_frac: 0.9265 [0.8952, 0.9578] (n=5)
- D.ratio_to_fresh_acquisition: 0.9648 [0.9427, 0.9869] (n=5)
- D.late_ratio_to_fresh: 0.9292 [0.9022, 0.9563] (n=5)
- D.curve_auc_mean: 0.6988 [0.6418, 0.7558] (n=5)
- G.forward_transfer_vs_fresh: 0.8557 [0.7248, 0.9866] (n=5)
- B.final_drift_abs_max: 2.999 [2.732, 3.265] (n=5)
- H.per_query.rate: 0.5768 [0.5527, 0.601] (n=5)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=5)
- M.cpu_train_s: 1.59 [1.025, 2.155] (n=5)
- M.cpu_total_s: 10.81 [7.212, 14.41] (n=5)
- flags: {"h1000-ridge_disc__sealed0": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "h1000-ridge_disc__sealed1": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-ridge_disc__sealed2": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "h1000-ridge_disc__sealed3": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "h1000-ridge_disc__sealed4": {"forgetting_above_L3": true, "privileged_context_in_x": true}}

## h1000-knn
cells: h1000-knn__sealed0=done, h1000-knn__sealed1=done, h1000-knn__sealed2=done, h1000-knn__sealed3=done, h1000-knn__sealed4=done
- C.forgetting_mean: 0.0699 [0.05586, 0.08395] (n=5)
- C.forgetting_worst: 0.5523 [0.3284, 0.7763] (n=5)
- C.forgetting_worst_transient: 0.671 [0.4041, 0.9379] (n=5)
- C.bwt: -0.005979 [-0.01902, 0.007064] (n=5)
- C.final_mean: 0.6971 [0.6658, 0.7284] (n=5)
- D.acquisition_mean: 0.7028 [0.6765, 0.7292] (n=5)
- D.acquired_frac: 0.9323 [0.8948, 0.9698] (n=5)
- D.ratio_to_fresh_acquisition: 1.126 [1.086, 1.166] (n=5)
- D.late_ratio_to_fresh: 1.062 [0.9972, 1.126] (n=5)
- D.curve_auc_mean: 0.6269 [0.5736, 0.6803] (n=5)
- G.forward_transfer_vs_fresh: 0.8187 [0.7308, 0.9067] (n=5)
- B.final_drift_abs_max: 2.662 [2.225, 3.1] (n=5)
- H.per_query.rate: 0.4147 [0.4107, 0.4188] (n=5)
- M.max_state_bytes: 1.044e+06 [1.044e+06, 1.044e+06] (n=5)
- M.cpu_train_s: 0.3661 [0.29, 0.4422] (n=5)
- M.cpu_total_s: 134.6 [104.8, 164.4] (n=5)
- flags: {"h1000-knn__sealed0": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-knn__sealed1": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-knn__sealed2": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-knn__sealed3": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-knn__sealed4": {"forgetting_above_L3": true, "privileged_context_in_x": true}}

## h1000-fresh
cells: h1000-fresh__sealed0=done, h1000-fresh__sealed1=done, h1000-fresh__sealed2=done, h1000-fresh__sealed3=done, h1000-fresh__sealed4=done
- C.forgetting_mean: 0.4957 [0.4373, 0.5541] (n=5)
- C.forgetting_worst: 1.647 [1.543, 1.751] (n=5)
- C.forgetting_worst_transient: 1.75 [1.708, 1.791] (n=5)
- C.bwt: 0.06117 [-0.03063, 0.153] (n=5)
- C.final_mean: -0.4078 [-0.5736, -0.242] (n=5)
- D.acquisition_mean: -0.466 [-0.5882, -0.3439] (n=5)
- D.acquired_frac: 0.04801 [0.02516, 0.07086] (n=5)
- D.curve_auc_mean: 0.2299 [0.1566, 0.3032] (n=5)
- B.final_drift_abs_max: 5.288 [4.07, 6.506] (n=5)
- H.per_query.rate: 0.47 [0.4456, 0.4944] (n=5)
- M.max_state_bytes: 2.344e+05 [2.344e+05, 2.344e+05] (n=5)
- M.cpu_train_s: 12.97 [10.21, 15.73] (n=5)
- M.cpu_total_s: 27.34 [21.98, 32.69] (n=5)
- flags: {"h1000-fresh__sealed0": {"forgetting_above_L3": true, "no_acquisition": true, "privileged_context_in_x": true}, "h1000-fresh__sealed1": {"forgetting_above_L3": true, "no_acquisition": true, "privileged_context_in_x": true}, "h1000-fresh__sealed2": {"forgetting_above_L3": true, "no_acquisition": true, "privileged_context_in_x": true}, "h1000-fresh__sealed3": {"forgetting_above_L3": true, "no_acquisition": true, "privileged_context_in_x": true}, "h1000-fresh__sealed4": {"forgetting_above_L3": true, "no_acquisition": true, "privileged_context_in_x": true}}

## h1000-joint
cells: h1000-joint__sealed0=done, h1000-joint__sealed1=done, h1000-joint__sealed2=done, h1000-joint__sealed3=done, h1000-joint__sealed4=done
- C.forgetting_mean: 2.575e-05 [-3.824e-05, 8.974e-05] (n=5)
- C.forgetting_worst: 0.004265 [-0.006361, 0.01489] (n=5)
- C.forgetting_worst_transient: 1.919 [1.887, 1.95] (n=5)
- C.bwt: 0.7321 [0.5879, 0.8763] (n=5)
- C.final_mean: 0.9232 [0.8971, 0.9494] (n=5)
- D.acquisition_mean: 0.2222 [0.07034, 0.3741] (n=5)
- D.acquired_frac: 0.5259 [0.4145, 0.6373] (n=5)
- D.curve_auc_mean: 0.3292 [0.2519, 0.4064] (n=5)
- B.final_drift_abs_max: 5.045 [4.28, 5.809] (n=5)
- H.per_query.rate: 0.1376 [0.1045, 0.1708] (n=5)
- M.max_state_bytes: 2.666e+06 [2.666e+06, 2.666e+06] (n=5)
- M.cpu_train_s: 46.04 [33.9, 58.18] (n=5)
- M.cpu_total_s: 61.94 [47.65, 76.22] (n=5)
- flags: {"h1000-joint__sealed0": {"no_acquisition": true, "privileged_context_in_x": true}, "h1000-joint__sealed1": {"privileged_context_in_x": true}, "h1000-joint__sealed2": {"no_acquisition": true, "privileged_context_in_x": true}, "h1000-joint__sealed3": {"privileged_context_in_x": true}, "h1000-joint__sealed4": {"privileged_context_in_x": true}}

## h1000-rex0
cells: h1000-rex0__sealed0=done, h1000-rex0__sealed1=done, h1000-rex0__sealed2=done, h1000-rex0__sealed3=done, h1000-rex0__sealed4=done
- C.forgetting_mean: 0.01784 [0.01421, 0.02147] (n=5)
- C.forgetting_worst: 0.175 [0.1047, 0.2452] (n=5)
- C.forgetting_worst_transient: 0.2177 [0.1744, 0.261] (n=5)
- C.bwt: 0.04844 [0.02824, 0.06864] (n=5)
- C.final_mean: 0.8952 [0.876, 0.9144] (n=5)
- D.acquisition_mean: 0.8488 [0.8166, 0.881] (n=5)
- D.acquired_frac: 0.9701 [0.9552, 0.985] (n=5)
- D.ratio_to_fresh_acquisition: 1.132 [1.098, 1.165] (n=5)
- D.late_ratio_to_fresh: 1.157 [1.076, 1.238] (n=5)
- D.curve_auc_mean: 0.7863 [0.7532, 0.8195] (n=5)
- G.forward_transfer_vs_fresh: 1.004 [0.8822, 1.125] (n=5)
- B.final_drift_abs_max: 2.325 [1.625, 3.025] (n=5)
- H.per_query.rate: 0.3349 [0.3252, 0.3447] (n=5)
- M.max_state_bytes: 1.017e+06 [1.017e+06, 1.017e+06] (n=5)
- M.cpu_train_s: 24.74 [18.53, 30.95] (n=5)
- M.cpu_total_s: 39.63 [29.77, 49.48] (n=5)
- flags: {"h1000-rex0__sealed0": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-rex0__sealed1": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-rex0__sealed2": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-rex0__sealed3": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-rex0__sealed4": {"forgetting_above_L3": true, "privileged_context_in_x": true}}

## h1000-rexc
cells: h1000-rexc__sealed0=done, h1000-rexc__sealed1=done, h1000-rexc__sealed2=done, h1000-rexc__sealed3=done, h1000-rexc__sealed4=done
- C.forgetting_mean: 0.03435 [0.003192, 0.06552] (n=5)
- C.forgetting_worst: 0.3166 [-0.09039, 0.7236] (n=5)
- C.forgetting_worst_transient: 0.9167 [-0.02733, 1.861] (n=5)
- C.bwt: 0.03204 [-0.01106, 0.07515] (n=5)
- C.final_mean: 0.8676 [0.8323, 0.9028] (n=5)
- D.acquisition_mean: 0.8367 [0.8002, 0.8732] (n=5)
- D.acquired_frac: 0.9771 [0.9646, 0.9895] (n=5)
- D.ratio_to_fresh_acquisition: 1.115 [1.099, 1.132] (n=5)
- D.late_ratio_to_fresh: 1.128 [1.051, 1.205] (n=5)
- D.curve_auc_mean: 0.7683 [0.7344, 0.8022] (n=5)
- G.forward_transfer_vs_fresh: 0.9719 [0.83, 1.114] (n=5)
- B.final_drift_abs_max: 12.02 [-8.533, 32.57] (n=5)
- H.per_query.rate: 0.389 [0.3286, 0.4494] (n=5)
- M.max_state_bytes: 7.746e+05 [6.075e+05, 9.417e+05] (n=5)
- M.cpu_train_s: 24.13 [21.54, 26.71] (n=5)
- M.cpu_total_s: 39.95 [34.41, 45.49] (n=5)
- flags: {"h1000-rexc__sealed0": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-rexc__sealed1": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-rexc__sealed2": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-rexc__sealed3": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-rexc__sealed4": {"forgetting_above_L3": true, "privileged_context_in_x": true}}

## h1000-v0p
cells: h1000-v0p__sealed0=done, h1000-v0p__sealed1=done, h1000-v0p__sealed2=done, h1000-v0p__sealed3=done, h1000-v0p__sealed4=done
- C.forgetting_mean: 0.03526 [0.02546, 0.04506] (n=5)
- C.forgetting_worst: 0.3674 [0.1805, 0.5543] (n=5)
- C.forgetting_worst_transient: 0.3783 [0.1971, 0.5595] (n=5)
- C.bwt: -0.003331 [-0.006873, 0.0002106] (n=5)
- C.final_mean: 0.6913 [0.6316, 0.7509] (n=5)
- D.acquisition_mean: 0.6944 [0.6329, 0.756] (n=5)
- D.acquired_frac: 0.8863 [0.8302, 0.9424] (n=5)
- D.ratio_to_fresh_acquisition: 0.9215 [0.88, 0.9629] (n=5)
- D.late_ratio_to_fresh: 0.859 [0.8097, 0.9083] (n=5)
- D.curve_auc_mean: 0.6587 [0.5881, 0.7293] (n=5)
- G.forward_transfer_vs_fresh: 0.8861 [0.7666, 1.006] (n=5)
- B.final_drift_abs_max: 1.583 [0.7218, 2.444] (n=5)
- H.per_query.rate: 0.4144 [0.3854, 0.4434] (n=5)
- M.max_state_bytes: 7.834e+05 [7.834e+05, 7.834e+05] (n=5)
- M.cpu_train_s: 9.537 [8.01, 11.06] (n=5)
- M.cpu_total_s: 28.18 [23.7, 32.66] (n=5)
- flags: {"h1000-v0p__sealed0": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true, "routing_impure": true}, "h1000-v0p__sealed1": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true, "routing_impure": true}, "h1000-v0p__sealed2": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true, "routing_impure": true}, "h1000-v0p__sealed3": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true, "routing_impure": true}, "h1000-v0p__sealed4": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true, "routing_impure": true}}

## h1000-v1
cells: h1000-v1__sealed0=done, h1000-v1__sealed1=done, h1000-v1__sealed2=done, h1000-v1__sealed3=done, h1000-v1__sealed4=done
- C.forgetting_mean: 0.02742 [0.01024, 0.04459] (n=5)
- C.forgetting_worst: 0.7389 [-0.03921, 1.517] (n=5)
- C.forgetting_worst_transient: 0.9845 [0.394, 1.575] (n=5)
- C.bwt: 0.01691 [0.002752, 0.03107] (n=5)
- C.final_mean: 0.7613 [0.7115, 0.8111] (n=5)
- D.acquisition_mean: 0.7451 [0.6986, 0.7916] (n=5)
- D.acquired_frac: 0.9277 [0.8915, 0.964] (n=5)
- D.curve_auc_mean: 0.7032 [0.6397, 0.7668] (n=5)
- G.forward_transfer_vs_fresh: 0.8655 [0.7398, 0.9913] (n=5)
- B.final_drift_abs_max: 4.126 [1.362, 6.89] (n=5)
- H.per_query.rate: 0.3413 [0.3007, 0.3819] (n=5)
- M.max_state_bytes: 1.332e+07 [8.707e+06, 1.794e+07] (n=5)
- M.cpu_train_s: 168.8 [119.6, 218.1] (n=5)
- M.cpu_total_s: 230.4 [166.7, 294.1] (n=5)
- flags: {"h1000-v1__sealed0": {"forgetting_above_L3": true, "over_budget": true, "privileged_context_in_x": true, "routing_impure": true}, "h1000-v1__sealed1": {"forgetting_above_L3": true, "over_budget": true, "privileged_context_in_x": true, "routing_impure": true}, "h1000-v1__sealed2": {"forgetting_above_L3": true, "over_budget": true, "privileged_context_in_x": true, "routing_impure": true}, "h1000-v1__sealed3": {"forgetting_above_L3": true, "over_budget": true, "privileged_context_in_x": true, "routing_impure": true}, "h1000-v1__sealed4": {"forgetting_above_L3": true, "over_budget": true, "privileged_context_in_x": true, "routing_impure": true}}

## h1000-v0p_schema
cells: h1000-v0p_schema__sealed0=done, h1000-v0p_schema__sealed1=done, h1000-v0p_schema__sealed2=done, h1000-v0p_schema__sealed3=done, h1000-v0p_schema__sealed4=done
- C.forgetting_mean: 0.003772 [0.002647, 0.004897] (n=5)
- C.forgetting_worst: 0.04123 [0.01493, 0.06754] (n=5)
- C.forgetting_worst_transient: 0.06307 [0.03105, 0.09508] (n=5)
- C.bwt: 0.01153 [0.007742, 0.01531] (n=5)
- C.final_mean: 0.9211 [0.9072, 0.935] (n=5)
- D.acquisition_mean: 0.91 [0.8928, 0.9273] (n=5)
- D.acquired_frac: 0.9954 [0.986, 1.005] (n=5)
- D.ratio_to_fresh_acquisition: 1.218 [1.161, 1.276] (n=5)
- D.late_ratio_to_fresh: 1.226 [1.127, 1.325] (n=5)
- D.curve_auc_mean: 0.8914 [0.8748, 0.9079] (n=5)
- G.forward_transfer_vs_fresh: 1.127 [0.9898, 1.263] (n=5)
- B.final_drift_abs_max: 1.572 [1.005, 2.138] (n=5)
- H.per_query.rate: 0.1928 [0.1665, 0.2191] (n=5)
- M.max_state_bytes: 1.21e+07 [1.21e+07, 1.21e+07] (n=5)
- M.cpu_train_s: 267.1 [223.3, 310.9] (n=5)
- M.cpu_total_s: 306.5 [253.9, 359.1] (n=5)
- flags: {"h1000-v0p_schema__sealed0": {"forgetting_above_L3": true, "over_budget": true, "privileged_context_in_x": true, "routing_impure": true}, "h1000-v0p_schema__sealed1": {"forgetting_above_L3": true, "over_budget": true, "privileged_context_in_x": true, "routing_impure": true}, "h1000-v0p_schema__sealed2": {"forgetting_above_L3": true, "over_budget": true, "privileged_context_in_x": true, "routing_impure": true}, "h1000-v0p_schema__sealed3": {"forgetting_above_L3": true, "over_budget": true, "privileged_context_in_x": true, "routing_impure": true}, "h1000-v0p_schema__sealed4": {"forgetting_above_L3": true, "over_budget": true, "privileged_context_in_x": true, "routing_impure": true}}

## h1000-v1_schema
cells: h1000-v1_schema__sealed0=done, h1000-v1_schema__sealed1=done, h1000-v1_schema__sealed2=done, h1000-v1_schema__sealed3=done, h1000-v1_schema__sealed4=done
- C.forgetting_mean: 0.0106 [0.001888, 0.01932] (n=5)
- C.forgetting_worst: 0.4409 [-0.3185, 1.2] (n=5)
- C.forgetting_worst_transient: 0.5315 [-0.1799, 1.243] (n=5)
- C.bwt: 0.02266 [0.01297, 0.03236] (n=5)
- C.final_mean: 0.8884 [0.8542, 0.9226] (n=5)
- D.acquisition_mean: 0.8667 [0.8243, 0.9092] (n=5)
- D.acquired_frac: 0.9805 [0.9656, 0.9953] (n=5)
- D.curve_auc_mean: 0.8278 [0.7708, 0.8848] (n=5)
- G.forward_transfer_vs_fresh: 1.04 [0.9053, 1.176] (n=5)
- B.final_drift_abs_max: 3.146 [1.618, 4.675] (n=5)
- H.per_query.rate: 0.2214 [0.1887, 0.254] (n=5)
- M.max_state_bytes: 1.894e+08 [1.315e+08, 2.474e+08] (n=5)
- M.cpu_train_s: 3729 [2550, 4908] (n=5)
- M.cpu_total_s: 3884 [2669, 5099] (n=5)
- flags: {"h1000-v1_schema__sealed0": {"forgetting_above_L3": true, "over_budget": true, "privileged_context_in_x": true, "routing_impure": true}, "h1000-v1_schema__sealed1": {"forgetting_above_L3": true, "over_budget": true, "privileged_context_in_x": true, "routing_impure": true}, "h1000-v1_schema__sealed2": {"forgetting_above_L3": true, "over_budget": true, "privileged_context_in_x": true, "routing_impure": true}, "h1000-v1_schema__sealed3": {"forgetting_above_L3": true, "over_budget": true, "privileged_context_in_x": true, "routing_impure": true}, "h1000-v1_schema__sealed4": {"forgetting_above_L3": true, "over_budget": true, "privileged_context_in_x": true, "routing_impure": true}}

## h1000-v1-routoff
cells: h1000-v1-routoff__sealed0=done, h1000-v1-routoff__sealed1=done, h1000-v1-routoff__sealed2=done, h1000-v1-routoff__sealed3=done, h1000-v1-routoff__sealed4=done
- C.forgetting_mean: 0.05236 [0.02359, 0.08113] (n=5)
- C.forgetting_worst: 1.029 [0.4278, 1.63] (n=5)
- C.forgetting_worst_transient: 1.624 [1.398, 1.851] (n=5)
- C.bwt: 0.06377 [-0.004393, 0.1319] (n=5)
- C.final_mean: 0.6895 [0.6249, 0.7541] (n=5)
- D.acquisition_mean: 0.6283 [0.502, 0.7546] (n=5)
- D.acquired_frac: 0.8475 [0.758, 0.9369] (n=5)
- D.curve_auc_mean: 0.6147 [0.4915, 0.7379] (n=5)
- G.forward_transfer_vs_fresh: 0.7598 [0.6051, 0.9145] (n=5)
- B.final_drift_abs_max: 4.721 [3.065, 6.376] (n=5)
- H.per_query.rate: 0.3698 [0.3402, 0.3994] (n=5)
- M.max_state_bytes: 2.89e+07 [1.956e+07, 3.825e+07] (n=5)
- M.cpu_train_s: 264.2 [164.6, 363.8] (n=5)
- M.cpu_total_s: 325.1 [210.4, 439.7] (n=5)
- flags: {"h1000-v1-routoff__sealed0": {"forgetting_above_L3": true, "over_budget": true, "privileged_context_in_x": true, "routing_impure": true}, "h1000-v1-routoff__sealed1": {"forgetting_above_L3": true, "over_budget": true, "privileged_context_in_x": true, "routing_impure": true}, "h1000-v1-routoff__sealed2": {"forgetting_above_L3": true, "over_budget": true, "privileged_context_in_x": true, "routing_impure": true}, "h1000-v1-routoff__sealed3": {"forgetting_above_L3": true, "over_budget": true, "privileged_context_in_x": true, "routing_impure": true}, "h1000-v1-routoff__sealed4": {"forgetting_above_L3": true, "over_budget": true, "privileged_context_in_x": true, "routing_impure": true}}

## h1000-rex0-gateoff
cells: h1000-rex0-gateoff__sealed0=done, h1000-rex0-gateoff__sealed1=done, h1000-rex0-gateoff__sealed2=done, h1000-rex0-gateoff__sealed3=done, h1000-rex0-gateoff__sealed4=done
- C.forgetting_mean: 0.02008 [0.01462, 0.02554] (n=5)
- C.forgetting_worst: 0.2031 [0.1025, 0.3036] (n=5)
- C.forgetting_worst_transient: 0.2336 [0.177, 0.2902] (n=5)
- C.bwt: 0.04086 [0.02496, 0.05675] (n=5)
- C.final_mean: 0.8964 [0.8778, 0.9151] (n=5)
- D.acquisition_mean: 0.8573 [0.828, 0.8865] (n=5)
- D.acquired_frac: 0.9816 [0.9653, 0.998] (n=5)
- D.ratio_to_fresh_acquisition: 1.143 [1.119, 1.167] (n=5)
- D.late_ratio_to_fresh: 1.176 [1.108, 1.243] (n=5)
- D.curve_auc_mean: 0.7874 [0.7538, 0.8209] (n=5)
- G.forward_transfer_vs_fresh: 1.005 [0.8827, 1.127] (n=5)
- B.final_drift_abs_max: 2.192 [1.362, 3.022] (n=5)
- H.per_query.rate: 0.35 [0.3306, 0.3695] (n=5)
- M.max_state_bytes: 1.016e+06 [1.016e+06, 1.016e+06] (n=5)
- M.cpu_train_s: 20.4 [16.62, 24.19] (n=5)
- M.cpu_total_s: 35.67 [28.43, 42.9] (n=5)
- flags: {"h1000-rex0-gateoff__sealed0": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-rex0-gateoff__sealed1": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-rex0-gateoff__sealed2": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-rex0-gateoff__sealed3": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "h1000-rex0-gateoff__sealed4": {"forgetting_above_L3": true, "privileged_context_in_x": true}}
