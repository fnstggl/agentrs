# R5-SCREEN-EB1 summary (generated from metrics.json files by clr.evalx.runner summarize)

Mean [95% t-interval] over completed seeds; per-seed values in SUMMARY.json. Cells without DONE.json are not included and are listed as missing/failed.

## calib-replay
cells: calib-replay__sealed0=done, calib-replay__sealed1=done, calib-replay__sealed2=done, calib-replay__sealed3=done, calib-replay__sealed4=done
- C.forgetting_mean: 0.0001314 [4.502e-05, 0.0002178] (n=5)
- C.forgetting_worst: 0.0016 [0.0005228, 0.002676] (n=5)
- C.forgetting_worst_transient: 0.2004 [0.03861, 0.3622] (n=5)
- C.bwt: 0.08075 [0.06042, 0.1011] (n=5)
- C.final_mean: 0.5834 [0.5767, 0.5901] (n=5)
- D.acquisition_mean: 0.5079 [0.4823, 0.5334] (n=5)
- D.acquired_frac: 0.8065 [0.8065, 0.8065] (n=5)
- D.ratio_to_fresh_acquisition: 1.078 [1.041, 1.115] (n=5)
- D.curve_auc_mean: 0.366 [0.3221, 0.4099] (n=5)
- G.forward_transfer_vs_fresh: 0.7299 [0.5783, 0.8815] (n=5)
- B.final_drift_abs_max: 0.2709 [0.2314, 0.3104] (n=5)
- H.per_query.rate: 0.06509 [0.01144, 0.1187] (n=5)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=5)
- M.cpu_train_s: 0.8328 [0.8034, 0.8622] (n=5)
- M.cpu_total_s: 15.41 [14.88, 15.94] (n=5)

## calib-derpp
cells: calib-derpp__sealed0=done, calib-derpp__sealed1=done, calib-derpp__sealed2=done, calib-derpp__sealed3=done, calib-derpp__sealed4=done
- C.forgetting_mean: 0.007334 [0.003589, 0.01108] (n=5)
- C.forgetting_worst: 0.05615 [0.01434, 0.09795] (n=5)
- C.forgetting_worst_transient: 0.542 [0.1608, 0.9232] (n=5)
- C.bwt: 0.06046 [0.04515, 0.07578] (n=5)
- C.final_mean: 0.5476 [0.5356, 0.5595] (n=5)
- D.acquisition_mean: 0.491 [0.4666, 0.5153] (n=5)
- D.acquired_frac: 0.8065 [0.8065, 0.8065] (n=5)
- D.ratio_to_fresh_acquisition: 1.163 [1.08, 1.246] (n=5)
- D.curve_auc_mean: 0.3488 [0.3102, 0.3874] (n=5)
- G.forward_transfer_vs_fresh: 0.7257 [0.5706, 0.8808] (n=5)
- B.final_drift_abs_max: 0.3682 [0.3154, 0.421] (n=5)
- H.per_query.rate: 0.1826 [0.1447, 0.2205] (n=5)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=5)
- M.cpu_train_s: 1.018 [0.8598, 1.176] (n=5)
- M.cpu_total_s: 14.46 [12.4, 16.53] (n=5)
- flags: {"calib-derpp__sealed1": {"forgetting_above_L3": true}, "calib-derpp__sealed2": {"forgetting_above_L3": true}, "calib-derpp__sealed3": {"forgetting_above_L3": true}, "calib-derpp__sealed4": {"forgetting_above_L3": true}}

## calib-ridge
cells: calib-ridge__sealed0=done, calib-ridge__sealed1=done, calib-ridge__sealed2=done, calib-ridge__sealed3=done, calib-ridge__sealed4=done
- C.forgetting_mean: 0.0002492 [4.728e-05, 0.0004511] (n=5)
- C.forgetting_worst: 0.004261 [-0.002142, 0.01066] (n=5)
- C.forgetting_worst_transient: 0.004353 [-0.001985, 0.01069] (n=5)
- C.bwt: 0.003807 [-0.001171, 0.008785] (n=5)
- C.final_mean: 0.6964 [0.6469, 0.746] (n=5)
- D.acquisition_mean: 0.6929 [0.6444, 0.7413] (n=5)
- D.acquired_frac: 0.8516 [0.8158, 0.8874] (n=5)
- D.ratio_to_fresh_acquisition: 0.8573 [0.8014, 0.9131] (n=5)
- D.late_ratio_to_fresh: 0.1132 [-0.2597, 0.4861] (n=5)
- D.curve_auc_mean: 0.6015 [0.564, 0.6391] (n=5)
- G.forward_transfer_vs_fresh: 0.1787 [0.1391, 0.2184] (n=5)
- B.final_drift_abs_max: 0.0578 [0.03001, 0.08559] (n=5)
- H.per_query.rate: 0.03869 [0.0172, 0.06017] (n=5)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=5)
- M.cpu_train_s: 0.1254 [0.1113, 0.1394] (n=5)
- M.cpu_total_s: 9.91 [8.706, 11.11] (n=5)
- flags: {"calib-ridge__sealed0": {"plasticity_below_fresh": true}, "calib-ridge__sealed1": {"plasticity_below_fresh": true}, "calib-ridge__sealed2": {"plasticity_below_fresh": true}, "calib-ridge__sealed3": {"plasticity_below_fresh": true}, "calib-ridge__sealed4": {"plasticity_below_fresh": true}}

## calib-ridge_disc
cells: calib-ridge_disc__sealed0=done, calib-ridge_disc__sealed1=done, calib-ridge_disc__sealed2=done, calib-ridge_disc__sealed3=done, calib-ridge_disc__sealed4=done
- C.forgetting_mean: 0.05861 [0.05171, 0.0655] (n=5)
- C.forgetting_worst: 0.3647 [0.1958, 0.5335] (n=5)
- C.forgetting_worst_transient: 0.3647 [0.1958, 0.5335] (n=5)
- C.bwt: -0.03975 [-0.0706, -0.008893] (n=5)
- C.final_mean: 0.5681 [0.5268, 0.6094] (n=5)
- D.acquisition_mean: 0.6053 [0.5857, 0.6248] (n=5)
- D.acquired_frac: 0.8065 [0.8065, 0.8065] (n=5)
- D.ratio_to_fresh_acquisition: 0.7891 [0.7638, 0.8144] (n=5)
- D.late_ratio_to_fresh: -0.7888 [-1.009, -0.5688] (n=5)
- D.curve_auc_mean: 0.5274 [0.5113, 0.5435] (n=5)
- G.forward_transfer_vs_fresh: 0.1653 [0.1306, 0.2] (n=5)
- B.final_drift_abs_max: 0.1886 [0.1414, 0.2358] (n=5)
- H.per_query.rate: 0.5081 [0.4623, 0.5538] (n=5)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=5)
- M.cpu_train_s: 0.1298 [0.1115, 0.1481] (n=5)
- M.cpu_total_s: 9.886 [8.566, 11.21] (n=5)
- flags: {"calib-ridge_disc__sealed0": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "calib-ridge_disc__sealed1": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "calib-ridge_disc__sealed2": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "calib-ridge_disc__sealed3": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "calib-ridge_disc__sealed4": {"forgetting_above_L3": true, "plasticity_below_fresh": true}}

## calib-knn
cells: calib-knn__sealed0=done, calib-knn__sealed1=done, calib-knn__sealed2=done, calib-knn__sealed3=done, calib-knn__sealed4=done
- C.forgetting_mean: 0.0008138 [0.0005691, 0.001058] (n=5)
- C.forgetting_worst: 0.01025 [0.002997, 0.01751] (n=5)
- C.forgetting_worst_transient: 0.0114 [0.004721, 0.01808] (n=5)
- C.bwt: 0.004099 [0.002234, 0.005964] (n=5)
- C.final_mean: 0.8562 [0.8456, 0.8669] (n=5)
- D.acquisition_mean: 0.8524 [0.8407, 0.8641] (n=5)
- D.acquired_frac: 1 [1, 1] (n=5)
- D.ratio_to_fresh_acquisition: 1.011 [1.008, 1.014] (n=5)
- D.late_ratio_to_fresh: 1.014 [1.009, 1.019] (n=5)
- D.curve_auc_mean: 0.7098 [0.6919, 0.7278] (n=5)
- G.forward_transfer_vs_fresh: 0.2711 [0.2304, 0.3118] (n=5)
- B.final_drift_abs_max: 0.2979 [0.1627, 0.4331] (n=5)
- H.per_query.rate: 0.03917 [0.02463, 0.05372] (n=5)
- M.max_state_bytes: 1.042e+06 [1.042e+06, 1.042e+06] (n=5)
- M.cpu_train_s: 0.0196 [0.01648, 0.02271] (n=5)
- M.cpu_total_s: 13.5 [11.59, 15.4] (n=5)

## calib-fresh
cells: calib-fresh__sealed0=done, calib-fresh__sealed1=done, calib-fresh__sealed2=done, calib-fresh__sealed3=done, calib-fresh__sealed4=done
- C.forgetting_mean: 0.6454 [0.4788, 0.8119] (n=5)
- C.forgetting_worst: 1.457 [1.264, 1.649] (n=5)
- C.forgetting_worst_transient: 1.499 [1.372, 1.626] (n=5)
- C.bwt: -0.06993 [-0.2514, 0.1116] (n=5)
- C.final_mean: -0.7699 [-0.905, -0.6349] (n=5)
- D.acquisition_mean: -0.7045 [-0.7668, -0.6422] (n=5)
- D.acquired_frac: 0.04516 [0.02322, 0.0671] (n=5)
- D.curve_auc_mean: 0.02636 [-0.02501, 0.07772] (n=5)
- B.final_drift_abs_max: 1.016 [0.8369, 1.195] (n=5)
- H.per_query.rate: 0.5142 [0.452, 0.5765] (n=5)
- M.max_state_bytes: 1.064e+05 [1.064e+05, 1.064e+05] (n=5)
- M.cpu_train_s: 0.6481 [0.6338, 0.6624] (n=5)
- M.cpu_total_s: 15.57 [15.41, 15.73] (n=5)
- flags: {"calib-fresh__sealed0": {"forgetting_above_L3": true, "no_acquisition": true}, "calib-fresh__sealed1": {"forgetting_above_L3": true, "no_acquisition": true}, "calib-fresh__sealed2": {"forgetting_above_L3": true, "no_acquisition": true}, "calib-fresh__sealed3": {"forgetting_above_L3": true, "no_acquisition": true}, "calib-fresh__sealed4": {"forgetting_above_L3": true, "no_acquisition": true}}

## calib-joint
cells: calib-joint__sealed0=done, calib-joint__sealed1=done, calib-joint__sealed2=done, calib-joint__sealed3=done, calib-joint__sealed4=done
- C.forgetting_mean: 0.01936 [0.007796, 0.03093] (n=5)
- C.forgetting_worst: 0.1292 [0.01964, 0.2387] (n=5)
- C.forgetting_worst_transient: 0.1636 [0.06955, 0.2577] (n=5)
- C.bwt: -0.002839 [-0.0135, 0.007818] (n=5)
- C.final_mean: 0.5644 [0.5505, 0.5783] (n=5)
- D.acquisition_mean: 0.5671 [0.5589, 0.5752] (n=5)
- D.acquired_frac: 0.8065 [0.8065, 0.8065] (n=5)
- D.curve_auc_mean: 0.2509 [0.1921, 0.3097] (n=5)
- B.final_drift_abs_max: 0.2333 [0.1505, 0.3162] (n=5)
- H.per_query.rate: 0.354 [0.2014, 0.5065] (n=5)
- M.max_state_bytes: 6.941e+05 [6.941e+05, 6.941e+05] (n=5)
- M.cpu_train_s: 9.678 [9.217, 10.14] (n=5)
- M.cpu_total_s: 24.04 [22.51, 25.57] (n=5)
- flags: {"calib-joint__sealed0": {"forgetting_above_L3": true}, "calib-joint__sealed1": {"forgetting_above_L3": true}, "calib-joint__sealed2": {"forgetting_above_L3": true}, "calib-joint__sealed3": {"forgetting_above_L3": true}, "calib-joint__sealed4": {"forgetting_above_L3": true}}

## calib-rex0
cells: calib-rex0__sealed0=done, calib-rex0__sealed1=done, calib-rex0__sealed2=done, calib-rex0__sealed3=done, calib-rex0__sealed4=done
- C.forgetting_mean: 2.681e-11 [-1.809e-11, 7.171e-11] (n=5)
- C.forgetting_worst: 4.455e-10 [-2.849e-10, 1.176e-09] (n=5)
- C.forgetting_worst_transient: 5.782e-10 [-6.309e-11, 1.219e-09] (n=5)
- C.bwt: 8.945e-12 [-6.661e-11, 8.45e-11] (n=5)
- C.final_mean: 1 [1, 1] (n=5)
- D.acquisition_mean: 1 [1, 1] (n=5)
- D.acquired_frac: 1 [1, 1] (n=5)
- D.ratio_to_fresh_acquisition: 1.033 [1.033, 1.034] (n=5)
- D.late_ratio_to_fresh: 1.111 [1.108, 1.113] (n=5)
- D.curve_auc_mean: 0.9006 [0.8949, 0.9063] (n=5)
- G.forward_transfer_vs_fresh: 0.4266 [0.3908, 0.4623] (n=5)
- B.final_drift_abs_max: 1.551e-08 [1.321e-08, 1.781e-08] (n=5)
- H.per_query.rate: 0 [0, 0] (n=5)
- M.max_state_bytes: 1.013e+06 [1.013e+06, 1.013e+06] (n=5)
- M.cpu_train_s: 0.3961 [0.3839, 0.4083] (n=5)
- M.cpu_total_s: 16.44 [15.97, 16.91] (n=5)

## calib-rexc
cells: calib-rexc__sealed0=done, calib-rexc__sealed1=done, calib-rexc__sealed2=done, calib-rexc__sealed3=done, calib-rexc__sealed4=done
- C.forgetting_mean: 2.689e-11 [-1.798e-11, 7.175e-11] (n=5)
- C.forgetting_worst: 4.471e-10 [-2.835e-10, 1.178e-09] (n=5)
- C.forgetting_worst_transient: 5.798e-10 [-6.103e-11, 1.221e-09] (n=5)
- C.bwt: 9.034e-12 [-6.667e-11, 8.474e-11] (n=5)
- C.final_mean: 1 [1, 1] (n=5)
- D.acquisition_mean: 1 [1, 1] (n=5)
- D.acquired_frac: 1 [1, 1] (n=5)
- D.ratio_to_fresh_acquisition: 1.033 [1.033, 1.034] (n=5)
- D.late_ratio_to_fresh: 1.111 [1.108, 1.113] (n=5)
- D.curve_auc_mean: 0.9006 [0.8949, 0.9063] (n=5)
- G.forward_transfer_vs_fresh: 0.4266 [0.3908, 0.4623] (n=5)
- B.final_drift_abs_max: 1.547e-08 [1.316e-08, 1.778e-08] (n=5)
- H.per_query.rate: 0 [0, 0] (n=5)
- M.max_state_bytes: 5.541e+05 [5.54e+05, 5.542e+05] (n=5)
- M.cpu_train_s: 0.5516 [0.4886, 0.6146] (n=5)
- M.cpu_total_s: 15.65 [13.84, 17.47] (n=5)

## calib-v0p
cells: calib-v0p__sealed0=done, calib-v0p__sealed1=done, calib-v0p__sealed2=done, calib-v0p__sealed3=done, calib-v0p__sealed4=done
- C.forgetting_mean: 1.122e-09 [-3.367e-10, 2.58e-09] (n=5)
- C.forgetting_worst: 2.064e-08 [-4.034e-09, 4.531e-08] (n=5)
- C.forgetting_worst_transient: 2.351e-08 [3.912e-10, 4.663e-08] (n=5)
- C.bwt: 6.666e-12 [-2.363e-09, 2.376e-09] (n=5)
- C.final_mean: 1 [1, 1] (n=5)
- D.acquisition_mean: 1 [1, 1] (n=5)
- D.acquired_frac: 1 [1, 1] (n=5)
- D.ratio_to_fresh_acquisition: 1.264 [1.238, 1.29] (n=5)
- D.late_ratio_to_fresh: 2.866 [2.405, 3.328] (n=5)
- D.curve_auc_mean: 0.9006 [0.8949, 0.9063] (n=5)
- G.forward_transfer_vs_fresh: 0.4266 [0.3908, 0.4623] (n=5)
- B.final_drift_abs_max: 3.447e-07 [2.181e-07, 4.714e-07] (n=5)
- H.per_query.rate: 0 [0, 0] (n=5)
- M.max_state_bytes: 9.946e+05 [9.946e+05, 9.946e+05] (n=5)
- M.cpu_train_s: 1.214 [1.041, 1.386] (n=5)
- M.cpu_total_s: 19.64 [17.22, 22.07] (n=5)
- flags: {"calib-v0p__sealed0": {"routing_impure": true}, "calib-v0p__sealed1": {"routing_impure": true}, "calib-v0p__sealed2": {"routing_impure": true}, "calib-v0p__sealed3": {"routing_impure": true}, "calib-v0p__sealed4": {"routing_impure": true}}

## calib-v1
cells: calib-v1__sealed0=done, calib-v1__sealed1=done, calib-v1__sealed2=done, calib-v1__sealed3=done, calib-v1__sealed4=done
- C.forgetting_mean: 0.002284 [-0.0002404, 0.004808] (n=5)
- C.forgetting_worst: 0.02871 [-0.002008, 0.05942] (n=5)
- C.forgetting_worst_transient: 0.02871 [-0.002008, 0.05942] (n=5)
- C.bwt: 0.01266 [5.549e-05, 0.02527] (n=5)
- C.final_mean: 0.9694 [0.9636, 0.9752] (n=5)
- D.acquisition_mean: 0.9576 [0.9487, 0.9664] (n=5)
- D.acquired_frac: 0.9935 [0.9756, 1.011] (n=5)
- D.ratio_to_fresh_acquisition: 1.248 [1.234, 1.262] (n=5)
- D.late_ratio_to_fresh: 3.283 [3.17, 3.395] (n=5)
- D.curve_auc_mean: 0.8076 [0.7979, 0.8174] (n=5)
- G.forward_transfer_vs_fresh: 0.3584 [0.3243, 0.3925] (n=5)
- B.final_drift_abs_max: 0.1875 [0.1164, 0.2587] (n=5)
- H.per_query.rate: 0.01008 [0.001519, 0.01863] (n=5)
- M.max_state_bytes: 5.671e+06 [4.371e+06, 6.972e+06] (n=5)
- M.cpu_train_s: 9.864 [7.383, 12.35] (n=5)
- M.cpu_total_s: 75.88 [55.93, 95.82] (n=5)
- flags: {"calib-v1__sealed0": {"over_budget": true, "routing_impure": true}, "calib-v1__sealed1": {"over_budget": true, "routing_impure": true}, "calib-v1__sealed2": {"forgetting_above_L3": true, "over_budget": true, "routing_impure": true}, "calib-v1__sealed3": {"over_budget": true, "routing_impure": true}, "calib-v1__sealed4": {"forgetting_above_L3": true, "over_budget": true, "routing_impure": true}}

## calib-v1-routoff
cells: calib-v1-routoff__sealed0=done, calib-v1-routoff__sealed1=done, calib-v1-routoff__sealed2=done, calib-v1-routoff__sealed3=done, calib-v1-routoff__sealed4=done
- C.forgetting_mean: 0.06721 [0.05951, 0.0749] (n=5)
- C.forgetting_worst: 0.4617 [0.2378, 0.6855] (n=5)
- C.forgetting_worst_transient: 0.5217 [0.3634, 0.6799] (n=5)
- C.bwt: 0.005709 [-0.04062, 0.05204] (n=5)
- C.final_mean: 0.8337 [0.8044, 0.863] (n=5)
- D.acquisition_mean: 0.8283 [0.7608, 0.8959] (n=5)
- D.acquired_frac: 0.9935 [0.9756, 1.011] (n=5)
- D.ratio_to_fresh_acquisition: 1.08 [0.9923, 1.167] (n=5)
- D.late_ratio_to_fresh: 2.705 [2.368, 3.041] (n=5)
- D.curve_auc_mean: 0.6677 [0.63, 0.7054] (n=5)
- G.forward_transfer_vs_fresh: 0.3124 [0.278, 0.3467] (n=5)
- B.final_drift_abs_max: 0.5233 [0.3213, 0.7253] (n=5)
- H.per_query.rate: 0.194 [0.09049, 0.2974] (n=5)
- M.max_state_bytes: 2.62e+07 [2.48e+07, 2.761e+07] (n=5)
- M.cpu_train_s: 20.8 [19.32, 22.27] (n=5)
- M.cpu_total_s: 112.9 [108.6, 117.1] (n=5)
- flags: {"calib-v1-routoff__sealed0": {"forgetting_above_L3": true, "over_budget": true, "routing_impure": true}, "calib-v1-routoff__sealed1": {"forgetting_above_L3": true, "over_budget": true, "routing_impure": true}, "calib-v1-routoff__sealed2": {"forgetting_above_L3": true, "over_budget": true, "routing_impure": true}, "calib-v1-routoff__sealed3": {"forgetting_above_L3": true, "over_budget": true, "routing_impure": true}, "calib-v1-routoff__sealed4": {"forgetting_above_L3": true, "over_budget": true, "routing_impure": true}}
