# R5-SCREEN-EB6 summary (generated from metrics.json files by clr.evalx.runner summarize)

Mean [95% t-interval] over completed seeds; per-seed values in SUMMARY.json. Cells without DONE.json are not included and are listed as missing/failed.

## calib-replay
cells: calib-replay__sealed0=done, calib-replay__sealed1=done, calib-replay__sealed2=done, calib-replay__sealed3=done, calib-replay__sealed4=done
- C.final_mean: -0.09953 [-0.3109, 0.1118] (n=5)
- D.acquisition_mean: 0.5031 [0.3746, 0.6316] (n=5)
- D.acquired_frac: 0.92 [0.6979, 1.142] (n=5)
- D.ratio_to_fresh_acquisition: 0.5766 [0.449, 0.7043] (n=5)
- D.late_ratio_to_fresh: 0.6669 [0.576, 0.7578] (n=5)
- D.curve_auc_mean: 0.4151 [0.3364, 0.4937] (n=5)
- G.forward_transfer_vs_fresh: 0.0652 [-0.32, 0.4503] (n=5)
- B.final_drift_abs_max: 2.731 [2.247, 3.216] (n=5)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=5)
- M.cpu_train_s: 0.7808 [0.5715, 0.9902] (n=5)
- M.cpu_total_s: 13.47 [9.842, 17.09] (n=5)
- flags: {"calib-replay__sealed0": {"plasticity_below_fresh": true}, "calib-replay__sealed1": {"plasticity_below_fresh": true}, "calib-replay__sealed2": {"plasticity_below_fresh": true}, "calib-replay__sealed3": {"plasticity_below_fresh": true}, "calib-replay__sealed4": {"plasticity_below_fresh": true}}

## calib-derpp
cells: calib-derpp__sealed0=done, calib-derpp__sealed1=done, calib-derpp__sealed2=done, calib-derpp__sealed3=done, calib-derpp__sealed4=done
- C.final_mean: -0.1472 [-0.282, -0.01239] (n=5)
- D.acquisition_mean: -0.1795 [-0.3851, 0.0261] (n=5)
- D.acquired_frac: 0.36 [0.1522, 0.5678] (n=5)
- D.ratio_to_fresh_acquisition: -0.2019 [-0.4363, 0.03252] (n=5)
- D.late_ratio_to_fresh: 0.8327 [0.7511, 0.9143] (n=5)
- D.curve_auc_mean: 0.5243 [0.4683, 0.5802] (n=5)
- G.forward_transfer_vs_fresh: 0.007093 [-0.286, 0.3002] (n=5)
- B.final_drift_abs_max: 2.912 [2.472, 3.352] (n=5)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=5)
- M.cpu_train_s: 3.656 [2.804, 4.509] (n=5)
- M.cpu_total_s: 16.75 [13.39, 20.1] (n=5)
- flags: {"calib-derpp__sealed0": {"no_acquisition": true, "plasticity_below_fresh": true}, "calib-derpp__sealed1": {"no_acquisition": true, "plasticity_below_fresh": true}, "calib-derpp__sealed2": {"plasticity_below_fresh": true}, "calib-derpp__sealed3": {"no_acquisition": true, "plasticity_below_fresh": true}, "calib-derpp__sealed4": {"no_acquisition": true, "plasticity_below_fresh": true}}

## calib-ridge
cells: calib-ridge__sealed0=done, calib-ridge__sealed1=done, calib-ridge__sealed2=done, calib-ridge__sealed3=done, calib-ridge__sealed4=done
- C.final_mean: 0.09583 [-0.05077, 0.2424] (n=5)
- D.acquisition_mean: 0.3773 [0.3031, 0.4514] (n=5)
- D.acquired_frac: 0.84 [0.7289, 0.9511] (n=5)
- D.ratio_to_fresh_acquisition: 0.4009 [0.3243, 0.4775] (n=5)
- D.late_ratio_to_fresh: 0.1906 [0.02413, 0.357] (n=5)
- D.curve_auc_mean: 0.08837 [-0.01563, 0.1924] (n=5)
- G.forward_transfer_vs_fresh: -0.2875 [-0.4068, -0.1682] (n=5)
- B.final_drift_abs_max: 2.039 [1.629, 2.45] (n=5)
- M.max_state_bytes: 1.043e+06 [1.043e+06, 1.043e+06] (n=5)
- M.cpu_train_s: 0.3618 [0.2979, 0.4257] (n=5)
- M.cpu_total_s: 9.376 [7.278, 11.47] (n=5)
- flags: {"calib-ridge__sealed0": {"plasticity_below_fresh": true}, "calib-ridge__sealed1": {"plasticity_below_fresh": true}, "calib-ridge__sealed2": {"plasticity_below_fresh": true}, "calib-ridge__sealed3": {"plasticity_below_fresh": true}, "calib-ridge__sealed4": {"plasticity_below_fresh": true}}

## calib-ridge_disc
cells: calib-ridge_disc__sealed0=done, calib-ridge_disc__sealed1=done, calib-ridge_disc__sealed2=done, calib-ridge_disc__sealed3=done, calib-ridge_disc__sealed4=done
- C.final_mean: -0.2037 [-0.2169, -0.1905] (n=5)
- D.acquisition_mean: 0.7062 [0.649, 0.7635] (n=5)
- D.acquired_frac: 1 [1, 1] (n=5)
- D.ratio_to_fresh_acquisition: 0.7267 [0.6762, 0.7771] (n=5)
- D.late_ratio_to_fresh: 0.999 [0.9977, 1] (n=5)
- D.curve_auc_mean: 0.5704 [0.5204, 0.6203] (n=5)
- G.forward_transfer_vs_fresh: -0.7675 [-0.8761, -0.6589] (n=5)
- B.final_drift_abs_max: 4.417 [3.963, 4.871] (n=5)
- M.max_state_bytes: 1.043e+06 [1.043e+06, 1.043e+06] (n=5)
- M.cpu_train_s: 0.3627 [0.2961, 0.4294] (n=5)
- M.cpu_total_s: 9.242 [7.23, 11.25] (n=5)

## calib-knn
cells: calib-knn__sealed0=done, calib-knn__sealed1=done, calib-knn__sealed2=done, calib-knn__sealed3=done, calib-knn__sealed4=done
- C.final_mean: 0.05936 [-0.08467, 0.2034] (n=5)
- D.acquisition_mean: 0.3394 [0.2709, 0.4079] (n=5)
- D.acquired_frac: 0.72 [0.4979, 0.9421] (n=5)
- D.ratio_to_fresh_acquisition: 0.3624 [0.2929, 0.4319] (n=5)
- D.late_ratio_to_fresh: 0.1403 [0.001419, 0.2792] (n=5)
- D.curve_auc_mean: 0.06567 [-0.03158, 0.1629] (n=5)
- G.forward_transfer_vs_fresh: -0.3003 [-0.4274, -0.1733] (n=5)
- B.final_drift_abs_max: 2.087 [1.592, 2.582] (n=5)
- M.max_state_bytes: 1.045e+06 [1.045e+06, 1.045e+06] (n=5)
- M.cpu_train_s: 0.06043 [0.05033, 0.07053] (n=5)
- M.cpu_total_s: 7.094 [6.296, 7.892] (n=5)
- flags: {"calib-knn__sealed0": {"plasticity_below_fresh": true}, "calib-knn__sealed1": {"plasticity_below_fresh": true}, "calib-knn__sealed2": {"plasticity_below_fresh": true}, "calib-knn__sealed3": {"plasticity_below_fresh": true}, "calib-knn__sealed4": {"plasticity_below_fresh": true}}

## calib-fresh
cells: calib-fresh__sealed0=done, calib-fresh__sealed1=done, calib-fresh__sealed2=done, calib-fresh__sealed3=done, calib-fresh__sealed4=done
- C.final_mean: -0.7449 [-0.9498, -0.54] (n=5)
- D.acquisition_mean: -0.9238 [-0.9673, -0.8803] (n=5)
- D.acquired_frac: 0 [0, 0] (n=5)
- D.curve_auc_mean: 0.5716 [0.4805, 0.6628] (n=5)
- B.final_drift_abs_max: 5.629 [4.663, 6.595] (n=5)
- M.max_state_bytes: 2.145e+05 [2.145e+05, 2.145e+05] (n=5)
- M.cpu_train_s: 1.972 [1.461, 2.483] (n=5)
- M.cpu_total_s: 15.61 [12.2, 19.02] (n=5)
- flags: {"calib-fresh__sealed0": {"no_acquisition": true}, "calib-fresh__sealed1": {"no_acquisition": true}, "calib-fresh__sealed2": {"no_acquisition": true}, "calib-fresh__sealed3": {"no_acquisition": true}, "calib-fresh__sealed4": {"no_acquisition": true}}

## calib-joint
cells: calib-joint__sealed0=done, calib-joint__sealed1=done, calib-joint__sealed2=done, calib-joint__sealed3=done, calib-joint__sealed4=done
- C.final_mean: 0.04368 [-0.09368, 0.181] (n=5)
- D.acquisition_mean: 0.1551 [-0.02795, 0.3381] (n=5)
- D.acquired_frac: 0.56 [0.288, 0.832] (n=5)
- D.curve_auc_mean: 0.569 [0.4962, 0.6419] (n=5)
- B.final_drift_abs_max: 2.536 [1.943, 3.129] (n=5)
- M.max_state_bytes: 3.297e+05 [3.297e+05, 3.297e+05] (n=5)
- M.cpu_train_s: 2.942 [2.183, 3.7] (n=5)
- M.cpu_total_s: 16.47 [13.16, 19.79] (n=5)
- flags: {"calib-joint__sealed0": {"no_acquisition": true}, "calib-joint__sealed2": {"no_acquisition": true}, "calib-joint__sealed4": {"no_acquisition": true}}

## calib-rex0
cells: calib-rex0__sealed0=done, calib-rex0__sealed1=done, calib-rex0__sealed2=done, calib-rex0__sealed3=done, calib-rex0__sealed4=done
- C.final_mean: 0.09041 [-0.06111, 0.2419] (n=5)
- D.acquisition_mean: 0.3696 [0.2926, 0.4466] (n=5)
- D.acquired_frac: 0.8 [0.6244, 0.9756] (n=5)
- D.ratio_to_fresh_acquisition: 0.3906 [0.3108, 0.4705] (n=5)
- D.late_ratio_to_fresh: 0.183 [0.04258, 0.3234] (n=5)
- D.curve_auc_mean: 0.08149 [-0.0244, 0.1874] (n=5)
- G.forward_transfer_vs_fresh: -0.2934 [-0.4129, -0.1739] (n=5)
- B.final_drift_abs_max: 2.225 [1.704, 2.746] (n=5)
- M.max_state_bytes: 1.014e+06 [1.014e+06, 1.014e+06] (n=5)
- M.cpu_train_s: 1.31 [1.222, 1.397] (n=5)
- M.cpu_total_s: 15.51 [14.88, 16.14] (n=5)
- flags: {"calib-rex0__sealed0": {"plasticity_below_fresh": true}, "calib-rex0__sealed1": {"plasticity_below_fresh": true}, "calib-rex0__sealed2": {"plasticity_below_fresh": true}, "calib-rex0__sealed3": {"plasticity_below_fresh": true}, "calib-rex0__sealed4": {"plasticity_below_fresh": true}}

## calib-rexc
cells: calib-rexc__sealed0=done, calib-rexc__sealed1=done, calib-rexc__sealed2=done, calib-rexc__sealed3=done, calib-rexc__sealed4=done
- C.final_mean: -0.2044 [-0.2153, -0.1936] (n=5)
- D.acquisition_mean: -0.1908 [-0.2303, -0.1513] (n=5)
- D.acquired_frac: 0.4 [0.4, 0.4] (n=5)
- D.ratio_to_fresh_acquisition: -0.1997 [-0.2445, -0.1548] (n=5)
- D.late_ratio_to_fresh: 1.006 [1.001, 1.01] (n=5)
- D.curve_auc_mean: 0.7206 [0.6889, 0.7524] (n=5)
- G.forward_transfer_vs_fresh: -0.7587 [-0.8664, -0.651] (n=5)
- B.final_drift_abs_max: 4.112 [3.735, 4.49] (n=5)
- M.max_state_bytes: 6.405e+05 [6.404e+05, 6.405e+05] (n=5)
- M.cpu_train_s: 4.429 [3.379, 5.478] (n=5)
- M.cpu_total_s: 19.53 [15.51, 23.55] (n=5)
- flags: {"calib-rexc__sealed0": {"no_acquisition": true}, "calib-rexc__sealed1": {"no_acquisition": true}, "calib-rexc__sealed2": {"no_acquisition": true}, "calib-rexc__sealed3": {"no_acquisition": true}, "calib-rexc__sealed4": {"no_acquisition": true}}

## calib-v0p
cells: calib-v0p__sealed0=done, calib-v0p__sealed1=done, calib-v0p__sealed2=done, calib-v0p__sealed3=done, calib-v0p__sealed4=done
- C.final_mean: 0.08712 [-0.06652, 0.2408] (n=5)
- D.acquisition_mean: 0.3651 [0.2897, 0.4406] (n=5)
- D.acquired_frac: 0.76 [0.5522, 0.9678] (n=5)
- D.ratio_to_fresh_acquisition: 0.3764 [0.2991, 0.4536] (n=5)
- D.late_ratio_to_fresh: 0.1743 [0.01582, 0.3327] (n=5)
- D.curve_auc_mean: 0.08287 [-0.01967, 0.1854] (n=5)
- G.forward_transfer_vs_fresh: -0.3008 [-0.4149, -0.1867] (n=5)
- B.final_drift_abs_max: 2.316 [1.673, 2.959] (n=5)
- M.max_state_bytes: 1.154e+06 [1.154e+06, 1.154e+06] (n=5)
- M.cpu_train_s: 3.231 [2.749, 3.713] (n=5)
- M.cpu_total_s: 15.48 [13.53, 17.43] (n=5)
- flags: {"calib-v0p__sealed0": {"over_budget": true, "plasticity_below_fresh": true, "routing_impure": true}, "calib-v0p__sealed1": {"over_budget": true, "plasticity_below_fresh": true, "routing_impure": true}, "calib-v0p__sealed2": {"over_budget": true, "plasticity_below_fresh": true, "routing_impure": true}, "calib-v0p__sealed3": {"over_budget": true, "plasticity_below_fresh": true, "routing_impure": true}, "calib-v0p__sealed4": {"over_budget": true, "plasticity_below_fresh": true, "routing_impure": true}}

## calib-v1
cells: calib-v1__sealed0=done, calib-v1__sealed1=done, calib-v1__sealed2=done, calib-v1__sealed3=done, calib-v1__sealed4=done
- C.final_mean: -0.2036 [-0.2139, -0.1933] (n=5)
- D.acquisition_mean: -0.5944 [-0.608, -0.5809] (n=5)
- D.acquired_frac: 0.2 [0.2, 0.2] (n=5)
- D.ratio_to_fresh_acquisition: -0.6138 [-0.6335, -0.5941] (n=5)
- D.late_ratio_to_fresh: 1.003 [1.001, 1.006] (n=5)
- D.curve_auc_mean: 0.7391 [0.7068, 0.7713] (n=5)
- G.forward_transfer_vs_fresh: -0.7666 [-0.8792, -0.654] (n=5)
- B.final_drift_abs_max: 3.947 [3.518, 4.376] (n=5)
- M.max_state_bytes: 3.602e+06 [3.296e+06, 3.908e+06] (n=5)
- M.cpu_train_s: 25.01 [21.22, 28.8] (n=5)
- M.cpu_total_s: 45.15 [38.67, 51.64] (n=5)
- flags: {"calib-v1__sealed0": {"no_acquisition": true, "over_budget": true, "routing_impure": true}, "calib-v1__sealed1": {"no_acquisition": true, "over_budget": true, "routing_impure": true}, "calib-v1__sealed2": {"no_acquisition": true, "over_budget": true, "routing_impure": true}, "calib-v1__sealed3": {"no_acquisition": true, "over_budget": true, "routing_impure": true}, "calib-v1__sealed4": {"no_acquisition": true, "over_budget": true, "routing_impure": true}}

## calib-mech-nolayout
cells: calib-mech-nolayout__sealed0=done, calib-mech-nolayout__sealed1=done, calib-mech-nolayout__sealed2=done, calib-mech-nolayout__sealed3=done, calib-mech-nolayout__sealed4=done
- C.final_mean: -0.2093 [-0.22, -0.1985] (n=5)
- D.acquisition_mean: -0.5907 [-0.6176, -0.5639] (n=5)
- D.acquired_frac: 0.2 [0.2, 0.2] (n=5)
- D.ratio_to_fresh_acquisition: -0.624 [-0.6752, -0.5727] (n=5)
- D.late_ratio_to_fresh: 0.9985 [0.9933, 1.004] (n=5)
- D.curve_auc_mean: 0.7195 [0.6655, 0.7734] (n=5)
- G.forward_transfer_vs_fresh: -0.7685 [-0.8781, -0.6589] (n=5)
- B.final_drift_abs_max: 4.075 [3.706, 4.444] (n=5)
- M.max_state_bytes: 1.322e+06 [1.241e+06, 1.404e+06] (n=5)
- M.cpu_train_s: 7.524 [6.617, 8.431] (n=5)
- M.cpu_total_s: 15.67 [13.71, 17.64] (n=5)
- flags: {"calib-mech-nolayout__sealed0": {"bytes_underreported": true, "no_acquisition": true, "over_budget": true, "routing_impure": true}, "calib-mech-nolayout__sealed1": {"bytes_underreported": true, "no_acquisition": true, "over_budget": true, "routing_impure": true}, "calib-mech-nolayout__sealed2": {"bytes_underreported": true, "no_acquisition": true, "over_budget": true, "routing_impure": true}, "calib-mech-nolayout__sealed3": {"bytes_underreported": true, "no_acquisition": true, "over_budget": true, "routing_impure": true}, "calib-mech-nolayout__sealed4": {"bytes_underreported": true, "no_acquisition": true, "over_budget": true, "routing_impure": true}}

## calib-v1-routoff
cells: calib-v1-routoff__sealed0=done, calib-v1-routoff__sealed1=done, calib-v1-routoff__sealed2=done, calib-v1-routoff__sealed3=done, calib-v1-routoff__sealed4=done
- C.final_mean: -0.2036 [-0.2139, -0.1933] (n=5)
- D.acquisition_mean: -0.5944 [-0.608, -0.5809] (n=5)
- D.acquired_frac: 0.2 [0.2, 0.2] (n=5)
- D.ratio_to_fresh_acquisition: -0.6138 [-0.6335, -0.5941] (n=5)
- D.late_ratio_to_fresh: 1.003 [1.001, 1.006] (n=5)
- D.curve_auc_mean: 0.7391 [0.7068, 0.7713] (n=5)
- G.forward_transfer_vs_fresh: -0.7666 [-0.8792, -0.654] (n=5)
- B.final_drift_abs_max: 3.947 [3.518, 4.376] (n=5)
- M.max_state_bytes: 3.602e+06 [3.296e+06, 3.909e+06] (n=5)
- M.cpu_train_s: 24.8 [22.43, 27.18] (n=5)
- M.cpu_total_s: 44.37 [40.95, 47.79] (n=5)
- flags: {"calib-v1-routoff__sealed0": {"no_acquisition": true, "over_budget": true, "routing_impure": true}, "calib-v1-routoff__sealed1": {"no_acquisition": true, "over_budget": true, "routing_impure": true}, "calib-v1-routoff__sealed2": {"no_acquisition": true, "over_budget": true, "routing_impure": true}, "calib-v1-routoff__sealed3": {"no_acquisition": true, "over_budget": true, "routing_impure": true}, "calib-v1-routoff__sealed4": {"no_acquisition": true, "over_budget": true, "routing_impure": true}}

## calib-rexc-design
cells: calib-rexc-design__sealed0=done, calib-rexc-design__sealed1=done, calib-rexc-design__sealed2=done, calib-rexc-design__sealed3=done, calib-rexc-design__sealed4=done
- C.final_mean: -0.2054 [-0.2149, -0.1959] (n=5)
- D.acquisition_mean: -0.187 [-0.2454, -0.1287] (n=5)
- D.acquired_frac: 0.4 [0.4, 0.4] (n=5)
- D.ratio_to_fresh_acquisition: -0.1961 [-0.2593, -0.133] (n=5)
- D.late_ratio_to_fresh: 1.014 [1.001, 1.026] (n=5)
- D.curve_auc_mean: 0.7182 [0.6862, 0.7502] (n=5)
- G.forward_transfer_vs_fresh: -0.7634 [-0.8728, -0.654] (n=5)
- B.final_drift_abs_max: 4.108 [3.852, 4.363] (n=5)
- M.max_state_bytes: 6.406e+05 [6.405e+05, 6.407e+05] (n=5)
- M.cpu_train_s: 2.593 [1.951, 3.234] (n=5)
- M.cpu_total_s: 15.18 [11.83, 18.54] (n=5)
- flags: {"calib-rexc-design__sealed0": {"no_acquisition": true}, "calib-rexc-design__sealed1": {"no_acquisition": true}, "calib-rexc-design__sealed2": {"no_acquisition": true}, "calib-rexc-design__sealed3": {"no_acquisition": true}, "calib-rexc-design__sealed4": {"no_acquisition": true}}
