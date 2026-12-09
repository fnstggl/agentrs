# R6-CONF-EB6 summary (generated from metrics.json files by clr.evalx.runner summarize)

Mean [95% t-interval] over completed seeds; per-seed values in SUMMARY.json. Cells without DONE.json are not included and are listed as missing/failed.

## 1M-replay
cells: 1M-replay__sealed0=done, 1M-replay__sealed1=done, 1M-replay__sealed2=done, 1M-replay__sealed3=done, 1M-replay__sealed4=done, 1M-replay__sealed5=done, 1M-replay__sealed6=done, 1M-replay__sealed7=done, 1M-replay__sealed8=done, 1M-replay__sealed9=done
- C.final_mean: 0.09963 [-0.009982, 0.2092] (n=10)
- D.acquisition_mean: 0.5856 [0.5213, 0.6498] (n=10)
- D.acquired_frac: 0.96 [0.8997, 1.02] (n=10)
- D.ratio_to_fresh_acquisition: 0.663 [0.605, 0.7209] (n=10)
- D.late_ratio_to_fresh: 0.7895 [0.7372, 0.8417] (n=10)
- D.curve_auc_mean: 0.4928 [0.4363, 0.5494] (n=10)
- G.forward_transfer_vs_fresh: 0.2561 [0.05702, 0.4552] (n=10)
- B.final_drift_abs_max: 2.802 [2.44, 3.164] (n=10)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=10)
- M.cpu_train_s: 0.7024 [0.6333, 0.7715] (n=10)
- M.cpu_total_s: 12.07 [10.88, 13.25] (n=10)
- flags: {"1M-replay__sealed0": {"plasticity_below_fresh": true}, "1M-replay__sealed1": {"plasticity_below_fresh": true}, "1M-replay__sealed2": {"plasticity_below_fresh": true}, "1M-replay__sealed3": {"plasticity_below_fresh": true}, "1M-replay__sealed4": {"plasticity_below_fresh": true}, "1M-replay__sealed5": {"plasticity_below_fresh": true}, "1M-replay__sealed6": {"plasticity_below_fresh": true}, "1M-replay__sealed7": {"plasticity_below_fresh": true}, "1M-replay__sealed8": {"plasticity_below_fresh": true}, "1M-replay__sealed9": {"plasticity_below_fresh": true}}

## 1M-derpp
cells: 1M-derpp__sealed0=done, 1M-derpp__sealed1=done, 1M-derpp__sealed2=done, 1M-derpp__sealed3=done, 1M-derpp__sealed4=done, 1M-derpp__sealed5=done, 1M-derpp__sealed6=done, 1M-derpp__sealed7=done, 1M-derpp__sealed8=done, 1M-derpp__sealed9=done
- C.final_mean: 0.01996 [-0.1072, 0.1471] (n=10)
- D.acquisition_mean: -0.01908 [-0.1462, 0.1081] (n=10)
- D.acquired_frac: 0.34 [0.2043, 0.4757] (n=10)
- D.ratio_to_fresh_acquisition: -0.0228 [-0.1643, 0.1187] (n=10)
- D.late_ratio_to_fresh: 0.8877 [0.8579, 0.9175] (n=10)
- D.curve_auc_mean: 0.5871 [0.5476, 0.6266] (n=10)
- G.forward_transfer_vs_fresh: 0.1556 [-0.05031, 0.3615] (n=10)
- B.final_drift_abs_max: 2.993 [2.467, 3.519] (n=10)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=10)
- M.cpu_train_s: 3.028 [2.777, 3.28] (n=10)
- M.cpu_total_s: 13.71 [12.65, 14.76] (n=10)
- flags: {"1M-derpp__sealed0": {"no_acquisition": true, "plasticity_below_fresh": true}, "1M-derpp__sealed1": {"no_acquisition": true, "plasticity_below_fresh": true}, "1M-derpp__sealed2": {"plasticity_below_fresh": true}, "1M-derpp__sealed3": {"no_acquisition": true, "plasticity_below_fresh": true}, "1M-derpp__sealed4": {"plasticity_below_fresh": true}, "1M-derpp__sealed5": {"no_acquisition": true, "plasticity_below_fresh": true}, "1M-derpp__sealed6": {"no_acquisition": true, "plasticity_below_fresh": true}, "1M-derpp__sealed7": {"plasticity_below_fresh": true}, "1M-derpp__sealed8": {"no_acquisition": true, "plasticity_below_fresh": true}, "1M-derpp__sealed9": {"no_acquisition": true, "plasticity_below_fresh": true}}

## 1M-ridge
cells: 1M-ridge__sealed0=done, 1M-ridge__sealed1=done, 1M-ridge__sealed2=done, 1M-ridge__sealed3=done, 1M-ridge__sealed4=done, 1M-ridge__sealed5=done, 1M-ridge__sealed6=done, 1M-ridge__sealed7=done, 1M-ridge__sealed8=done, 1M-ridge__sealed9=done
- C.final_mean: 0.2509 [0.1624, 0.3393] (n=10)
- D.acquisition_mean: 0.484 [0.4238, 0.5442] (n=10)
- D.acquired_frac: 0.9 [0.8246, 0.9754] (n=10)
- D.ratio_to_fresh_acquisition: 0.5146 [0.4527, 0.5766] (n=10)
- D.late_ratio_to_fresh: 0.3659 [0.2493, 0.4824] (n=10)
- D.curve_auc_mean: 0.2355 [0.1552, 0.3158] (n=10)
- G.forward_transfer_vs_fresh: -0.1697 [-0.2634, -0.07604] (n=10)
- B.final_drift_abs_max: 1.975 [1.815, 2.134] (n=10)
- M.max_state_bytes: 1.043e+06 [1.043e+06, 1.043e+06] (n=10)
- M.cpu_train_s: 0.2985 [0.2699, 0.3271] (n=10)
- M.cpu_total_s: 7.964 [7.234, 8.694] (n=10)
- flags: {"1M-ridge__sealed0": {"plasticity_below_fresh": true}, "1M-ridge__sealed1": {"plasticity_below_fresh": true}, "1M-ridge__sealed2": {"plasticity_below_fresh": true}, "1M-ridge__sealed3": {"plasticity_below_fresh": true}, "1M-ridge__sealed4": {"plasticity_below_fresh": true}, "1M-ridge__sealed5": {"plasticity_below_fresh": true}, "1M-ridge__sealed6": {"plasticity_below_fresh": true}, "1M-ridge__sealed7": {"plasticity_below_fresh": true}, "1M-ridge__sealed8": {"plasticity_below_fresh": true}, "1M-ridge__sealed9": {"plasticity_below_fresh": true}}

## 1M-ridge_disc
cells: 1M-ridge_disc__sealed0=done, 1M-ridge_disc__sealed1=done, 1M-ridge_disc__sealed2=done, 1M-ridge_disc__sealed3=done, 1M-ridge_disc__sealed4=done, 1M-ridge_disc__sealed5=done, 1M-ridge_disc__sealed6=done, 1M-ridge_disc__sealed7=done, 1M-ridge_disc__sealed8=done, 1M-ridge_disc__sealed9=done
- C.final_mean: -0.1361 [-0.2263, -0.04599] (n=10)
- D.acquisition_mean: 0.7366 [0.6912, 0.7819] (n=10)
- D.acquired_frac: 0.98 [0.9348, 1.025] (n=10)
- D.ratio_to_fresh_acquisition: 0.7566 [0.7131, 0.8] (n=10)
- D.late_ratio_to_fresh: 0.9995 [0.9987, 1] (n=10)
- D.curve_auc_mean: 0.6158 [0.5822, 0.6495] (n=10)
- G.forward_transfer_vs_fresh: -0.7469 [-0.8344, -0.6594] (n=10)
- B.final_drift_abs_max: 4.447 [3.98, 4.914] (n=10)
- M.max_state_bytes: 1.043e+06 [1.043e+06, 1.043e+06] (n=10)
- M.cpu_train_s: 0.3078 [0.2817, 0.3339] (n=10)
- M.cpu_total_s: 8.498 [7.812, 9.184] (n=10)

## 1M-knn
cells: 1M-knn__sealed0=done, 1M-knn__sealed1=done, 1M-knn__sealed2=done, 1M-knn__sealed3=done, 1M-knn__sealed4=done, 1M-knn__sealed5=done, 1M-knn__sealed6=done, 1M-knn__sealed7=done, 1M-knn__sealed8=done, 1M-knn__sealed9=done
- C.final_mean: 0.2331 [0.1437, 0.3226] (n=10)
- D.acquisition_mean: 0.4622 [0.4017, 0.5226] (n=10)
- D.acquired_frac: 0.88 [0.78, 0.98] (n=10)
- D.ratio_to_fresh_acquisition: 0.4931 [0.4296, 0.5566] (n=10)
- D.late_ratio_to_fresh: 0.3457 [0.2139, 0.4775] (n=10)
- D.curve_auc_mean: 0.2223 [0.1418, 0.3027] (n=10)
- G.forward_transfer_vs_fresh: -0.1593 [-0.2628, -0.05588] (n=10)
- B.final_drift_abs_max: 2.06 [1.82, 2.301] (n=10)
- M.max_state_bytes: 1.045e+06 [1.045e+06, 1.045e+06] (n=10)
- M.cpu_train_s: 0.04891 [0.04392, 0.05391] (n=10)
- M.cpu_total_s: 5.679 [5.198, 6.16] (n=10)
- flags: {"1M-knn__sealed0": {"plasticity_below_fresh": true}, "1M-knn__sealed1": {"plasticity_below_fresh": true}, "1M-knn__sealed2": {"plasticity_below_fresh": true}, "1M-knn__sealed3": {"plasticity_below_fresh": true}, "1M-knn__sealed4": {"plasticity_below_fresh": true}, "1M-knn__sealed5": {"plasticity_below_fresh": true}, "1M-knn__sealed6": {"plasticity_below_fresh": true}, "1M-knn__sealed7": {"plasticity_below_fresh": true}, "1M-knn__sealed8": {"plasticity_below_fresh": true}, "1M-knn__sealed9": {"plasticity_below_fresh": true}}

## 4M-replay
cells: 4M-replay__sealed0=done, 4M-replay__sealed1=done, 4M-replay__sealed2=done, 4M-replay__sealed3=done, 4M-replay__sealed4=done, 4M-replay__sealed5=done, 4M-replay__sealed6=done, 4M-replay__sealed7=done, 4M-replay__sealed8=done, 4M-replay__sealed9=done
- C.final_mean: 0.09963 [-0.009982, 0.2092] (n=10)
- D.acquisition_mean: 0.5856 [0.5213, 0.6498] (n=10)
- D.acquired_frac: 0.96 [0.8997, 1.02] (n=10)
- D.ratio_to_fresh_acquisition: 0.663 [0.605, 0.7209] (n=10)
- D.late_ratio_to_fresh: 0.7895 [0.7372, 0.8417] (n=10)
- D.curve_auc_mean: 0.4928 [0.4363, 0.5494] (n=10)
- G.forward_transfer_vs_fresh: 0.2561 [0.05702, 0.4552] (n=10)
- B.final_drift_abs_max: 2.802 [2.44, 3.164] (n=10)
- M.max_state_bytes: 4.186e+06 [4.186e+06, 4.186e+06] (n=10)
- M.cpu_train_s: 0.6616 [0.5993, 0.7239] (n=10)
- M.cpu_total_s: 12.61 [11.28, 13.95] (n=10)
- flags: {"4M-replay__sealed0": {"plasticity_below_fresh": true}, "4M-replay__sealed1": {"plasticity_below_fresh": true}, "4M-replay__sealed2": {"plasticity_below_fresh": true}, "4M-replay__sealed3": {"plasticity_below_fresh": true}, "4M-replay__sealed4": {"plasticity_below_fresh": true}, "4M-replay__sealed5": {"plasticity_below_fresh": true}, "4M-replay__sealed6": {"plasticity_below_fresh": true}, "4M-replay__sealed7": {"plasticity_below_fresh": true}, "4M-replay__sealed8": {"plasticity_below_fresh": true}, "4M-replay__sealed9": {"plasticity_below_fresh": true}}

## 4M-derpp
cells: 4M-derpp__sealed0=done, 4M-derpp__sealed1=done, 4M-derpp__sealed2=done, 4M-derpp__sealed3=done, 4M-derpp__sealed4=done, 4M-derpp__sealed5=done, 4M-derpp__sealed6=done, 4M-derpp__sealed7=done, 4M-derpp__sealed8=done, 4M-derpp__sealed9=done
- C.final_mean: 0.01996 [-0.1072, 0.1471] (n=10)
- D.acquisition_mean: -0.01908 [-0.1462, 0.1081] (n=10)
- D.acquired_frac: 0.34 [0.2043, 0.4757] (n=10)
- D.ratio_to_fresh_acquisition: -0.0228 [-0.1643, 0.1187] (n=10)
- D.late_ratio_to_fresh: 0.8877 [0.8579, 0.9175] (n=10)
- D.curve_auc_mean: 0.5871 [0.5476, 0.6266] (n=10)
- G.forward_transfer_vs_fresh: 0.1556 [-0.05031, 0.3615] (n=10)
- B.final_drift_abs_max: 2.993 [2.467, 3.519] (n=10)
- M.max_state_bytes: 4.182e+06 [4.182e+06, 4.182e+06] (n=10)
- M.cpu_train_s: 3.07 [2.751, 3.389] (n=10)
- M.cpu_total_s: 14.92 [13.43, 16.41] (n=10)
- flags: {"4M-derpp__sealed0": {"no_acquisition": true, "plasticity_below_fresh": true}, "4M-derpp__sealed1": {"no_acquisition": true, "plasticity_below_fresh": true}, "4M-derpp__sealed2": {"plasticity_below_fresh": true}, "4M-derpp__sealed3": {"no_acquisition": true, "plasticity_below_fresh": true}, "4M-derpp__sealed4": {"plasticity_below_fresh": true}, "4M-derpp__sealed5": {"no_acquisition": true, "plasticity_below_fresh": true}, "4M-derpp__sealed6": {"no_acquisition": true, "plasticity_below_fresh": true}, "4M-derpp__sealed7": {"plasticity_below_fresh": true}, "4M-derpp__sealed8": {"no_acquisition": true, "plasticity_below_fresh": true}, "4M-derpp__sealed9": {"no_acquisition": true, "plasticity_below_fresh": true}}

## 4M-ridge
cells: 4M-ridge__sealed0=done, 4M-ridge__sealed1=done, 4M-ridge__sealed2=done, 4M-ridge__sealed3=done, 4M-ridge__sealed4=done, 4M-ridge__sealed5=done, 4M-ridge__sealed6=done, 4M-ridge__sealed7=done, 4M-ridge__sealed8=done, 4M-ridge__sealed9=done
- C.final_mean: 0.2512 [0.1629, 0.3395] (n=10)
- D.acquisition_mean: 0.49 [0.4306, 0.5493] (n=10)
- D.acquired_frac: 0.9 [0.8246, 0.9754] (n=10)
- D.ratio_to_fresh_acquisition: 0.5098 [0.4485, 0.5712] (n=10)
- D.late_ratio_to_fresh: 0.3593 [0.2392, 0.4794] (n=10)
- D.curve_auc_mean: 0.238 [0.1583, 0.3177] (n=10)
- G.forward_transfer_vs_fresh: -0.1767 [-0.2695, -0.08394] (n=10)
- B.final_drift_abs_max: 2.064 [1.906, 2.223] (n=10)
- M.max_state_bytes: 4.182e+06 [4.182e+06, 4.182e+06] (n=10)
- M.cpu_train_s: 1.223 [1.127, 1.318] (n=10)
- M.cpu_total_s: 15.08 [13.67, 16.49] (n=10)
- flags: {"4M-ridge__sealed0": {"plasticity_below_fresh": true}, "4M-ridge__sealed1": {"plasticity_below_fresh": true}, "4M-ridge__sealed2": {"plasticity_below_fresh": true}, "4M-ridge__sealed3": {"plasticity_below_fresh": true}, "4M-ridge__sealed4": {"plasticity_below_fresh": true}, "4M-ridge__sealed5": {"plasticity_below_fresh": true}, "4M-ridge__sealed6": {"plasticity_below_fresh": true}, "4M-ridge__sealed7": {"plasticity_below_fresh": true}, "4M-ridge__sealed8": {"plasticity_below_fresh": true}, "4M-ridge__sealed9": {"plasticity_below_fresh": true}}

## 4M-ridge_disc
cells: 4M-ridge_disc__sealed0=done, 4M-ridge_disc__sealed1=done, 4M-ridge_disc__sealed2=done, 4M-ridge_disc__sealed3=done, 4M-ridge_disc__sealed4=done, 4M-ridge_disc__sealed5=done, 4M-ridge_disc__sealed6=done, 4M-ridge_disc__sealed7=done, 4M-ridge_disc__sealed8=done, 4M-ridge_disc__sealed9=done
- C.final_mean: -0.1297 [-0.2246, -0.03494] (n=10)
- D.acquisition_mean: 0.7564 [0.7183, 0.7945] (n=10)
- D.acquired_frac: 1 [1, 1] (n=10)
- D.ratio_to_fresh_acquisition: 0.7696 [0.7317, 0.8075] (n=10)
- D.late_ratio_to_fresh: 0.9971 [0.9958, 0.9983] (n=10)
- D.curve_auc_mean: 0.5642 [0.5268, 0.6015] (n=10)
- G.forward_transfer_vs_fresh: -0.7464 [-0.8325, -0.6602] (n=10)
- B.final_drift_abs_max: 4.426 [3.988, 4.864] (n=10)
- M.max_state_bytes: 4.182e+06 [4.182e+06, 4.182e+06] (n=10)
- M.cpu_train_s: 0.907 [0.8561, 0.9578] (n=10)
- M.cpu_total_s: 13.44 [12.13, 14.75] (n=10)

## 4M-knn
cells: 4M-knn__sealed0=done, 4M-knn__sealed1=done, 4M-knn__sealed2=done, 4M-knn__sealed3=done, 4M-knn__sealed4=done, 4M-knn__sealed5=done, 4M-knn__sealed6=done, 4M-knn__sealed7=done, 4M-knn__sealed8=done, 4M-knn__sealed9=done
- C.final_mean: 0.2331 [0.1437, 0.3226] (n=10)
- D.acquisition_mean: 0.4622 [0.4017, 0.5226] (n=10)
- D.acquired_frac: 0.88 [0.78, 0.98] (n=10)
- D.ratio_to_fresh_acquisition: 0.4931 [0.4296, 0.5566] (n=10)
- D.late_ratio_to_fresh: 0.3457 [0.2139, 0.4775] (n=10)
- D.curve_auc_mean: 0.2223 [0.1418, 0.3027] (n=10)
- G.forward_transfer_vs_fresh: -0.1593 [-0.2628, -0.05588] (n=10)
- B.final_drift_abs_max: 2.06 [1.82, 2.301] (n=10)
- M.max_state_bytes: 4.18e+06 [4.18e+06, 4.18e+06] (n=10)
- M.cpu_train_s: 0.05192 [0.04728, 0.05655] (n=10)
- M.cpu_total_s: 6.645 [6.129, 7.161] (n=10)
- flags: {"4M-knn__sealed0": {"plasticity_below_fresh": true}, "4M-knn__sealed1": {"plasticity_below_fresh": true}, "4M-knn__sealed2": {"plasticity_below_fresh": true}, "4M-knn__sealed3": {"plasticity_below_fresh": true}, "4M-knn__sealed4": {"plasticity_below_fresh": true}, "4M-knn__sealed5": {"plasticity_below_fresh": true}, "4M-knn__sealed6": {"plasticity_below_fresh": true}, "4M-knn__sealed7": {"plasticity_below_fresh": true}, "4M-knn__sealed8": {"plasticity_below_fresh": true}, "4M-knn__sealed9": {"plasticity_below_fresh": true}}

## cand-v1
cells: cand-v1__sealed0=done, cand-v1__sealed1=done, cand-v1__sealed2=done, cand-v1__sealed3=done, cand-v1__sealed4=done, cand-v1__sealed5=done, cand-v1__sealed6=done, cand-v1__sealed7=done, cand-v1__sealed8=done, cand-v1__sealed9=done
- C.final_mean: -0.1396 [-0.2239, -0.05534] (n=10)
- D.acquisition_mean: -0.5069 [-0.6018, -0.4119] (n=10)
- D.acquired_frac: 0.2 [0.2, 0.2] (n=10)
- D.ratio_to_fresh_acquisition: -0.5212 [-0.6186, -0.4239] (n=10)
- D.late_ratio_to_fresh: 1.006 [1.002, 1.009] (n=10)
- D.curve_auc_mean: 0.7468 [0.7143, 0.7792] (n=10)
- G.forward_transfer_vs_fresh: -0.7453 [-0.8318, -0.6588] (n=10)
- B.final_drift_abs_max: 4.059 [3.719, 4.4] (n=10)
- M.max_state_bytes: 3.768e+06 [3.432e+06, 4.104e+06] (n=10)
- M.cpu_train_s: 23.19 [20.23, 26.15] (n=10)
- M.cpu_total_s: 41.9 [36.7, 47.1] (n=10)
- flags: {"cand-v1__sealed0": {"no_acquisition": true, "routing_impure": true}, "cand-v1__sealed1": {"no_acquisition": true, "routing_impure": true}, "cand-v1__sealed2": {"no_acquisition": true, "routing_impure": true}, "cand-v1__sealed3": {"no_acquisition": true, "routing_impure": true}, "cand-v1__sealed4": {"no_acquisition": true, "over_budget": true, "routing_impure": true}, "cand-v1__sealed5": {"no_acquisition": true, "routing_impure": true}, "cand-v1__sealed6": {"no_acquisition": true, "over_budget": true, "routing_impure": true}, "cand-v1__sealed7": {"no_acquisition": true, "routing_impure": true}, "cand-v1__sealed8": {"no_acquisition": true, "routing_impure": true}, "cand-v1__sealed9": {"no_acquisition": true, "routing_impure": true}}

## cand-rexc-1M
cells: cand-rexc-1M__sealed0=done, cand-rexc-1M__sealed1=done, cand-rexc-1M__sealed2=done, cand-rexc-1M__sealed3=done, cand-rexc-1M__sealed4=done, cand-rexc-1M__sealed5=done, cand-rexc-1M__sealed6=done, cand-rexc-1M__sealed7=done, cand-rexc-1M__sealed8=done, cand-rexc-1M__sealed9=done
- C.final_mean: -0.1429 [-0.2285, -0.0572] (n=10)
- D.acquisition_mean: -0.02688 [-0.1463, 0.09254] (n=10)
- D.acquired_frac: 0.46 [0.3909, 0.5291] (n=10)
- D.ratio_to_fresh_acquisition: -0.0277 [-0.1515, 0.09612] (n=10)
- D.late_ratio_to_fresh: 1.01 [1.006, 1.013] (n=10)
- D.curve_auc_mean: 0.7346 [0.7142, 0.7549] (n=10)
- G.forward_transfer_vs_fresh: -0.7397 [-0.829, -0.6503] (n=10)
- B.final_drift_abs_max: 4.26 [3.911, 4.609] (n=10)
- M.max_state_bytes: 6.404e+05 [6.403e+05, 6.405e+05] (n=10)
- M.cpu_train_s: 3.749 [3.425, 4.073] (n=10)
- M.cpu_total_s: 17.01 [15.7, 18.33] (n=10)
- flags: {"cand-rexc-1M__sealed0": {"no_acquisition": true}, "cand-rexc-1M__sealed1": {"no_acquisition": true}, "cand-rexc-1M__sealed2": {"no_acquisition": true}, "cand-rexc-1M__sealed4": {"no_acquisition": true}, "cand-rexc-1M__sealed6": {"no_acquisition": true}, "cand-rexc-1M__sealed8": {"no_acquisition": true}, "cand-rexc-1M__sealed9": {"no_acquisition": true}}

## cand-rexc-4M
cells: cand-rexc-4M__sealed0=done, cand-rexc-4M__sealed1=done, cand-rexc-4M__sealed2=done, cand-rexc-4M__sealed3=done, cand-rexc-4M__sealed4=done, cand-rexc-4M__sealed5=done, cand-rexc-4M__sealed6=done, cand-rexc-4M__sealed7=done, cand-rexc-4M__sealed8=done, cand-rexc-4M__sealed9=done
- C.final_mean: -0.1393 [-0.2256, -0.05308] (n=10)
- D.acquisition_mean: -0.0512 [-0.227, 0.1246] (n=10)
- D.acquired_frac: 0.44 [0.3495, 0.5305] (n=10)
- D.ratio_to_fresh_acquisition: -0.05317 [-0.2351, 0.1287] (n=10)
- D.late_ratio_to_fresh: 1.003 [1, 1.005] (n=10)
- D.curve_auc_mean: 0.7471 [0.7285, 0.7658] (n=10)
- G.forward_transfer_vs_fresh: -0.7401 [-0.827, -0.6531] (n=10)
- B.final_drift_abs_max: 4.29 [3.974, 4.605] (n=10)
- M.max_state_bytes: 2.757e+06 [2.757e+06, 2.757e+06] (n=10)
- M.cpu_train_s: 6.294 [5.796, 6.791] (n=10)
- M.cpu_total_s: 20.06 [18.7, 21.41] (n=10)
- flags: {"cand-rexc-4M__sealed0": {"no_acquisition": true}, "cand-rexc-4M__sealed1": {"no_acquisition": true}, "cand-rexc-4M__sealed2": {"no_acquisition": true}, "cand-rexc-4M__sealed4": {"no_acquisition": true}, "cand-rexc-4M__sealed6": {"no_acquisition": true}, "cand-rexc-4M__sealed8": {"no_acquisition": true}, "cand-rexc-4M__sealed9": {"no_acquisition": true}}
