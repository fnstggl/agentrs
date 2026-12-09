# R5-SCREEN-EB5 summary (generated from metrics.json files by clr.evalx.runner summarize)

Mean [95% t-interval] over completed seeds; per-seed values in SUMMARY.json. Cells without DONE.json are not included and are listed as missing/failed.

## history-replay
cells: history-replay__sealed0=done, history-replay__sealed1=done, history-replay__sealed2=done, history-replay__sealed3=done, history-replay__sealed4=done
- C.forgetting_mean: 0.04729 [-0.01164, 0.1062] (n=5)
- C.forgetting_worst: 0.08523 [-0.02828, 0.1987] (n=5)
- C.forgetting_worst_transient: 0.4427 [0.1903, 0.6951] (n=5)
- C.bwt: 0.4782 [0.3238, 0.6325] (n=5)
- C.final_mean: 0.6868 [0.5712, 0.8025] (n=5)
- D.acquisition_mean: 0.2087 [-0.03169, 0.449] (n=5)
- D.acquired_frac: 0.5 [0.06101, 0.939] (n=5)
- D.curve_auc_mean: 0.02484 [-0.4767, 0.5264] (n=5)
- G.forward_transfer_vs_fresh: 0.6903 [0.02767, 1.353] (n=5)
- B.final_drift_abs_max: 2.485 [2.165, 2.805] (n=5)
- H.per_query.rate: 0.2979 [0.2386, 0.3573] (n=5)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=5)
- M.cpu_train_s: 2.482 [2.024, 2.94] (n=5)
- M.cpu_total_s: 13.82 [11.64, 16] (n=5)
- flags: {"history-replay__sealed1": {"forgetting_above_L3": true, "no_acquisition": true}, "history-replay__sealed2": {"forgetting_above_L3": true}, "history-replay__sealed3": {"forgetting_above_L3": true}, "history-replay__sealed4": {"forgetting_above_L3": true}}

## history-derpp
cells: history-derpp__sealed0=done, history-derpp__sealed1=done, history-derpp__sealed2=done, history-derpp__sealed3=done, history-derpp__sealed4=done
- C.forgetting_mean: 0.07675 [0.03238, 0.1211] (n=5)
- C.forgetting_worst: 0.1524 [0.06095, 0.2439] (n=5)
- C.forgetting_worst_transient: 0.3453 [0.1792, 0.5114] (n=5)
- C.bwt: 0.4539 [0.2878, 0.6201] (n=5)
- C.final_mean: 0.6745 [0.5621, 0.7869] (n=5)
- D.acquisition_mean: 0.2206 [-0.03457, 0.4757] (n=5)
- D.acquired_frac: 0.5 [0.06101, 0.939] (n=5)
- D.curve_auc_mean: 0.003932 [-0.5135, 0.5213] (n=5)
- G.forward_transfer_vs_fresh: 0.6028 [-0.1135, 1.319] (n=5)
- B.final_drift_abs_max: 2.261 [1.833, 2.688] (n=5)
- H.per_query.rate: 0.3005 [0.2588, 0.3423] (n=5)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=5)
- M.cpu_train_s: 3.885 [2.705, 5.064] (n=5)
- M.cpu_total_s: 15.1 [10.43, 19.77] (n=5)
- flags: {"history-derpp__sealed0": {"forgetting_above_L3": true}, "history-derpp__sealed1": {"forgetting_above_L3": true, "no_acquisition": true}, "history-derpp__sealed2": {"forgetting_above_L3": true}, "history-derpp__sealed3": {"forgetting_above_L3": true}, "history-derpp__sealed4": {"forgetting_above_L3": true}}

## history-ridge
cells: history-ridge__sealed0=done, history-ridge__sealed1=done, history-ridge__sealed2=done, history-ridge__sealed3=done, history-ridge__sealed4=done
- C.forgetting_mean: 0.04929 [0.0001253, 0.09845] (n=5)
- C.forgetting_worst: 0.09321 [-0.00696, 0.1934] (n=5)
- C.forgetting_worst_transient: 0.1526 [0.0713, 0.2338] (n=5)
- C.bwt: 0.3749 [0.1625, 0.5872] (n=5)
- C.final_mean: 0.489 [0.2016, 0.7764] (n=5)
- D.acquisition_mean: 0.1141 [-0.3838, 0.6121] (n=5)
- D.acquired_frac: 0.6 [0.08057, 1.119] (n=5)
- D.ratio_to_fresh_acquisition: 2.879 [n<2: no interval] (n=1)
- D.late_ratio_to_fresh: 2.879 [n<2: no interval] (n=1)
- D.curve_auc_mean: 0.1892 [-0.1136, 0.4921] (n=5)
- G.forward_transfer_vs_fresh: 0.07481 [-0.4901, 0.6398] (n=5)
- B.final_drift_abs_max: 1.93 [1.374, 2.486] (n=5)
- H.per_query.rate: 0.3542 [0.3212, 0.3871] (n=5)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=5)
- M.cpu_train_s: 0.2537 [0.1815, 0.3259] (n=5)
- M.cpu_total_s: 7.086 [5.439, 8.733] (n=5)
- flags: {"history-ridge__sealed1": {"forgetting_above_L3": true, "no_acquisition": true}, "history-ridge__sealed2": {"forgetting_above_L3": true}, "history-ridge__sealed3": {"forgetting_above_L3": true}, "history-ridge__sealed4": {"forgetting_above_L3": true}}

## history-ridge_disc
cells: history-ridge_disc__sealed0=done, history-ridge_disc__sealed1=done, history-ridge_disc__sealed2=done, history-ridge_disc__sealed3=done, history-ridge_disc__sealed4=done
- C.forgetting_mean: 0.1749 [0.03188, 0.318] (n=5)
- C.forgetting_worst: 0.2959 [0.01493, 0.5769] (n=5)
- C.forgetting_worst_transient: 0.4473 [0.161, 0.7337] (n=5)
- C.bwt: 0.1913 [0.07042, 0.3123] (n=5)
- C.final_mean: 0.4521 [0.1692, 0.7349] (n=5)
- D.acquisition_mean: 0.2607 [-0.1231, 0.6445] (n=5)
- D.acquired_frac: 0.6 [0.08057, 1.119] (n=5)
- D.ratio_to_fresh_acquisition: 2.892 [n<2: no interval] (n=1)
- D.late_ratio_to_fresh: 2.892 [n<2: no interval] (n=1)
- D.curve_auc_mean: 0.2446 [-0.07804, 0.5673] (n=5)
- G.forward_transfer_vs_fresh: 0.1266 [-0.4546, 0.7078] (n=5)
- B.final_drift_abs_max: 1.623 [1.318, 1.928] (n=5)
- H.per_query.rate: 0.4099 [0.3738, 0.446] (n=5)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=5)
- M.cpu_train_s: 0.2551 [0.1863, 0.324] (n=5)
- M.cpu_total_s: 7.282 [4.903, 9.661] (n=5)
- flags: {"history-ridge_disc__sealed0": {"forgetting_above_L3": true}, "history-ridge_disc__sealed1": {"forgetting_above_L3": true, "no_acquisition": true}, "history-ridge_disc__sealed2": {"forgetting_above_L3": true}, "history-ridge_disc__sealed3": {"forgetting_above_L3": true}, "history-ridge_disc__sealed4": {"forgetting_above_L3": true}}

## history-knn
cells: history-knn__sealed0=done, history-knn__sealed1=done, history-knn__sealed2=done, history-knn__sealed3=done, history-knn__sealed4=done
- C.forgetting_mean: 0.02246 [0.003398, 0.04152] (n=5)
- C.forgetting_worst: 0.04034 [0.01162, 0.06906] (n=5)
- C.forgetting_worst_transient: 0.1228 [0.05189, 0.1938] (n=5)
- C.bwt: 0.2362 [0.1364, 0.3361] (n=5)
- C.final_mean: 0.4301 [0.3426, 0.5177] (n=5)
- D.acquisition_mean: 0.1939 [0.08612, 0.3017] (n=5)
- D.acquired_frac: 0.6 [0.3224, 0.8776] (n=5)
- D.ratio_to_fresh_acquisition: 8.138 [-73.09, 89.37] (n=2)
- D.late_ratio_to_fresh: 8.138 [-73.09, 89.37] (n=2)
- D.curve_auc_mean: 0.09632 [-0.1245, 0.3171] (n=5)
- G.forward_transfer_vs_fresh: -0.00848 [-0.5695, 0.5525] (n=5)
- B.final_drift_abs_max: 1.727 [1.286, 2.168] (n=5)
- H.per_query.rate: 0.374 [0.3624, 0.3855] (n=5)
- M.max_state_bytes: 1.043e+06 [1.043e+06, 1.043e+06] (n=5)
- M.cpu_train_s: 0.04508 [0.03523, 0.05493] (n=5)
- M.cpu_total_s: 3.214 [2.673, 3.755] (n=5)
- flags: {"history-knn__sealed0": {"forgetting_above_L3": true}, "history-knn__sealed1": {"forgetting_above_L3": true}, "history-knn__sealed2": {"forgetting_above_L3": true}, "history-knn__sealed3": {"forgetting_above_L3": true}, "history-knn__sealed4": {"forgetting_above_L3": true}}

## history-fresh
cells: history-fresh__sealed0=done, history-fresh__sealed1=done, history-fresh__sealed2=done, history-fresh__sealed3=done, history-fresh__sealed4=done
- C.forgetting_mean: 1.041 [0.6643, 1.417] (n=5)
- C.forgetting_worst: 1.184 [0.7807, 1.588] (n=5)
- C.forgetting_worst_transient: 1.284 [1.143, 1.424] (n=5)
- C.bwt: -0.1008 [-0.6135, 0.4119] (n=5)
- C.final_mean: -0.8401 [-1.16, -0.52] (n=5)
- D.acquisition_mean: -0.7393 [-0.9741, -0.5046] (n=5)
- D.acquired_frac: 0 [0, 0] (n=5)
- D.curve_auc_mean: -0.5786 [-0.7304, -0.4269] (n=5)
- B.final_drift_abs_max: 3.897 [3.031, 4.763] (n=5)
- H.per_query.rate: 0.4964 [0.3578, 0.635] (n=5)
- M.max_state_bytes: 2.436e+05 [2.436e+05, 2.436e+05] (n=5)
- M.cpu_train_s: 2.329 [1.772, 2.886] (n=5)
- M.cpu_total_s: 14.06 [10.98, 17.14] (n=5)
- flags: {"history-fresh__sealed0": {"forgetting_above_L3": true, "no_acquisition": true}, "history-fresh__sealed1": {"forgetting_above_L3": true, "no_acquisition": true}, "history-fresh__sealed2": {"forgetting_above_L3": true, "no_acquisition": true}, "history-fresh__sealed3": {"forgetting_above_L3": true, "no_acquisition": true}, "history-fresh__sealed4": {"forgetting_above_L3": true, "no_acquisition": true}}

## history-joint
cells: history-joint__sealed0=done, history-joint__sealed1=done, history-joint__sealed2=done, history-joint__sealed3=done, history-joint__sealed4=done
- C.forgetting_mean: 0.04753 [-0.001013, 0.09608] (n=5)
- C.forgetting_worst: 0.08033 [-0.01746, 0.1781] (n=5)
- C.forgetting_worst_transient: 0.5664 [0.3231, 0.8097] (n=5)
- C.bwt: 0.6848 [0.4832, 0.8863] (n=5)
- C.final_mean: 0.7192 [0.6335, 0.8049] (n=5)
- D.acquisition_mean: 0.03441 [-0.1528, 0.2216] (n=5)
- D.acquired_frac: 0.4 [0.1224, 0.6776] (n=5)
- D.curve_auc_mean: -0.1582 [-0.6954, 0.3791] (n=5)
- B.final_drift_abs_max: 2.793 [2.395, 3.192] (n=5)
- H.per_query.rate: 0.2516 [0.2018, 0.3013] (n=5)
- M.max_state_bytes: 8.437e+05 [8.437e+05, 8.437e+05] (n=5)
- M.cpu_train_s: 12.61 [8.864, 16.36] (n=5)
- M.cpu_total_s: 24.34 [18.87, 29.81] (n=5)
- flags: {"history-joint__sealed0": {"forgetting_above_L3": true}, "history-joint__sealed1": {"forgetting_above_L3": true, "no_acquisition": true}, "history-joint__sealed2": {"forgetting_above_L3": true}, "history-joint__sealed3": {"forgetting_above_L3": true}, "history-joint__sealed4": {"forgetting_above_L3": true}}

## history-rex0
cells: history-rex0__sealed0=done, history-rex0__sealed1=done, history-rex0__sealed2=done, history-rex0__sealed3=done, history-rex0__sealed4=done
- C.forgetting_mean: 0.01431 [-0.009877, 0.0385] (n=5)
- C.forgetting_worst: 0.02814 [-0.02069, 0.07698] (n=5)
- C.forgetting_worst_transient: 0.1742 [0.0168, 0.3316] (n=5)
- C.bwt: 0.4702 [0.1364, 0.804] (n=5)
- C.final_mean: 0.6793 [0.5629, 0.7958] (n=5)
- D.acquisition_mean: 0.2091 [-0.1658, 0.5841] (n=5)
- D.acquired_frac: 0.6 [0.08057, 1.119] (n=5)
- D.curve_auc_mean: 0.109 [-0.2986, 0.5165] (n=5)
- G.forward_transfer_vs_fresh: 0.03132 [-0.6554, 0.718] (n=5)
- B.final_drift_abs_max: 2.505 [1.651, 3.359] (n=5)
- H.per_query.rate: 0.3063 [0.2404, 0.3721] (n=5)
- M.max_state_bytes: 1.015e+06 [1.014e+06, 1.015e+06] (n=5)
- M.cpu_train_s: 2.872 [2.362, 3.382] (n=5)
- M.cpu_total_s: 14.06 [11.87, 16.25] (n=5)
- flags: {"history-rex0__sealed1": {"no_acquisition": true}, "history-rex0__sealed2": {"forgetting_above_L3": true}, "history-rex0__sealed4": {"forgetting_above_L3": true}}

## history-rexc
cells: history-rexc__sealed0=done, history-rexc__sealed1=done, history-rexc__sealed2=done, history-rexc__sealed3=done, history-rexc__sealed4=done
- C.forgetting_mean: 0.02164 [-0.02281, 0.06609] (n=5)
- C.forgetting_worst: 0.04083 [-0.04864, 0.1303] (n=5)
- C.forgetting_worst_transient: 0.1748 [0.0183, 0.3314] (n=5)
- C.bwt: 0.4417 [0.114, 0.7693] (n=5)
- C.final_mean: 0.6508 [0.521, 0.7806] (n=5)
- D.acquisition_mean: 0.2091 [-0.1658, 0.5841] (n=5)
- D.acquired_frac: 0.6 [0.08057, 1.119] (n=5)
- D.curve_auc_mean: 0.109 [-0.2986, 0.5165] (n=5)
- G.forward_transfer_vs_fresh: 0.03132 [-0.6554, 0.718] (n=5)
- B.final_drift_abs_max: 2.343 [1.785, 2.902] (n=5)
- H.per_query.rate: 0.3208 [0.2489, 0.3928] (n=5)
- M.max_state_bytes: 5.374e+05 [5.371e+05, 5.376e+05] (n=5)
- M.cpu_train_s: 3.371 [2.567, 4.175] (n=5)
- M.cpu_total_s: 14.97 [11.52, 18.43] (n=5)
- flags: {"history-rexc__sealed1": {"no_acquisition": true}, "history-rexc__sealed2": {"forgetting_above_L3": true}, "history-rexc__sealed4": {"forgetting_above_L3": true}}

## history-v0p
cells: history-v0p__sealed0=done, history-v0p__sealed1=done, history-v0p__sealed2=done, history-v0p__sealed3=done, history-v0p__sealed4=done
- C.forgetting_mean: 0.08422 [0.02086, 0.1476] (n=5)
- C.forgetting_worst: 0.1316 [0.02551, 0.2377] (n=5)
- C.forgetting_worst_transient: 0.2511 [0.1174, 0.3847] (n=5)
- C.bwt: 0.1137 [0.03986, 0.1875] (n=5)
- C.final_mean: 0.4918 [0.216, 0.7675] (n=5)
- D.acquisition_mean: 0.3781 [0.1045, 0.6517] (n=5)
- D.acquired_frac: 0.9 [0.6224, 1.178] (n=5)
- D.curve_auc_mean: 0.05936 [-0.2721, 0.3908] (n=5)
- G.forward_transfer_vs_fresh: -0.1349 [-0.9947, 0.7249] (n=5)
- B.final_drift_abs_max: 1.218 [0.7078, 1.727] (n=5)
- H.per_query.rate: 0.3984 [0.3623, 0.4346] (n=5)
- M.max_state_bytes: 7.159e+05 [7.159e+05, 7.159e+05] (n=5)
- M.cpu_train_s: 2.677 [1.978, 3.377] (n=5)
- M.cpu_total_s: 13.84 [10.57, 17.1] (n=5)
- flags: {"history-v0p__sealed0": {"forgetting_above_L3": true, "routing_impure": true}, "history-v0p__sealed1": {"forgetting_above_L3": true, "routing_impure": true}, "history-v0p__sealed2": {"forgetting_above_L3": true, "routing_impure": true}, "history-v0p__sealed3": {"forgetting_above_L3": true, "routing_impure": true}, "history-v0p__sealed4": {"forgetting_above_L3": true, "routing_impure": true}}

## history-v1
cells: history-v1__sealed0=done, history-v1__sealed1=done, history-v1__sealed2=done, history-v1__sealed3=done, history-v1__sealed4=done
- C.forgetting_mean: 0.05819 [-0.005362, 0.1217] (n=5)
- C.forgetting_worst: 0.1041 [-0.0191, 0.2273] (n=5)
- C.forgetting_worst_transient: 0.167 [0.04083, 0.2932] (n=5)
- C.bwt: 0.3758 [-0.2505, 1.002] (n=5)
- C.final_mean: 0.6181 [0.4736, 0.7625] (n=5)
- D.acquisition_mean: 0.2423 [-0.2975, 0.782] (n=5)
- D.acquired_frac: 0.7 [0.1447, 1.255] (n=5)
- D.curve_auc_mean: 0.1185 [-0.1791, 0.4162] (n=5)
- G.forward_transfer_vs_fresh: -0.05188 [-0.7624, 0.6586] (n=5)
- B.final_drift_abs_max: 2.791 [-1.21, 6.792] (n=5)
- H.per_query.rate: 0.3302 [0.2163, 0.4441] (n=5)
- M.max_state_bytes: 1.04e+06 [7.292e+05, 1.351e+06] (n=5)
- M.cpu_train_s: 16.46 [13.78, 19.14] (n=5)
- M.cpu_total_s: 29.33 [25.25, 33.42] (n=5)
- flags: {"history-v1__sealed0": {"forgetting_above_L3": true, "routing_impure": true}, "history-v1__sealed1": {"no_acquisition": true, "over_budget": true}, "history-v1__sealed2": {"forgetting_above_L3": true, "routing_impure": true}, "history-v1__sealed3": {"forgetting_above_L3": true, "routing_impure": true}, "history-v1__sealed4": {"forgetting_above_L3": true, "routing_impure": true}}

## history-mech-nolayout
cells: history-mech-nolayout__sealed0=done, history-mech-nolayout__sealed1=done, history-mech-nolayout__sealed2=done, history-mech-nolayout__sealed3=done, history-mech-nolayout__sealed4=done
- C.forgetting_mean: 0.7793 [0.5163, 1.042] (n=5)
- C.forgetting_worst: 1.559 [1.033, 2.084] (n=5)
- C.forgetting_worst_transient: 1.724 [1.291, 2.156] (n=5)
- C.bwt: 0.06841 [-0.1408, 0.2776] (n=5)
- C.final_mean: 0.1867 [-0.06901, 0.4423] (n=5)
- D.acquisition_mean: 0.1183 [-0.01342, 0.2499] (n=5)
- D.acquired_frac: 0.5 [0.5, 0.5] (n=5)
- D.ratio_to_fresh_acquisition: 0.586 [n<2: no interval] (n=1)
- D.late_ratio_to_fresh: 0.586 [n<2: no interval] (n=1)
- D.curve_auc_mean: -0.0577 [-0.5186, 0.4032] (n=5)
- G.forward_transfer_vs_fresh: 0.3077 [-0.6219, 1.237] (n=5)
- B.final_drift_abs_max: 2.966 [1.736, 4.195] (n=5)
- H.per_query.rate: 0.4109 [0.3479, 0.4739] (n=5)
- M.max_state_bytes: 2.713e+06 [2.109e+06, 3.317e+06] (n=5)
- M.cpu_train_s: 9.685 [7.616, 11.75] (n=5)
- M.cpu_total_s: 14.7 [11.58, 17.82] (n=5)
- flags: {"history-mech-nolayout__sealed0": {"bytes_underreported": true, "forgetting_above_L3": true, "over_budget": true, "routing_impure": true}, "history-mech-nolayout__sealed1": {"forgetting_above_L3": true, "over_budget": true, "routing_impure": true}, "history-mech-nolayout__sealed2": {"forgetting_above_L3": true, "over_budget": true, "plasticity_below_fresh": true, "routing_impure": true}, "history-mech-nolayout__sealed3": {"forgetting_above_L3": true, "over_budget": true, "routing_impure": true}, "history-mech-nolayout__sealed4": {"bytes_underreported": true, "forgetting_above_L3": true, "over_budget": true, "routing_impure": true}}

## history-v1-routoff
cells: history-v1-routoff__sealed0=done, history-v1-routoff__sealed1=done, history-v1-routoff__sealed2=done, history-v1-routoff__sealed3=done, history-v1-routoff__sealed4=done
- C.forgetting_mean: 0.05941 [-0.00219, 0.121] (n=5)
- C.forgetting_worst: 0.09497 [-0.01535, 0.2053] (n=5)
- C.forgetting_worst_transient: 0.3639 [0.02932, 0.6984] (n=5)
- C.bwt: 0.505 [-0.1165, 1.126] (n=5)
- C.final_mean: 0.5875 [0.4433, 0.7317] (n=5)
- D.acquisition_mean: 0.0825 [-0.4614, 0.6265] (n=5)
- D.acquired_frac: 0.5 [-0.1208, 1.121] (n=5)
- D.curve_auc_mean: 0.1289 [-0.1656, 0.4235] (n=5)
- G.forward_transfer_vs_fresh: -0.04903 [-0.7641, 0.666] (n=5)
- B.final_drift_abs_max: 3.077 [-0.838, 6.993] (n=5)
- H.per_query.rate: 0.3302 [0.2184, 0.442] (n=5)
- M.max_state_bytes: 7.679e+06 [2.942e+06, 1.242e+07] (n=5)
- M.cpu_train_s: 26.4 [16.81, 35.99] (n=5)
- M.cpu_total_s: 38.42 [27.08, 49.75] (n=5)
- flags: {"history-v1-routoff__sealed0": {"forgetting_above_L3": true, "over_budget": true, "routing_impure": true}, "history-v1-routoff__sealed1": {"no_acquisition": true, "over_budget": true}, "history-v1-routoff__sealed2": {"forgetting_above_L3": true, "no_acquisition": true, "over_budget": true, "routing_impure": true}, "history-v1-routoff__sealed3": {"forgetting_above_L3": true, "over_budget": true, "routing_impure": true}, "history-v1-routoff__sealed4": {"forgetting_above_L3": true, "over_budget": true, "routing_impure": true}}

## indist-replay
cells: indist-replay__sealed0=done, indist-replay__sealed1=done, indist-replay__sealed2=done, indist-replay__sealed3=done, indist-replay__sealed4=done
- C.forgetting_mean: 0.09349 [0.03584, 0.1511] (n=5)
- C.forgetting_worst: 0.1492 [0.07856, 0.2199] (n=5)
- C.forgetting_worst_transient: 0.2506 [0.1561, 0.345] (n=5)
- C.bwt: 0.5967 [0.3581, 0.8352] (n=5)
- C.final_mean: 0.4719 [0.2692, 0.6746] (n=5)
- D.acquisition_mean: -0.1248 [-0.52, 0.2705] (n=5)
- D.acquired_frac: 0.2 [-0.14, 0.54] (n=5)
- D.ratio_to_fresh_acquisition: 1 [1, 1] (n=2)
- D.late_ratio_to_fresh: 1 [1, 1] (n=2)
- D.curve_auc_mean: -0.2467 [-0.5464, 0.05297] (n=5)
- G.forward_transfer_vs_fresh: 0 [0, 0] (n=5)
- B.final_drift_abs_max: 3.039 [1.77, 4.308] (n=5)
- H.per_query.rate: 0.3521 [0.3333, 0.3709] (n=5)
- M.max_state_bytes: 1.042e+06 [1.042e+06, 1.042e+06] (n=5)
- M.cpu_train_s: 2.862 [2.636, 3.088] (n=5)
- M.cpu_total_s: 14.77 [13.26, 16.28] (n=5)
- flags: {"indist-replay__sealed0": {"forgetting_above_L3": true}, "indist-replay__sealed1": {"forgetting_above_L3": true, "no_acquisition": true}, "indist-replay__sealed2": {"forgetting_above_L3": true, "no_acquisition": true}, "indist-replay__sealed3": {"forgetting_above_L3": true, "no_acquisition": true}, "indist-replay__sealed4": {"forgetting_above_L3": true}}

## indist-derpp
cells: indist-derpp__sealed0=done, indist-derpp__sealed1=done, indist-derpp__sealed2=done, indist-derpp__sealed3=done, indist-derpp__sealed4=done
- C.forgetting_mean: 0.08225 [0.05247, 0.112] (n=5)
- C.forgetting_worst: 0.1308 [0.08546, 0.1762] (n=5)
- C.forgetting_worst_transient: 0.2664 [0.2204, 0.3125] (n=5)
- C.bwt: 0.5977 [0.3647, 0.8307] (n=5)
- C.final_mean: 0.4729 [0.2729, 0.6729] (n=5)
- D.acquisition_mean: -0.1248 [-0.52, 0.2705] (n=5)
- D.acquired_frac: 0.2 [-0.14, 0.54] (n=5)
- D.ratio_to_fresh_acquisition: 1 [1, 1] (n=2)
- D.late_ratio_to_fresh: 1 [1, 1] (n=2)
- D.curve_auc_mean: -0.2467 [-0.5464, 0.05297] (n=5)
- G.forward_transfer_vs_fresh: 0 [0, 0] (n=5)
- B.final_drift_abs_max: 3.011 [1.688, 4.334] (n=5)
- H.per_query.rate: 0.3406 [0.3066, 0.3746] (n=5)
- M.max_state_bytes: 1.045e+06 [1.045e+06, 1.045e+06] (n=5)
- M.cpu_train_s: 3.787 [2.915, 4.658] (n=5)
- M.cpu_total_s: 14.28 [10.95, 17.62] (n=5)
- flags: {"indist-derpp__sealed0": {"forgetting_above_L3": true}, "indist-derpp__sealed1": {"forgetting_above_L3": true, "no_acquisition": true}, "indist-derpp__sealed2": {"forgetting_above_L3": true, "no_acquisition": true}, "indist-derpp__sealed3": {"forgetting_above_L3": true, "no_acquisition": true}, "indist-derpp__sealed4": {"forgetting_above_L3": true}}

## indist-ridge
cells: indist-ridge__sealed0=done, indist-ridge__sealed1=done, indist-ridge__sealed2=done, indist-ridge__sealed3=done, indist-ridge__sealed4=done
- C.forgetting_mean: 0.02739 [0.006568, 0.04821] (n=5)
- C.forgetting_worst: 0.05125 [0.007159, 0.09534] (n=5)
- C.forgetting_worst_transient: 0.0768 [0.0195, 0.1341] (n=5)
- C.bwt: 0.5508 [0.2732, 0.8284] (n=5)
- C.final_mean: 0.4815 [0.2648, 0.6983] (n=5)
- D.acquisition_mean: -0.06925 [-0.4906, 0.3522] (n=5)
- D.acquired_frac: 0.3 [-0.04004, 0.64] (n=5)
- D.ratio_to_fresh_acquisition: 1 [1, 1] (n=4)
- D.late_ratio_to_fresh: 1 [1, 1] (n=4)
- D.curve_auc_mean: -0.08609 [-0.2641, 0.09191] (n=5)
- G.forward_transfer_vs_fresh: 0 [0, 0] (n=5)
- B.final_drift_abs_max: 3.158 [1.308, 5.008] (n=5)
- H.per_query.rate: 0.3448 [0.2873, 0.4023] (n=5)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=5)
- M.cpu_train_s: 0.26 [0.2123, 0.3078] (n=5)
- M.cpu_total_s: 6.69 [5.64, 7.74] (n=5)
- flags: {"indist-ridge__sealed0": {"forgetting_above_L3": true}, "indist-ridge__sealed1": {"forgetting_above_L3": true, "no_acquisition": true}, "indist-ridge__sealed2": {"forgetting_above_L3": true, "no_acquisition": true}, "indist-ridge__sealed3": {"forgetting_above_L3": true}, "indist-ridge__sealed4": {"forgetting_above_L3": true}}

## indist-ridge_disc
cells: indist-ridge_disc__sealed0=done, indist-ridge_disc__sealed1=done, indist-ridge_disc__sealed2=done, indist-ridge_disc__sealed3=done, indist-ridge_disc__sealed4=done
- C.forgetting_mean: 0.06133 [0.01824, 0.1044] (n=5)
- C.forgetting_worst: 0.08859 [0.03649, 0.1407] (n=5)
- C.forgetting_worst_transient: 0.1288 [0.01748, 0.2401] (n=5)
- C.bwt: 0.4389 [0.2063, 0.6715] (n=5)
- C.final_mean: 0.4831 [0.2777, 0.6885] (n=5)
- D.acquisition_mean: 0.04421 [-0.344, 0.4324] (n=5)
- D.acquired_frac: 0.4 [0.1224, 0.6776] (n=5)
- D.ratio_to_fresh_acquisition: 1 [1, 1] (n=4)
- D.late_ratio_to_fresh: 1 [1, 1] (n=4)
- D.curve_auc_mean: -0.02936 [-0.1907, 0.132] (n=5)
- G.forward_transfer_vs_fresh: 0 [0, 0] (n=5)
- B.final_drift_abs_max: 2.816 [1.059, 4.572] (n=5)
- H.per_query.rate: 0.3583 [0.2908, 0.4258] (n=5)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=5)
- M.cpu_train_s: 0.2141 [0.16, 0.2682] (n=5)
- M.cpu_total_s: 5.998 [4.03, 7.966] (n=5)
- flags: {"indist-ridge_disc__sealed0": {"forgetting_above_L3": true}, "indist-ridge_disc__sealed1": {"forgetting_above_L3": true, "no_acquisition": true}, "indist-ridge_disc__sealed2": {"forgetting_above_L3": true}, "indist-ridge_disc__sealed3": {"forgetting_above_L3": true}, "indist-ridge_disc__sealed4": {"forgetting_above_L3": true}}

## indist-knn
cells: indist-knn__sealed0=done, indist-knn__sealed1=done, indist-knn__sealed2=done, indist-knn__sealed3=done, indist-knn__sealed4=done
- C.forgetting_mean: 0.05897 [0.01755, 0.1004] (n=5)
- C.forgetting_worst: 0.09135 [0.02461, 0.1581] (n=5)
- C.forgetting_worst_transient: 0.1248 [0.06117, 0.1884] (n=5)
- C.bwt: 0.2377 [0.04995, 0.4254] (n=5)
- C.final_mean: 0.4196 [0.1701, 0.6691] (n=5)
- D.acquisition_mean: 0.182 [0.07144, 0.2925] (n=5)
- D.acquired_frac: 0.6 [0.3224, 0.8776] (n=5)
- D.ratio_to_fresh_acquisition: 1 [1, 1] (n=5)
- D.late_ratio_to_fresh: 1 [1, 1] (n=5)
- D.curve_auc_mean: 0.03952 [-0.0179, 0.09694] (n=5)
- G.forward_transfer_vs_fresh: 0 [0, 0] (n=5)
- B.final_drift_abs_max: 1.684 [1.454, 1.915] (n=5)
- H.per_query.rate: 0.3474 [0.2761, 0.4187] (n=5)
- M.max_state_bytes: 1.042e+06 [1.042e+06, 1.042e+06] (n=5)
- M.cpu_train_s: 0.05467 [0.04359, 0.06576] (n=5)
- M.cpu_total_s: 2.384 [1.943, 2.825] (n=5)
- flags: {"indist-knn__sealed0": {"forgetting_above_L3": true}, "indist-knn__sealed1": {"forgetting_above_L3": true}, "indist-knn__sealed2": {"forgetting_above_L3": true}, "indist-knn__sealed3": {"forgetting_above_L3": true}, "indist-knn__sealed4": {"forgetting_above_L3": true}}

## indist-rex0
cells: indist-rex0__sealed0=done, indist-rex0__sealed1=done, indist-rex0__sealed2=done, indist-rex0__sealed3=done, indist-rex0__sealed4=done
- C.forgetting_mean: 0.02746 [-0.005148, 0.06006] (n=5)
- C.forgetting_worst: 0.04783 [-0.02029, 0.1159] (n=5)
- C.forgetting_worst_transient: 0.07229 [0.009515, 0.1351] (n=5)
- C.bwt: 0.4955 [0.1993, 0.7916] (n=5)
- C.final_mean: 0.4849 [0.2644, 0.7054] (n=5)
- D.acquisition_mean: -0.01054 [-0.4162, 0.3951] (n=5)
- D.acquired_frac: 0.2 [-0.14, 0.54] (n=5)
- D.ratio_to_fresh_acquisition: 1 [1, 1] (n=3)
- D.late_ratio_to_fresh: 1 [1, 1] (n=3)
- D.curve_auc_mean: -0.05674 [-0.2231, 0.1097] (n=5)
- G.forward_transfer_vs_fresh: 0 [0, 0] (n=5)
- B.final_drift_abs_max: 3.144 [1.167, 5.121] (n=5)
- H.per_query.rate: 0.35 [0.2912, 0.4088] (n=5)
- M.max_state_bytes: 1.014e+06 [1.014e+06, 1.015e+06] (n=5)
- M.cpu_train_s: 2.779 [2.332, 3.226] (n=5)
- M.cpu_total_s: 13.93 [11.58, 16.28] (n=5)
- flags: {"indist-rex0__sealed0": {"forgetting_above_L3": true}, "indist-rex0__sealed1": {"forgetting_above_L3": true, "no_acquisition": true}, "indist-rex0__sealed2": {"no_acquisition": true}, "indist-rex0__sealed3": {"forgetting_above_L3": true, "no_acquisition": true}, "indist-rex0__sealed4": {"forgetting_above_L3": true}}

## indist-rexc
cells: indist-rexc__sealed0=done, indist-rexc__sealed1=done, indist-rexc__sealed2=done, indist-rexc__sealed3=done, indist-rexc__sealed4=done
- C.forgetting_mean: 0.02746 [-0.005148, 0.06006] (n=5)
- C.forgetting_worst: 0.04783 [-0.02029, 0.1159] (n=5)
- C.forgetting_worst_transient: 0.07229 [0.009515, 0.1351] (n=5)
- C.bwt: 0.4955 [0.1993, 0.7916] (n=5)
- C.final_mean: 0.4849 [0.2644, 0.7054] (n=5)
- D.acquisition_mean: -0.01054 [-0.4162, 0.3951] (n=5)
- D.acquired_frac: 0.2 [-0.14, 0.54] (n=5)
- D.ratio_to_fresh_acquisition: 1 [1, 1] (n=3)
- D.late_ratio_to_fresh: 1 [1, 1] (n=3)
- D.curve_auc_mean: -0.05674 [-0.2231, 0.1097] (n=5)
- G.forward_transfer_vs_fresh: 0 [0, 0] (n=5)
- B.final_drift_abs_max: 3.144 [1.167, 5.121] (n=5)
- H.per_query.rate: 0.35 [0.2912, 0.4088] (n=5)
- M.max_state_bytes: 5.014e+05 [5.011e+05, 5.017e+05] (n=5)
- M.cpu_train_s: 3.662 [3.264, 4.061] (n=5)
- M.cpu_total_s: 16.05 [14.67, 17.43] (n=5)
- flags: {"indist-rexc__sealed0": {"forgetting_above_L3": true}, "indist-rexc__sealed1": {"forgetting_above_L3": true, "no_acquisition": true}, "indist-rexc__sealed2": {"no_acquisition": true}, "indist-rexc__sealed3": {"forgetting_above_L3": true, "no_acquisition": true}, "indist-rexc__sealed4": {"forgetting_above_L3": true}}

## indist-v0p
cells: indist-v0p__sealed0=done, indist-v0p__sealed1=done, indist-v0p__sealed2=done, indist-v0p__sealed3=done, indist-v0p__sealed4=done
- C.forgetting_mean: 0.03238 [0.003889, 0.06087] (n=5)
- C.forgetting_worst: 0.05534 [-0.006018, 0.1167] (n=5)
- C.forgetting_worst_transient: 0.0686 [0.004919, 0.1323] (n=5)
- C.bwt: 0.8263 [0.272, 1.381] (n=5)
- C.final_mean: 0.4876 [0.2729, 0.7023] (n=5)
- D.acquisition_mean: -0.3387 [-0.9496, 0.2722] (n=5)
- D.acquired_frac: 0.3 [-0.2553, 0.8553] (n=5)
- D.ratio_to_fresh_acquisition: 1 [n<2: no interval] (n=1)
- D.late_ratio_to_fresh: 1 [n<2: no interval] (n=1)
- D.curve_auc_mean: -0.2208 [-0.5166, 0.07501] (n=5)
- G.forward_transfer_vs_fresh: 0 [0, 0] (n=5)
- B.final_drift_abs_max: 3.778 [1.647, 5.909] (n=5)
- H.per_query.rate: 0.3349 [0.2678, 0.402] (n=5)
- M.max_state_bytes: 5.878e+05 [5.878e+05, 5.878e+05] (n=5)
- M.cpu_train_s: 2.06 [1.614, 2.506] (n=5)
- M.cpu_total_s: 11.84 [10.02, 13.66] (n=5)
- flags: {"indist-v0p__sealed0": {"forgetting_above_L3": true, "no_acquisition": true, "routing_impure": true}, "indist-v0p__sealed1": {"forgetting_above_L3": true, "no_acquisition": true, "routing_impure": true}, "indist-v0p__sealed2": {"forgetting_above_L3": true, "no_acquisition": true, "routing_impure": true}, "indist-v0p__sealed3": {"forgetting_above_L3": true, "routing_impure": true}, "indist-v0p__sealed4": {"forgetting_above_L3": true, "routing_impure": true}}

## indist-v1
cells: indist-v1__sealed0=done, indist-v1__sealed1=done, indist-v1__sealed2=done, indist-v1__sealed3=done, indist-v1__sealed4=done
- C.forgetting_mean: 0.03238 [0.003889, 0.06087] (n=5)
- C.forgetting_worst: 0.05534 [-0.006018, 0.1167] (n=5)
- C.forgetting_worst_transient: 0.0686 [0.004919, 0.1323] (n=5)
- C.bwt: 0.5905 [0.302, 0.8791] (n=5)
- C.final_mean: 0.4876 [0.2729, 0.7023] (n=5)
- D.acquisition_mean: -0.1029 [-0.1924, -0.01351] (n=5)
- D.acquired_frac: 0 [0, 0] (n=5)
- D.curve_auc_mean: -0.1029 [-0.1924, -0.01351] (n=5)
- G.forward_transfer_vs_fresh: 0 [0, 0] (n=5)
- B.final_drift_abs_max: 1.73 [1.387, 2.073] (n=5)
- H.per_query.rate: 0.3042 [0.2405, 0.3678] (n=5)
- M.max_state_bytes: 6.368e+05 [6.349e+05, 6.388e+05] (n=5)
- M.cpu_train_s: 11.03 [7.992, 14.07] (n=5)
- M.cpu_total_s: 21.05 [15.31, 26.78] (n=5)
- flags: {"indist-v1__sealed0": {"forgetting_above_L3": true, "no_acquisition": true, "routing_impure": true}, "indist-v1__sealed1": {"forgetting_above_L3": true, "no_acquisition": true, "routing_impure": true}, "indist-v1__sealed2": {"forgetting_above_L3": true, "no_acquisition": true, "routing_impure": true}, "indist-v1__sealed3": {"forgetting_above_L3": true, "no_acquisition": true, "routing_impure": true}, "indist-v1__sealed4": {"forgetting_above_L3": true, "no_acquisition": true, "routing_impure": true}}

## indist-mech-nolayout
cells: indist-mech-nolayout__sealed0=done, indist-mech-nolayout__sealed1=done, indist-mech-nolayout__sealed2=done, indist-mech-nolayout__sealed3=done, indist-mech-nolayout__sealed4=done
- C.forgetting_mean: 0.02682 [-0.0008461, 0.05448] (n=5)
- C.forgetting_worst: 0.04436 [-0.001152, 0.08987] (n=5)
- C.forgetting_worst_transient: 0.06403 [-0.004603, 0.1327] (n=5)
- C.bwt: 0.6981 [0.3964, 0.9998] (n=5)
- C.final_mean: 0.4363 [0.2134, 0.6592] (n=5)
- D.acquisition_mean: -0.2618 [-0.7403, 0.2167] (n=5)
- D.acquired_frac: 0.2 [-0.14, 0.54] (n=5)
- D.ratio_to_fresh_acquisition: 1 [n<2: no interval] (n=1)
- D.late_ratio_to_fresh: 1 [n<2: no interval] (n=1)
- D.curve_auc_mean: -0.1824 [-0.3885, 0.02377] (n=5)
- G.forward_transfer_vs_fresh: 0 [0, 0] (n=5)
- B.final_drift_abs_max: 3.097 [1.976, 4.219] (n=5)
- H.per_query.rate: 0.3411 [0.3372, 0.3451] (n=5)
- M.max_state_bytes: 5.694e+05 [4.762e+05, 6.626e+05] (n=5)
- M.cpu_train_s: 3.621 [2.807, 4.435] (n=5)
- M.cpu_total_s: 7.81 [6.23, 9.39] (n=5)
- flags: {"indist-mech-nolayout__sealed0": {"bytes_underreported": true, "forgetting_above_L3": true, "routing_impure": true}, "indist-mech-nolayout__sealed1": {"bytes_underreported": true, "no_acquisition": true, "routing_impure": true}, "indist-mech-nolayout__sealed2": {"bytes_underreported": true, "no_acquisition": true, "routing_impure": true}, "indist-mech-nolayout__sealed3": {"bytes_underreported": true, "forgetting_above_L3": true, "no_acquisition": true, "routing_impure": true}, "indist-mech-nolayout__sealed4": {"bytes_underreported": true, "forgetting_above_L3": true, "routing_impure": true}}
