# RES-G-G summary (generated from metrics.json files by clr.evalx.runner summarize)

Mean [95% t-interval] over completed seeds; per-seed values in SUMMARY.json. Cells without DONE.json are not included and are listed as missing/failed.

## EB2-routed-16K
cells: EB2-routed-16K__s0=done, EB2-routed-16K__s1=done
- C.forgetting_mean: 0.07541 [-0.09973, 0.2505] (n=2)
- C.forgetting_worst: 0.29 [-0.09119, 0.6712] (n=2)
- C.forgetting_worst_transient: 0.32 [-0.1882, 0.8282] (n=2)
- C.bwt: -0.04514 [-0.2409, 0.1506] (n=2)
- C.final_mean: 0.1512 [0.02101, 0.2815] (n=2)
- D.acquisition_mean: 0.193 [0.1422, 0.2438] (n=2)
- D.acquired_frac: 0.1125 [-0.04633, 0.2713] (n=2)
- D.curve_auc_mean: 0.1534 [0.1438, 0.1629] (n=2)
- B.final_drift_abs_max: 0.4219 [0.1373, 0.7065] (n=2)
- H.per_query.rate: 0.5858 [0.1524, 1.019] (n=2)
- flags: {"EB2-routed-16K__s0": {"forgetting_above_L3": true, "no_acquisition": true, "routing_impure": true}, "EB2-routed-16K__s1": {"forgetting_above_L3": true, "no_acquisition": true, "routing_impure": true}}

## EB2-routed-64K
cells: EB2-routed-64K__s0=done, EB2-routed-64K__s1=done
- C.forgetting_mean: 0.1789 [0.1583, 0.1995] (n=2)
- C.forgetting_worst: 0.66 [0.1518, 1.168] (n=2)
- C.forgetting_worst_transient: 0.69 [0.3088, 1.071] (n=2)
- C.bwt: -0.1641 [-0.1881, -0.14] (n=2)
- C.final_mean: 0.2433 [0.1702, 0.3163] (n=2)
- D.acquisition_mean: 0.395 [0.3442, 0.4458] (n=2)
- D.acquired_frac: 0.675 [0.675, 0.675] (n=2)
- D.curve_auc_mean: 0.2637 [0.1644, 0.363] (n=2)
- B.final_drift_abs_max: 2.259 [0.1512, 4.367] (n=2)
- H.per_query.rate: 0.548 [0.5097, 0.5863] (n=2)
- flags: {"EB2-routed-64K__s0": {"forgetting_above_L3": true, "routing_impure": true}, "EB2-routed-64K__s1": {"forgetting_above_L3": true, "routing_impure": true}}

## EB2-routed-256K
cells: EB2-routed-256K__s0=done, EB2-routed-256K__s1=done
- C.forgetting_mean: 0.1392 [0.1152, 0.1632] (n=2)
- C.forgetting_worst: 0.3 [0.04588, 0.5541] (n=2)
- C.forgetting_worst_transient: 0.32 [0.32, 0.32] (n=2)
- C.bwt: -0.1284 [-0.2005, -0.05626] (n=2)
- C.final_mean: 0.6442 [0.406, 0.8825] (n=2)
- D.acquisition_mean: 0.763 [0.5915, 0.9345] (n=2)
- D.acquired_frac: 1 [1, 1] (n=2)
- D.curve_auc_mean: 0.5506 [0.3966, 0.7047] (n=2)
- B.final_drift_abs_max: 16.65 [10.05, 23.26] (n=2)
- H.per_query.rate: 0.2016 [0.0819, 0.3213] (n=2)
- flags: {"EB2-routed-256K__s0": {"forgetting_above_L3": true, "routing_impure": true}, "EB2-routed-256K__s1": {"forgetting_above_L3": true, "routing_impure": true}}

## EB2-routed-1024K
cells: EB2-routed-1024K__s0=done, EB2-routed-1024K__s1=done
- C.forgetting_mean: 0.03595 [-0.0293, 0.1012] (n=2)
- C.forgetting_worst: 0.11 [-0.01706, 0.2371] (n=2)
- C.forgetting_worst_transient: 0.11 [-0.01706, 0.2371] (n=2)
- C.bwt: -0.02162 [-0.1109, 0.06767] (n=2)
- C.final_mean: 0.7615 [0.717, 0.806] (n=2)
- D.acquisition_mean: 0.7815 [0.7434, 0.8196] (n=2)
- D.acquired_frac: 1 [1, 1] (n=2)
- D.curve_auc_mean: 0.6084 [0.5846, 0.6322] (n=2)
- B.final_drift_abs_max: 10.6 [8.457, 12.74] (n=2)
- H.per_query.rate: 0.05014 [-0.03182, 0.1321] (n=2)
- flags: {"EB2-routed-1024K__s0": {"forgetting_above_L3": true, "routing_impure": true}, "EB2-routed-1024K__s1": {"forgetting_above_L3": true, "routing_impure": true}}

## EB2-hashmap-16K
cells: EB2-hashmap-16K__s0=done, EB2-hashmap-16K__s1=done
- C.forgetting_mean: 0.1854 [0.1648, 0.206] (n=2)
- C.forgetting_worst: 0.65 [0.2688, 1.031] (n=2)
- C.forgetting_worst_transient: 0.65 [0.2688, 1.031] (n=2)
- C.bwt: -0.1841 [-0.2081, -0.16] (n=2)
- C.final_mean: 0.4582 [0.3471, 0.5694] (n=2)
- D.acquisition_mean: 0.6285 [0.4951, 0.7619] (n=2)
- D.acquired_frac: 1 [1, 1] (n=2)
- D.curve_auc_mean: 0.5001 [0.3826, 0.6177] (n=2)
- B.final_drift_abs_max: 1 [1, 1] (n=2)
- H.per_query.rate: 0.2987 [0.2502, 0.3472] (n=2)
- flags: {"EB2-hashmap-16K__s0": {"forgetting_above_L3": true}, "EB2-hashmap-16K__s1": {"forgetting_above_L3": true}}

## EB2-hashmap-64K
cells: EB2-hashmap-64K__s0=done, EB2-hashmap-64K__s1=done
- C.forgetting_mean: 0.02676 [-0.01789, 0.0714] (n=2)
- C.forgetting_worst: 0.09 [-0.03706, 0.2171] (n=2)
- C.forgetting_worst_transient: 0.09 [-0.03706, 0.2171] (n=2)
- C.bwt: -0.02568 [-0.06345, 0.0121] (n=2)
- C.final_mean: 0.6058 [0.5009, 0.7106] (n=2)
- D.acquisition_mean: 0.6295 [0.4897, 0.7693] (n=2)
- D.acquired_frac: 1 [1, 1] (n=2)
- D.curve_auc_mean: 0.5 [0.3793, 0.6207] (n=2)
- B.final_drift_abs_max: 1 [1, 1] (n=2)
- H.per_query.rate: 0.04298 [-0.02307, 0.109] (n=2)
- flags: {"EB2-hashmap-64K__s0": {"forgetting_above_L3": true}, "EB2-hashmap-64K__s1": {"forgetting_above_L3": true}}

## EB2-hashmap-256K
cells: EB2-hashmap-256K__s0=done, EB2-hashmap-256K__s1=done
- C.forgetting_mean: 0.02676 [-0.01789, 0.0714] (n=2)
- C.forgetting_worst: 0.09 [-0.03706, 0.2171] (n=2)
- C.forgetting_worst_transient: 0.09 [-0.03706, 0.2171] (n=2)
- C.bwt: -0.02568 [-0.06345, 0.0121] (n=2)
- C.final_mean: 0.6058 [0.5009, 0.7106] (n=2)
- D.acquisition_mean: 0.6295 [0.4897, 0.7693] (n=2)
- D.acquired_frac: 1 [1, 1] (n=2)
- D.curve_auc_mean: 0.5 [0.3793, 0.6207] (n=2)
- B.final_drift_abs_max: 1 [1, 1] (n=2)
- H.per_query.rate: 0.04298 [-0.02307, 0.109] (n=2)
- flags: {"EB2-hashmap-256K__s0": {"forgetting_above_L3": true}, "EB2-hashmap-256K__s1": {"forgetting_above_L3": true}}

## EB2-hashmap-1024K
cells: EB2-hashmap-1024K__s0=done, EB2-hashmap-1024K__s1=done
- C.forgetting_mean: 0.02676 [-0.01789, 0.0714] (n=2)
- C.forgetting_worst: 0.09 [-0.03706, 0.2171] (n=2)
- C.forgetting_worst_transient: 0.09 [-0.03706, 0.2171] (n=2)
- C.bwt: -0.02568 [-0.06345, 0.0121] (n=2)
- C.final_mean: 0.6058 [0.5009, 0.7106] (n=2)
- D.acquisition_mean: 0.6295 [0.4897, 0.7693] (n=2)
- D.acquired_frac: 1 [1, 1] (n=2)
- D.curve_auc_mean: 0.5 [0.3793, 0.6207] (n=2)
- B.final_drift_abs_max: 1 [1, 1] (n=2)
- H.per_query.rate: 0.04298 [-0.02307, 0.109] (n=2)
- flags: {"EB2-hashmap-1024K__s0": {"forgetting_above_L3": true}, "EB2-hashmap-1024K__s1": {"forgetting_above_L3": true}}

## EB2-knn-16K
cells: EB2-knn-16K__s0=done, EB2-knn-16K__s1=done
- C.forgetting_mean: 0.1168 [0.1168, 0.1168] (n=2)
- C.forgetting_worst: 0.63 [0.5029, 0.7571] (n=2)
- C.forgetting_worst_transient: 0.63 [0.5029, 0.7571] (n=2)
- C.bwt: -0.1005 [-0.1143, -0.0868] (n=2)
- C.final_mean: 0.1613 [0.139, 0.1835] (n=2)
- D.acquisition_mean: 0.2542 [0.2193, 0.2892] (n=2)
- D.acquired_frac: 0.2875 [0.1287, 0.4463] (n=2)
- D.curve_auc_mean: 0.1974 [0.1863, 0.2085] (n=2)
- B.final_drift_abs_max: 1 [1, 1] (n=2)
- H.per_query.rate: 0.591 [0.3647, 0.8172] (n=2)
- flags: {"EB2-knn-16K__s0": {"forgetting_above_L3": true, "no_acquisition": true}, "EB2-knn-16K__s1": {"forgetting_above_L3": true, "no_acquisition": true}}

## EB2-knn-64K
cells: EB2-knn-64K__s0=done, EB2-knn-64K__s1=done
- C.forgetting_mean: 0.2476 [0.1995, 0.2956] (n=2)
- C.forgetting_worst: 0.79 [0.4088, 1.171] (n=2)
- C.forgetting_worst_transient: 0.79 [0.4088, 1.171] (n=2)
- C.bwt: -0.2446 [-0.303, -0.1862] (n=2)
- C.final_mean: 0.325 [0.3123, 0.3377] (n=2)
- D.acquisition_mean: 0.5513 [0.4845, 0.618] (n=2)
- D.acquired_frac: 0.9125 [0.436, 1.389] (n=2)
- D.curve_auc_mean: 0.3946 [0.3851, 0.4042] (n=2)
- B.final_drift_abs_max: 1 [1, 1] (n=2)
- H.per_query.rate: 0.4702 [0.3652, 0.5751] (n=2)
- flags: {"EB2-knn-64K__s0": {"forgetting_above_L3": true}, "EB2-knn-64K__s1": {"forgetting_above_L3": true}}

## EB2-knn-256K
cells: EB2-knn-256K__s0=done, EB2-knn-256K__s1=done
- C.forgetting_mean: 0.167 [0.1189, 0.2151] (n=2)
- C.forgetting_worst: 0.34 [0.34, 0.34] (n=2)
- C.forgetting_worst_transient: 0.34 [0.34, 0.34] (n=2)
- C.bwt: -0.167 [-0.2151, -0.1189] (n=2)
- C.final_mean: 0.7875 [0.7303, 0.8447] (n=2)
- D.acquisition_mean: 0.942 [0.9293, 0.9547] (n=2)
- D.acquired_frac: 1 [1, 1] (n=2)
- D.curve_auc_mean: 0.6941 [0.656, 0.7322] (n=2)
- B.final_drift_abs_max: 1 [1, 1] (n=2)
- H.per_query.rate: 0.1759 [0.1358, 0.216] (n=2)
- flags: {"EB2-knn-256K__s0": {"forgetting_above_L3": true}, "EB2-knn-256K__s1": {"forgetting_above_L3": true}}

## EB2-knn-1024K
cells: EB2-knn-1024K__s0=done, EB2-knn-1024K__s1=done
- C.forgetting_mean: 0 [0, 0] (n=2)
- C.forgetting_worst: 0 [0, 0] (n=2)
- C.forgetting_worst_transient: 0 [0, 0] (n=2)
- C.bwt: 0 [0, 0] (n=2)
- C.final_mean: 1 [1, 1] (n=2)
- D.acquisition_mean: 1 [1, 1] (n=2)
- D.acquired_frac: 1 [1, 1] (n=2)
- D.curve_auc_mean: 0.7748 [0.774, 0.7756] (n=2)
- B.final_drift_abs_max: 0 [0, 0] (n=2)
- H.per_query.rate: 0 [0, 0] (n=2)

## EB2-rfridge-16K
cells: EB2-rfridge-16K__s0=done, EB2-rfridge-16K__s1=done
- C.forgetting_mean: 0.09784 [0.04976, 0.1459] (n=2)
- C.forgetting_worst: 0.52 [-0.2424, 1.282] (n=2)
- C.forgetting_worst_transient: 0.52 [-0.2424, 1.282] (n=2)
- C.bwt: -0.07784 [-0.07784, -0.07784] (n=2)
- C.final_mean: 0.1623 [0.1591, 0.1654] (n=2)
- D.acquisition_mean: 0.2343 [0.2311, 0.2374] (n=2)
- D.acquired_frac: 0.25 [-0.06766, 0.5677] (n=2)
- D.curve_auc_mean: 0.1701 [0.1669, 0.1733] (n=2)
- B.final_drift_abs_max: 0.4997 [0.134, 0.8653] (n=2)
- H.per_query.rate: 0.6 [0.5192, 0.6809] (n=2)
- flags: {"EB2-rfridge-16K__s0": {"forgetting_above_L3": true, "no_acquisition": true}, "EB2-rfridge-16K__s1": {"forgetting_above_L3": true, "no_acquisition": true}}

## EB2-rfridge-64K
cells: EB2-rfridge-64K__s0=done, EB2-rfridge-64K__s1=done
- C.forgetting_mean: 0.1784 [0.1097, 0.2471] (n=2)
- C.forgetting_worst: 0.7 [0.1918, 1.208] (n=2)
- C.forgetting_worst_transient: 0.72 [0.2118, 1.228] (n=2)
- C.bwt: -0.1611 [-0.1817, -0.1405] (n=2)
- C.final_mean: 0.2348 [0.2062, 0.2633] (n=2)
- D.acquisition_mean: 0.3838 [0.3361, 0.4314] (n=2)
- D.acquired_frac: 0.7125 [0.236, 1.189] (n=2)
- D.curve_auc_mean: 0.2436 [0.1919, 0.2952] (n=2)
- B.final_drift_abs_max: 0.6869 [0.4225, 0.9513] (n=2)
- H.per_query.rate: 0.5781 [0.5152, 0.6411] (n=2)
- flags: {"EB2-rfridge-64K__s0": {"forgetting_above_L3": true}, "EB2-rfridge-64K__s1": {"forgetting_above_L3": true}}

## EB2-rfridge-256K
cells: EB2-rfridge-256K__s0=done, EB2-rfridge-256K__s1=done
- C.forgetting_mean: 0.2514 [0.2376, 0.2651] (n=2)
- C.forgetting_worst: 0.74 [0.4859, 0.9941] (n=2)
- C.forgetting_worst_transient: 0.75 [0.6229, 0.8771] (n=2)
- C.bwt: -0.2365 [-0.3086, -0.1644] (n=2)
- C.final_mean: 0.3413 [0.2682, 0.4143] (n=2)
- D.acquisition_mean: 0.56 [0.5536, 0.5664] (n=2)
- D.acquired_frac: 0.9375 [0.7787, 1.096] (n=2)
- D.curve_auc_mean: 0.3545 [0.2243, 0.4847] (n=2)
- B.final_drift_abs_max: 0.8021 [0.7515, 0.8528] (n=2)
- H.per_query.rate: 0.5082 [0.3687, 0.6477] (n=2)
- flags: {"EB2-rfridge-256K__s0": {"forgetting_above_L3": true}, "EB2-rfridge-256K__s1": {"forgetting_above_L3": true}}

## EB2-rfridge-1024K
cells: EB2-rfridge-1024K__s0=done, EB2-rfridge-1024K__s1=done
- C.forgetting_mean: 0.2532 [0.2429, 0.2635] (n=2)
- C.forgetting_worst: 0.52 [0.2659, 0.7741] (n=2)
- C.forgetting_worst_transient: 0.56 [0.05175, 1.068] (n=2)
- C.bwt: -0.2476 [-0.2476, -0.2476] (n=2)
- C.final_mean: 0.5783 [0.5624, 0.5941] (n=2)
- D.acquisition_mean: 0.8073 [0.7914, 0.8231] (n=2)
- D.acquired_frac: 1 [1, 1] (n=2)
- D.curve_auc_mean: 0.5225 [0.4987, 0.5463] (n=2)
- B.final_drift_abs_max: 0.8813 [0.5998, 1.163] (n=2)
- H.per_query.rate: 0.3329 [0.3162, 0.3496] (n=2)
- flags: {"EB2-rfridge-1024K__s0": {"forgetting_above_L3": true}, "EB2-rfridge-1024K__s1": {"forgetting_above_L3": true}}

## EB2-replay-16K
cells: EB2-replay-16K__s0=done, EB2-replay-16K__s1=done
- C.forgetting_mean: 0.05378 [0.002272, 0.1053] (n=2)
- C.forgetting_worst: 0.15 [-0.2312, 0.5312] (n=2)
- C.forgetting_worst_transient: 0.18 [0.18, 0.18] (n=2)
- C.bwt: -0.0227 [-0.08452, 0.03911] (n=2)
- C.final_mean: 0.1453 [0.123, 0.1675] (n=2)
- D.acquisition_mean: 0.1663 [0.08684, 0.2457] (n=2)
- D.acquired_frac: 0.0625 [-0.09633, 0.2213] (n=2)
- D.curve_auc_mean: 0.1237 [0.1222, 0.1253] (n=2)
- B.final_drift_abs_max: 5.479 [1.491, 9.467] (n=2)
- H.per_query.rate: 0.6593 [0.2637, 1.055] (n=2)
- flags: {"EB2-replay-16K__s0": {"forgetting_above_L3": true, "no_acquisition": true}, "EB2-replay-16K__s1": {"forgetting_above_L3": true, "no_acquisition": true}}

## EB2-replay-64K
cells: EB2-replay-64K__s0=done, EB2-replay-64K__s1=done
- C.forgetting_mean: 0.1676 [0.1676, 0.1676] (n=2)
- C.forgetting_worst: 0.57 [-0.06531, 1.205] (n=2)
- C.forgetting_worst_transient: 0.58 [-0.1824, 1.342] (n=2)
- C.bwt: -0.1432 [-0.1776, -0.1089] (n=2)
- C.final_mean: 0.2423 [0.1184, 0.3661] (n=2)
- D.acquisition_mean: 0.3748 [0.2191, 0.5304] (n=2)
- D.acquired_frac: 0.85 [0.2147, 1.485] (n=2)
- D.curve_auc_mean: 0.1831 [0.1768, 0.1895] (n=2)
- B.final_drift_abs_max: 8.496 [-5.684, 22.68] (n=2)
- H.per_query.rate: 0.6297 [0.4897, 0.7698] (n=2)
- flags: {"EB2-replay-64K__s0": {"forgetting_above_L3": true}, "EB2-replay-64K__s1": {"forgetting_above_L3": true}}

## EB2-replay-256K
cells: EB2-replay-256K__s0=done, EB2-replay-256K__s1=done
- C.forgetting_mean: 0.22 [0.1994, 0.2406] (n=2)
- C.forgetting_worst: 0.47 [0.3429, 0.5971] (n=2)
- C.forgetting_worst_transient: 0.56 [-0.7106, 1.831] (n=2)
- C.bwt: -0.2078 [-0.2387, -0.1769] (n=2)
- C.final_mean: 0.39 [0.3709, 0.4091] (n=2)
- D.acquisition_mean: 0.5822 [0.5727, 0.5918] (n=2)
- D.acquired_frac: 1 [1, 1] (n=2)
- D.curve_auc_mean: 0.2663 [0.2608, 0.2719] (n=2)
- B.final_drift_abs_max: 6.951 [1.01, 12.89] (n=2)
- H.per_query.rate: 0.5357 [0.373, 0.6983] (n=2)
- flags: {"EB2-replay-256K__s0": {"forgetting_above_L3": true}, "EB2-replay-256K__s1": {"forgetting_above_L3": true}}

## EB2-replay-1024K
cells: EB2-replay-1024K__s0=done, EB2-replay-1024K__s1=done
- C.forgetting_mean: 0.3535 [-0.09292, 0.7999] (n=2)
- C.forgetting_worst: 0.56 [-0.2024, 1.322] (n=2)
- C.forgetting_worst_transient: 0.65 [0.5229, 0.7771] (n=2)
- C.bwt: -0.3489 [-0.7851, 0.08721] (n=2)
- C.final_mean: 0.501 [0.1643, 0.8377] (n=2)
- D.acquisition_mean: 0.8237 [0.757, 0.8905] (n=2)
- D.acquired_frac: 1 [1, 1] (n=2)
- D.curve_auc_mean: 0.4209 [0.3503, 0.4916] (n=2)
- B.final_drift_abs_max: 9.309 [4.061, 14.56] (n=2)
- H.per_query.rate: 0.4899 [0.1114, 0.8684] (n=2)
- flags: {"EB2-replay-1024K__s0": {"forgetting_above_L3": true}, "EB2-replay-1024K__s1": {"forgetting_above_L3": true}}

## EB4-routed-16K
cells: EB4-routed-16K__s0=done, EB4-routed-16K__s1=done
- C.forgetting_mean: 0.1479 [0.0111, 0.2846] (n=2)
- C.forgetting_worst: 0.4232 [-0.8662, 1.713] (n=2)
- C.forgetting_worst_transient: 0.5254 [-0.8343, 1.885] (n=2)
- C.bwt: -0.07245 [-0.3204, 0.1755] (n=2)
- C.final_mean: -0.02053 [-0.03563, -0.00543] (n=2)
- D.acquisition_mean: 0.05193 [-0.2111, 0.3149] (n=2)
- D.acquired_frac: 0.35 [-1.556, 2.256] (n=2)
- D.curve_auc_mean: -0.1816 [-0.7808, 0.4176] (n=2)
- G.novel_final_mean: -0.3997 [-3.519, 2.72] (n=2)
- G.novel_gain: -0.1232 [-1.36, 1.114] (n=2)
- B.final_drift_abs_max: 2.426 [1.546, 3.306] (n=2)
- H.per_query.rate: 0.5344 [-0.02152, 1.09] (n=2)
- flags: {"EB4-routed-16K__s0": {"forgetting_above_L3": true, "routing_impure": true}, "EB4-routed-16K__s1": {"forgetting_above_L3": true, "no_acquisition": true, "routing_impure": true}}

## EB4-routed-64K
cells: EB4-routed-64K__s0=done, EB4-routed-64K__s1=done
- C.forgetting_mean: 0.04503 [-0.07955, 0.1696] (n=2)
- C.forgetting_worst: 0.1592 [-0.5609, 0.8793] (n=2)
- C.forgetting_worst_transient: 0.2857 [0.2509, 0.3205] (n=2)
- C.bwt: 0.4206 [-1.233, 2.074] (n=2)
- C.final_mean: 0.0515 [-0.1837, 0.2867] (n=2)
- D.acquisition_mean: -0.3691 [-1.787, 1.049] (n=2)
- D.acquired_frac: 0 [0, 0] (n=2)
- D.curve_auc_mean: -0.5609 [-1.577, 0.4549] (n=2)
- G.novel_final_mean: -0.4786 [-3.079, 2.122] (n=2)
- G.novel_gain: -0.2021 [-0.9196, 0.5154] (n=2)
- B.final_drift_abs_max: 4.014 [-0.9952, 9.023] (n=2)
- H.per_query.rate: 0.3802 [-0.1227, 0.8832] (n=2)
- flags: {"EB4-routed-64K__s0": {"forgetting_above_L3": true, "no_acquisition": true, "routing_impure": true}, "EB4-routed-64K__s1": {"forgetting_above_L3": true, "no_acquisition": true, "routing_impure": true}}

## EB4-routed-256K
cells: EB4-routed-256K__s0=done, EB4-routed-256K__s1=done
- C.forgetting_mean: 0.03071 [0.02247, 0.03895] (n=2)
- C.forgetting_worst: 0.2199 [-0.5158, 0.9556] (n=2)
- C.forgetting_worst_transient: 0.5972 [-1.113, 2.308] (n=2)
- C.bwt: 0.4435 [0.1687, 0.7183] (n=2)
- C.final_mean: -0.1069 [-0.9116, 0.6979] (n=2)
- D.acquisition_mean: -0.5504 [-1.08, -0.02039] (n=2)
- D.acquired_frac: 0 [0, 0] (n=2)
- D.curve_auc_mean: -0.6895 [-0.9864, -0.3926] (n=2)
- G.novel_final_mean: -0.7233 [-2.176, 0.7296] (n=2)
- G.novel_gain: -0.4468 [-0.8765, -0.01711] (n=2)
- B.final_drift_abs_max: 5.689 [-8.98, 20.36] (n=2)
- H.per_query.rate: 0.3609 [0.3014, 0.4205] (n=2)
- flags: {"EB4-routed-256K__s0": {"forgetting_above_L3": true, "no_acquisition": true, "routing_impure": true}, "EB4-routed-256K__s1": {"forgetting_above_L3": true, "no_acquisition": true, "routing_impure": true}}

## EB4-routed-1024K
cells: EB4-routed-1024K__s0=done, EB4-routed-1024K__s1=done
- C.forgetting_mean: 0.1365 [-0.5401, 0.8131] (n=2)
- C.forgetting_worst: 0.3525 [-0.2197, 0.9246] (n=2)
- C.forgetting_worst_transient: 0.6054 [-0.1036, 1.314] (n=2)
- C.bwt: 0.0284 [-1.208, 1.265] (n=2)
- C.final_mean: -0.4451 [-0.8581, -0.03217] (n=2)
- D.acquisition_mean: -0.4735 [-1.297, 0.35] (n=2)
- D.acquired_frac: 0 [0, 0] (n=2)
- D.curve_auc_mean: -0.5728 [-1.976, 0.8305] (n=2)
- G.novel_final_mean: -0.9375 [-1.2, -0.6755] (n=2)
- G.novel_gain: -0.661 [-2.282, 0.9596] (n=2)
- B.final_drift_abs_max: 5.501 [2.672, 8.331] (n=2)
- H.per_query.rate: 0.4594 [-0.03034, 0.9491] (n=2)
- flags: {"EB4-routed-1024K__s0": {"forgetting_above_L3": true, "no_acquisition": true, "routing_impure": true}, "EB4-routed-1024K__s1": {"forgetting_above_L3": true, "no_acquisition": true, "routing_impure": true}}

## EB4-hashmap-16K
cells: EB4-hashmap-16K__s0=done, EB4-hashmap-16K__s1=done
- C.forgetting_mean: 0.08686 [-0.5454, 0.7192] (n=2)
- C.forgetting_worst: 0.2492 [-2.013, 2.511] (n=2)
- C.forgetting_worst_transient: 0.3323 [-1.439, 2.104] (n=2)
- C.bwt: -0.02653 [-0.2833, 0.2302] (n=2)
- C.final_mean: -0.2557 [-2.541, 2.03] (n=2)
- D.acquisition_mean: -0.2291 [-2.258, 1.8] (n=2)
- D.acquired_frac: 0 [0, 0] (n=2)
- D.curve_auc_mean: -0.2744 [-2.498, 1.949] (n=2)
- G.novel_final_mean: -0.3644 [-3.378, 2.649] (n=2)
- G.novel_gain: -0.08783 [-1.219, 1.043] (n=2)
- B.final_drift_abs_max: 2.403 [-3.851, 8.658] (n=2)
- H.per_query.rate: 0.5203 [0.4475, 0.5931] (n=2)
- flags: {"EB4-hashmap-16K__s0": {"forgetting_above_L3": true, "no_acquisition": true}, "EB4-hashmap-16K__s1": {"forgetting_above_L3": true, "no_acquisition": true}}

## EB4-hashmap-64K
cells: EB4-hashmap-64K__s0=done, EB4-hashmap-64K__s1=done
- C.forgetting_mean: 0.1267 [-0.7547, 1.008] (n=2)
- C.forgetting_worst: 0.3443 [-1.947, 2.636] (n=2)
- C.forgetting_worst_transient: 0.3569 [-1.775, 2.488] (n=2)
- C.bwt: -0.06823 [-0.5649, 0.4284] (n=2)
- C.final_mean: -0.3068 [-2.734, 2.121] (n=2)
- D.acquisition_mean: -0.2386 [-2.17, 1.692] (n=2)
- D.acquired_frac: 0 [0, 0] (n=2)
- D.curve_auc_mean: -0.2765 [-2.496, 1.943] (n=2)
- G.novel_final_mean: -0.4067 [-3.333, 2.519] (n=2)
- G.novel_gain: -0.1302 [-1.173, 0.913] (n=2)
- B.final_drift_abs_max: 2.747 [0.8605, 4.634] (n=2)
- H.per_query.rate: 0.5229 [0.5229, 0.5229] (n=2)
- flags: {"EB4-hashmap-64K__s0": {"forgetting_above_L3": true, "no_acquisition": true}, "EB4-hashmap-64K__s1": {"forgetting_above_L3": true, "no_acquisition": true}}

## EB4-hashmap-256K
cells: EB4-hashmap-256K__s0=done, EB4-hashmap-256K__s1=done
- C.forgetting_mean: 0.1385 [-0.666, 0.943] (n=2)
- C.forgetting_worst: 0.3809 [-1.7, 2.462] (n=2)
- C.forgetting_worst_transient: 0.3809 [-1.7, 2.462] (n=2)
- C.bwt: -0.08529 [-0.4458, 0.2752] (n=2)
- C.final_mean: -0.3238 [-2.615, 1.968] (n=2)
- D.acquisition_mean: -0.2386 [-2.17, 1.692] (n=2)
- D.acquired_frac: 0 [0, 0] (n=2)
- D.curve_auc_mean: -0.2765 [-2.496, 1.943] (n=2)
- G.novel_final_mean: -0.4258 [-3.273, 2.422] (n=2)
- G.novel_gain: -0.1493 [-1.114, 0.8157] (n=2)
- B.final_drift_abs_max: 3.21 [-1.443, 7.862] (n=2)
- H.per_query.rate: 0.5167 [0.5167, 0.5167] (n=2)
- flags: {"EB4-hashmap-256K__s0": {"forgetting_above_L3": true, "no_acquisition": true}, "EB4-hashmap-256K__s1": {"forgetting_above_L3": true, "no_acquisition": true}}

## EB4-hashmap-1024K
cells: EB4-hashmap-1024K__s0=done, EB4-hashmap-1024K__s1=done
- C.forgetting_mean: 0.1385 [-0.666, 0.943] (n=2)
- C.forgetting_worst: 0.3809 [-1.7, 2.462] (n=2)
- C.forgetting_worst_transient: 0.3809 [-1.7, 2.462] (n=2)
- C.bwt: -0.08529 [-0.4458, 0.2752] (n=2)
- C.final_mean: -0.3238 [-2.615, 1.968] (n=2)
- D.acquisition_mean: -0.2386 [-2.17, 1.692] (n=2)
- D.acquired_frac: 0 [0, 0] (n=2)
- D.curve_auc_mean: -0.2765 [-2.496, 1.943] (n=2)
- G.novel_final_mean: -0.4258 [-3.273, 2.422] (n=2)
- G.novel_gain: -0.1493 [-1.114, 0.8157] (n=2)
- B.final_drift_abs_max: 3.21 [-1.443, 7.862] (n=2)
- H.per_query.rate: 0.5167 [0.5167, 0.5167] (n=2)
- flags: {"EB4-hashmap-1024K__s0": {"forgetting_above_L3": true, "no_acquisition": true}, "EB4-hashmap-1024K__s1": {"forgetting_above_L3": true, "no_acquisition": true}}

## EB4-knn-16K
cells: EB4-knn-16K__s0=done, EB4-knn-16K__s1=done
- C.forgetting_mean: 0.2014 [-0.009704, 0.4124] (n=2)
- C.forgetting_worst: 0.5906 [-2.652, 3.833] (n=2)
- C.forgetting_worst_transient: 0.63 [-2.336, 3.596] (n=2)
- C.bwt: -0.1126 [-0.24, 0.01467] (n=2)
- C.final_mean: 0.08511 [0.03955, 0.1307] (n=2)
- D.acquisition_mean: 0.1978 [0.02488, 0.3706] (n=2)
- D.acquired_frac: 0.6 [-0.6706, 1.871] (n=2)
- D.curve_auc_mean: -0.02452 [-0.8973, 0.8483] (n=2)
- G.novel_final_mean: -0.3698 [-3.127, 2.388] (n=2)
- G.novel_gain: -0.09326 [-0.9681, 0.7816] (n=2)
- B.final_drift_abs_max: 2.204 [-0.046, 4.454] (n=2)
- H.per_query.rate: 0.562 [0.3436, 0.7804] (n=2)
- flags: {"EB4-knn-16K__s0": {"forgetting_above_L3": true}, "EB4-knn-16K__s1": {"forgetting_above_L3": true}}

## EB4-knn-64K
cells: EB4-knn-64K__s0=done, EB4-knn-64K__s1=done
- C.forgetting_mean: 0.1243 [0.03215, 0.2164] (n=2)
- C.forgetting_worst: 0.2929 [-0.01338, 0.5991] (n=2)
- C.forgetting_worst_transient: 0.4311 [0.1033, 0.759] (n=2)
- C.bwt: -0.07475 [-0.2185, 0.06895] (n=2)
- C.final_mean: 0.303 [-0.0787, 0.6848] (n=2)
- D.acquisition_mean: 0.3778 [0.1397, 0.6158] (n=2)
- D.acquired_frac: 1 [1, 1] (n=2)
- D.curve_auc_mean: 0.09076 [-0.245, 0.4266] (n=2)
- G.novel_final_mean: -0.3045 [-3.709, 3.1] (n=2)
- G.novel_gain: -0.028 [-1.55, 1.494] (n=2)
- B.final_drift_abs_max: 1.915 [1.898, 1.931] (n=2)
- H.per_query.rate: 0.5276 [0.5078, 0.5475] (n=2)
- flags: {"EB4-knn-64K__s0": {"forgetting_above_L3": true}, "EB4-knn-64K__s1": {"forgetting_above_L3": true}}

## EB4-knn-256K
cells: EB4-knn-256K__s0=done, EB4-knn-256K__s1=done
- C.forgetting_mean: 0.03475 [-0.2197, 0.2892] (n=2)
- C.forgetting_worst: 0.1438 [-1.145, 1.433] (n=2)
- C.forgetting_worst_transient: 0.4395 [-0.9753, 1.854] (n=2)
- C.bwt: 0.1314 [-0.2644, 0.5273] (n=2)
- C.final_mean: 0.5105 [-0.1452, 1.166] (n=2)
- D.acquisition_mean: 0.3791 [0.1192, 0.639] (n=2)
- D.acquired_frac: 1 [1, 1] (n=2)
- D.curve_auc_mean: 0.09076 [-0.245, 0.4266] (n=2)
- G.novel_final_mean: -0.2715 [-3.913, 3.37] (n=2)
- G.novel_gain: 0.005066 [-1.754, 1.764] (n=2)
- B.final_drift_abs_max: 2.068 [0.438, 3.699] (n=2)
- H.per_query.rate: 0.3536 [0.02937, 0.6779] (n=2)
- flags: {"EB4-knn-256K__s0": {"forgetting_above_L3": true}, "EB4-knn-256K__s1": {"forgetting_above_L3": true}}

## EB4-knn-1024K
cells: EB4-knn-1024K__s0=done, EB4-knn-1024K__s1=done
- C.forgetting_mean: 0.03475 [-0.2197, 0.2892] (n=2)
- C.forgetting_worst: 0.1438 [-1.145, 1.433] (n=2)
- C.forgetting_worst_transient: 0.4395 [-0.9753, 1.854] (n=2)
- C.bwt: 0.1314 [-0.2644, 0.5273] (n=2)
- C.final_mean: 0.5105 [-0.1452, 1.166] (n=2)
- D.acquisition_mean: 0.3791 [0.1192, 0.639] (n=2)
- D.acquired_frac: 1 [1, 1] (n=2)
- D.curve_auc_mean: 0.09076 [-0.245, 0.4266] (n=2)
- G.novel_final_mean: -0.2715 [-3.913, 3.37] (n=2)
- G.novel_gain: 0.005066 [-1.754, 1.764] (n=2)
- B.final_drift_abs_max: 2.068 [0.438, 3.699] (n=2)
- H.per_query.rate: 0.3536 [0.02937, 0.6779] (n=2)
- flags: {"EB4-knn-1024K__s0": {"forgetting_above_L3": true}, "EB4-knn-1024K__s1": {"forgetting_above_L3": true}}

## EB4-rfridge-16K
cells: EB4-rfridge-16K__s0=done, EB4-rfridge-16K__s1=done
- C.forgetting_mean: 0.1303 [-0.1937, 0.4543] (n=2)
- C.forgetting_worst: 0.3216 [-0.4114, 1.055] (n=2)
- C.forgetting_worst_transient: 0.5219 [-0.5104, 1.554] (n=2)
- C.bwt: -0.06205 [-0.3311, 0.207] (n=2)
- C.final_mean: 0.1075 [-0.2525, 0.4674] (n=2)
- D.acquisition_mean: 0.1695 [0.07857, 0.2604] (n=2)
- D.acquired_frac: 0.6 [-0.6706, 1.871] (n=2)
- D.curve_auc_mean: -0.01563 [-0.461, 0.4297] (n=2)
- G.novel_final_mean: -0.2786 [-2.872, 2.315] (n=2)
- G.novel_gain: -0.002088 [-0.7133, 0.7092] (n=2)
- B.final_drift_abs_max: 1.464 [1.429, 1.5] (n=2)
- H.per_query.rate: 0.5276 [0.3886, 0.6666] (n=2)
- flags: {"EB4-rfridge-16K__s0": {"forgetting_above_L3": true}, "EB4-rfridge-16K__s1": {"forgetting_above_L3": true}}

## EB4-rfridge-64K
cells: EB4-rfridge-64K__s0=done, EB4-rfridge-64K__s1=done
- C.forgetting_mean: 0.1266 [0.07957, 0.1736] (n=2)
- C.forgetting_worst: 0.3558 [0.1759, 0.5357] (n=2)
- C.forgetting_worst_transient: 0.5342 [-0.1841, 1.252] (n=2)
- C.bwt: -0.05494 [-0.1382, 0.02837] (n=2)
- C.final_mean: 0.2228 [0.08701, 0.3586] (n=2)
- D.acquisition_mean: 0.2777 [0.2253, 0.3302] (n=2)
- D.acquired_frac: 0.85 [0.2147, 1.485] (n=2)
- D.curve_auc_mean: 0.02701 [-0.3579, 0.4119] (n=2)
- G.novel_final_mean: -0.3188 [-3.985, 3.347] (n=2)
- G.novel_gain: -0.04232 [-1.826, 1.741] (n=2)
- B.final_drift_abs_max: 2.214 [0.02762, 4.399] (n=2)
- H.per_query.rate: 0.5224 [0.3172, 0.7275] (n=2)
- flags: {"EB4-rfridge-64K__s0": {"forgetting_above_L3": true}, "EB4-rfridge-64K__s1": {"forgetting_above_L3": true}}

## EB4-rfridge-256K
cells: EB4-rfridge-256K__s0=done, EB4-rfridge-256K__s1=done
- C.forgetting_mean: 0.08361 [-0.129, 0.2963] (n=2)
- C.forgetting_worst: 0.2567 [-0.718, 1.232] (n=2)
- C.forgetting_worst_transient: 0.5074 [-0.8204, 1.835] (n=2)
- C.bwt: 0.006325 [-0.01655, 0.0292] (n=2)
- C.final_mean: 0.4529 [0.2555, 0.6503] (n=2)
- D.acquisition_mean: 0.4466 [0.2721, 0.6211] (n=2)
- D.acquired_frac: 1 [1, 1] (n=2)
- D.curve_auc_mean: 0.1318 [-0.2326, 0.4963] (n=2)
- G.novel_final_mean: -0.1824 [-3.072, 2.707] (n=2)
- G.novel_gain: 0.09416 [-0.9124, 1.101] (n=2)
- B.final_drift_abs_max: 2.116 [-0.4552, 4.687] (n=2)
- H.per_query.rate: 0.4677 [0.2295, 0.7059] (n=2)
- flags: {"EB4-rfridge-256K__s0": {"forgetting_above_L3": true}, "EB4-rfridge-256K__s1": {"forgetting_above_L3": true}}

## EB4-rfridge-1024K
cells: EB4-rfridge-1024K__s0=done, EB4-rfridge-1024K__s1=done
- C.forgetting_mean: 0.05012 [-0.2054, 0.3056] (n=2)
- C.forgetting_worst: 0.142 [-0.8318, 1.116] (n=2)
- C.forgetting_worst_transient: 0.3643 [-1.035, 1.764] (n=2)
- C.bwt: 0.02684 [-0.1439, 0.1976] (n=2)
- C.final_mean: 0.5743 [0.5014, 0.6473] (n=2)
- D.acquisition_mean: 0.5475 [0.4497, 0.6453] (n=2)
- D.acquired_frac: 1 [1, 1] (n=2)
- D.curve_auc_mean: 0.2117 [-0.2782, 0.7017] (n=2)
- G.novel_final_mean: -0.2244 [-3.615, 3.166] (n=2)
- G.novel_gain: 0.05213 [-1.456, 1.56] (n=2)
- B.final_drift_abs_max: 1.905 [1.535, 2.275] (n=2)
- H.per_query.rate: 0.4443 [0.2259, 0.6627] (n=2)
- flags: {"EB4-rfridge-1024K__s0": {"forgetting_above_L3": true}, "EB4-rfridge-1024K__s1": {"forgetting_above_L3": true}}

## EB4-replay-16K
cells: EB4-replay-16K__s0=done, EB4-replay-16K__s1=done
- C.forgetting_mean: 0.06748 [-0.3719, 0.5069] (n=2)
- C.forgetting_worst: 0.2406 [-1.662, 2.144] (n=2)
- C.forgetting_worst_transient: 0.4953 [-1.164, 2.154] (n=2)
- C.bwt: 0.3467 [-1.33, 2.023] (n=2)
- C.final_mean: 0.1178 [-0.379, 0.6146] (n=2)
- D.acquisition_mean: -0.2289 [-2.402, 1.945] (n=2)
- D.acquired_frac: 0.05 [-0.5853, 0.6853] (n=2)
- D.curve_auc_mean: -0.4292 [-3.888, 3.03] (n=2)
- G.novel_final_mean: -0.3094 [-3.357, 2.739] (n=2)
- G.novel_gain: 0.3776 [-0.0116, 0.7668] (n=2)
- B.final_drift_abs_max: 2.429 [-3.077, 7.935] (n=2)
- H.per_query.rate: 0.2922 [0.007621, 0.5768] (n=2)
- flags: {"EB4-replay-16K__s0": {"forgetting_above_L3": true, "no_acquisition": true}, "EB4-replay-16K__s1": {"forgetting_above_L3": true, "no_acquisition": true}}

## EB4-replay-64K
cells: EB4-replay-64K__s0=done, EB4-replay-64K__s1=done
- C.forgetting_mean: 0.09086 [0.08832, 0.09341] (n=2)
- C.forgetting_worst: 0.3064 [-0.6821, 1.295] (n=2)
- C.forgetting_worst_transient: 0.3946 [0.2621, 0.5272] (n=2)
- C.bwt: 0.406 [-0.8512, 1.663] (n=2)
- C.final_mean: 0.421 [0.3342, 0.5078] (n=2)
- D.acquisition_mean: 0.01495 [-1.155, 1.185] (n=2)
- D.acquired_frac: 0.45 [-2.727, 3.627] (n=2)
- D.curve_auc_mean: -0.2209 [-1.187, 0.7449] (n=2)
- G.novel_final_mean: -0.2129 [-2.583, 2.157] (n=2)
- G.novel_gain: 0.3065 [-0.4226, 1.036] (n=2)
- B.final_drift_abs_max: 3.082 [2.861, 3.303] (n=2)
- H.per_query.rate: 0.2745 [-0.1557, 0.7046] (n=2)
- flags: {"EB4-replay-64K__s0": {"forgetting_above_L3": true}, "EB4-replay-64K__s1": {"forgetting_above_L3": true, "no_acquisition": true}}

## EB4-replay-256K
cells: EB4-replay-256K__s0=done, EB4-replay-256K__s1=done
- C.forgetting_mean: 0.09359 [0.08086, 0.1063] (n=2)
- C.forgetting_worst: 0.3868 [-1.207, 1.981] (n=2)
- C.forgetting_worst_transient: 0.6303 [-0.8693, 2.13] (n=2)
- C.bwt: 0.4071 [-0.8481, 1.662] (n=2)
- C.final_mean: 0.5585 [0.2339, 0.8832] (n=2)
- D.acquisition_mean: 0.1514 [-0.7791, 1.082] (n=2)
- D.acquired_frac: 0.65 [-1.256, 2.556] (n=2)
- D.curve_auc_mean: -0.1251 [-0.6146, 0.3644] (n=2)
- G.novel_final_mean: -0.2199 [-3.565, 3.125] (n=2)
- G.novel_gain: 0.5589 [-1.803, 2.921] (n=2)
- B.final_drift_abs_max: 2.704 [1.373, 4.036] (n=2)
- H.per_query.rate: 0.2536 [-0.2824, 0.7897] (n=2)
- flags: {"EB4-replay-256K__s0": {"forgetting_above_L3": true}, "EB4-replay-256K__s1": {"forgetting_above_L3": true}}

## EB4-replay-1024K
cells: EB4-replay-1024K__s0=done, EB4-replay-1024K__s1=done
- C.forgetting_mean: 0.08061 [-0.01804, 0.1793] (n=2)
- C.forgetting_worst: 0.332 [-0.14, 0.804] (n=2)
- C.forgetting_worst_transient: 0.5343 [-0.7453, 1.814] (n=2)
- C.bwt: 0.4166 [-1.045, 1.878] (n=2)
- C.final_mean: 0.6267 [0.5495, 0.7039] (n=2)
- D.acquisition_mean: 0.21 [-1.174, 1.594] (n=2)
- D.acquired_frac: 0.7 [-0.5706, 1.971] (n=2)
- D.curve_auc_mean: 0.05825 [-1.16, 1.276] (n=2)
- G.novel_final_mean: -0.1174 [-2.901, 2.666] (n=2)
- G.novel_gain: 0.582 [-0.3548, 1.519] (n=2)
- B.final_drift_abs_max: 2.967 [2.23, 3.704] (n=2)
- H.per_query.rate: 0.2406 [-0.3285, 0.8098] (n=2)
- flags: {"EB4-replay-1024K__s0": {"forgetting_above_L3": true}, "EB4-replay-1024K__s1": {"forgetting_above_L3": true}}
