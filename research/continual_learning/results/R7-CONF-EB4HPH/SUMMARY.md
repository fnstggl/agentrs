# R7-CONF-EB4HPH summary (generated from metrics.json files by clr.evalx.runner summarize)

Mean [95% t-interval] over completed seeds; per-seed values in SUMMARY.json. Cells without DONE.json are not included and are listed as missing/failed.

## 2M-routeL-ph
cells: 2M-routeL-ph__sealed0=done, 2M-routeL-ph__sealed1=done, 2M-routeL-ph__sealed2=done, 2M-routeL-ph__sealed3=done, 2M-routeL-ph__sealed4=done, 2M-routeL-ph__sealed5=done, 2M-routeL-ph__sealed6=done, 2M-routeL-ph__sealed7=done, 2M-routeL-ph__sealed8=done, 2M-routeL-ph__sealed9=done
- C.forgetting_mean: 0.03603 [0.02335, 0.04871] (n=10)
- C.forgetting_worst: 0.1309 [0.08605, 0.1757] (n=10)
- C.forgetting_worst_transient: 0.3183 [0.2199, 0.4168] (n=10)
- C.bwt: 0.07856 [0.04974, 0.1074] (n=10)
- C.final_mean: 0.6535 [0.5984, 0.7085] (n=10)
- D.acquisition_mean: 0.5749 [0.5087, 0.6412] (n=10)
- D.acquired_frac: 0.96 [0.9231, 0.9969] (n=10)
- D.ratio_to_fresh_acquisition: 0.9352 [0.8797, 0.9907] (n=10)
- D.late_ratio_to_fresh: 1.045 [0.8723, 1.217] (n=10)
- D.curve_auc_mean: 0.4456 [0.3717, 0.5195] (n=10)
- G.forward_transfer_vs_fresh: 0.4013 [0.3391, 0.4635] (n=10)
- G.novel_final_mean: 0.6168 [0.5549, 0.6786] (n=10)
- G.novel_gain: 0.7777 [0.7336, 0.8218] (n=10)
- B.final_drift_abs_max: 3.422 [2.476, 4.369] (n=10)
- H.per_query.rate: 0.351 [0.3203, 0.3818] (n=10)
- M.max_state_bytes: 2.082e+06 [2.082e+06, 2.082e+06] (n=10)
- M.cpu_train_s: 0.2384 [0.2319, 0.2448] (n=10)
- M.cpu_total_s: 4.111 [4.045, 4.177] (n=10)
- flags: {"2M-routeL-ph__sealed0": {"forgetting_above_L3": true}, "2M-routeL-ph__sealed1": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "2M-routeL-ph__sealed2": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "2M-routeL-ph__sealed3": {"forgetting_above_L3": true}, "2M-routeL-ph__sealed4": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "2M-routeL-ph__sealed5": {"forgetting_above_L3": true}, "2M-routeL-ph__sealed6": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "2M-routeL-ph__sealed7": {"forgetting_above_L3": true}, "2M-routeL-ph__sealed8": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "2M-routeL-ph__sealed9": {"forgetting_above_L3": true}}
