# R7-CONF-EB4LONGPH summary (generated from metrics.json files by clr.evalx.runner summarize)

Mean [95% t-interval] over completed seeds; per-seed values in SUMMARY.json. Cells without DONE.json are not included and are listed as missing/failed.

## 1M-routeL-ph
cells: 1M-routeL-ph__sealed0=done, 1M-routeL-ph__sealed1=done, 1M-routeL-ph__sealed2=done, 1M-routeL-ph__sealed3=done, 1M-routeL-ph__sealed4=done, 1M-routeL-ph__sealed5=done, 1M-routeL-ph__sealed6=done, 1M-routeL-ph__sealed7=done, 1M-routeL-ph__sealed8=done, 1M-routeL-ph__sealed9=done
- C.forgetting_mean: 0.003817 [0.001479, 0.006156] (n=10)
- C.forgetting_worst: 0.01967 [0.007125, 0.03221] (n=10)
- C.forgetting_worst_transient: 0.07581 [0.03353, 0.1181] (n=10)
- C.bwt: 0.0356 [0.02602, 0.04517] (n=10)
- C.final_mean: 0.9452 [0.9274, 0.963] (n=10)
- D.acquisition_mean: 0.9096 [0.8875, 0.9317] (n=10)
- D.acquired_frac: 1 [1, 1] (n=10)
- D.ratio_to_fresh_acquisition: 1.012 [0.9937, 1.031] (n=10)
- D.late_ratio_to_fresh: 1.023 [0.983, 1.062] (n=10)
- D.curve_auc_mean: 0.841 [0.8138, 0.8681] (n=10)
- G.forward_transfer_vs_fresh: 0.7699 [0.6963, 0.8435] (n=10)
- G.novel_final_mean: 0.9318 [0.9047, 0.959] (n=10)
- G.novel_gain: 1.078 [1.004, 1.152] (n=10)
- B.final_drift_abs_max: 2.088 [1.832, 2.345] (n=10)
- H.per_query.rate: 0.1308 [0.1111, 0.1505] (n=10)
- M.max_state_bytes: 1.026e+06 [1.026e+06, 1.026e+06] (n=10)
- M.cpu_train_s: 2.251 [2.219, 2.283] (n=10)
- M.cpu_total_s: 30.12 [28.73, 31.51] (n=10)
- flags: {"1M-routeL-ph__sealed0": {"forgetting_above_L3": true}, "1M-routeL-ph__sealed3": {"forgetting_above_L3": true}, "1M-routeL-ph__sealed5": {"forgetting_above_L3": true}, "1M-routeL-ph__sealed6": {"forgetting_above_L3": true, "plasticity_below_fresh": true}}

## 16M-routeL-ph
cells: 16M-routeL-ph__sealed0=done, 16M-routeL-ph__sealed1=done, 16M-routeL-ph__sealed2=done, 16M-routeL-ph__sealed3=done, 16M-routeL-ph__sealed4=done, 16M-routeL-ph__sealed5=done, 16M-routeL-ph__sealed6=done, 16M-routeL-ph__sealed7=done, 16M-routeL-ph__sealed8=done, 16M-routeL-ph__sealed9=done
- C.forgetting_mean: 0.005215 [0.002711, 0.007719] (n=10)
- C.forgetting_worst: 0.02539 [0.00975, 0.04102] (n=10)
- C.forgetting_worst_transient: 0.09933 [0.05671, 0.1419] (n=10)
- C.bwt: 0.02487 [0.01767, 0.03207] (n=10)
- C.final_mean: 0.9593 [0.9422, 0.9764] (n=10)
- D.acquisition_mean: 0.9344 [0.9137, 0.9552] (n=10)
- D.acquired_frac: 1 [1, 1] (n=10)
- D.ratio_to_fresh_acquisition: 1.002 [0.9833, 1.022] (n=10)
- D.late_ratio_to_fresh: 1.006 [0.972, 1.04] (n=10)
- D.curve_auc_mean: 0.8604 [0.8333, 0.8875] (n=10)
- G.forward_transfer_vs_fresh: 0.7825 [0.7082, 0.8567] (n=10)
- G.novel_final_mean: 0.9457 [0.9193, 0.9721] (n=10)
- G.novel_gain: 1.092 [1.018, 1.166] (n=10)
- B.final_drift_abs_max: 2.026 [1.716, 2.336] (n=10)
- H.per_query.rate: 0.09521 [0.06466, 0.1258] (n=10)
- M.max_state_bytes: 1.673e+07 [1.673e+07, 1.673e+07] (n=10)
- M.cpu_train_s: 7.023 [6.713, 7.333] (n=10)
- M.cpu_total_s: 96.57 [94.09, 99.06] (n=10)
- flags: {"16M-routeL-ph__sealed0": {"forgetting_above_L3": true}, "16M-routeL-ph__sealed3": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "16M-routeL-ph__sealed5": {"forgetting_above_L3": true}, "16M-routeL-ph__sealed6": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "16M-routeL-ph__sealed8": {"forgetting_above_L3": true}}
