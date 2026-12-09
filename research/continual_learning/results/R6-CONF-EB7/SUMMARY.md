# R6-CONF-EB7 summary (generated from metrics.json files by clr.evalx.runner summarize)

Mean [95% t-interval] over completed seeds; per-seed values in SUMMARY.json. Cells without DONE.json are not included and are listed as missing/failed.

## 128K-replay
cells: 128K-replay__sealed0=done, 128K-replay__sealed1=done, 128K-replay__sealed2=done, 128K-replay__sealed3=done, 128K-replay__sealed4=done, 128K-replay__sealed5=done, 128K-replay__sealed6=done, 128K-replay__sealed7=done, 128K-replay__sealed8=done, 128K-replay__sealed9=done
- C.forgetting_mean: 0.9617 [0.7895, 1.134] (n=10)
- C.forgetting_worst: 1.921 [1.851, 1.99] (n=10)
- C.forgetting_worst_transient: 1.955 [1.934, 1.977] (n=10)
- C.bwt: -0.8883 [-1.034, -0.7423] (n=10)
- C.final_mean: 0.02788 [-0.1628, 0.2185] (n=10)
- D.acquisition_mean: 0.8316 [0.7611, 0.9021] (n=10)
- D.acquired_frac: 0.9857 [0.9693, 1.002] (n=10)
- D.ratio_to_fresh_acquisition: 1.641 [1.175, 2.108] (n=10)
- D.late_ratio_to_fresh: 1.261 [1.171, 1.35] (n=10)
- D.curve_auc_mean: 0.6932 [0.5817, 0.8047] (n=10)
- G.forward_transfer_vs_fresh: 1.171 [0.995, 1.347] (n=10)
- B.final_drift_abs_max: 2.694 [2.124, 3.264] (n=10)
- H.per_query.rate: 0.6649 [0.6389, 0.691] (n=10)
- M.max_state_bytes: 1.301e+05 [1.301e+05, 1.301e+05] (n=10)
- M.cpu_train_s: 1.361 [1.258, 1.465] (n=10)
- M.cpu_total_s: 14.15 [13.66, 14.63] (n=10)
- flags: {"128K-replay__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "128K-replay__sealed1": {"forgetting_above_L3": true}, "128K-replay__sealed2": {"forgetting_above_L3": true}, "128K-replay__sealed3": {"forgetting_above_L3": true}, "128K-replay__sealed4": {"forgetting_above_L3": true}, "128K-replay__sealed5": {"forgetting_above_L3": true}, "128K-replay__sealed6": {"forgetting_above_L3": true}, "128K-replay__sealed7": {"forgetting_above_L3": true}, "128K-replay__sealed8": {"forgetting_above_L3": true}, "128K-replay__sealed9": {"forgetting_above_L3": true}}

## 128K-derpp
cells: 128K-derpp__sealed0=done, 128K-derpp__sealed1=done, 128K-derpp__sealed2=done, 128K-derpp__sealed3=done, 128K-derpp__sealed4=done, 128K-derpp__sealed5=done, 128K-derpp__sealed6=done, 128K-derpp__sealed7=done, 128K-derpp__sealed8=done, 128K-derpp__sealed9=done
- C.forgetting_mean: 1.145 [1.091, 1.199] (n=10)
- C.forgetting_worst: 1.9 [1.847, 1.954] (n=10)
- C.forgetting_worst_transient: 1.9 [1.847, 1.954] (n=10)
- C.bwt: -1.02 [-1.133, -0.9063] (n=10)
- C.final_mean: -0.2094 [-0.2446, -0.1741] (n=10)
- D.acquisition_mean: 0.7133 [0.5899, 0.8368] (n=10)
- D.acquired_frac: 0.9333 [0.8846, 0.982] (n=10)
- D.ratio_to_fresh_acquisition: 2.401 [1.449, 3.354] (n=7)
- D.late_ratio_to_fresh: 2.217 [1.591, 2.843] (n=10)
- D.curve_auc_mean: 0.5239 [0.3572, 0.6905] (n=10)
- G.forward_transfer_vs_fresh: 0.9838 [0.7868, 1.181] (n=10)
- B.final_drift_abs_max: 2.139 [1.726, 2.551] (n=10)
- H.per_query.rate: 0.7124 [0.6931, 0.7317] (n=10)
- M.max_state_bytes: 1.299e+05 [1.299e+05, 1.299e+05] (n=10)
- M.cpu_train_s: 2.112 [1.963, 2.261] (n=10)
- M.cpu_total_s: 15.25 [14.49, 16.01] (n=10)
- flags: {"128K-derpp__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "128K-derpp__sealed1": {"forgetting_above_L3": true}, "128K-derpp__sealed2": {"forgetting_above_L3": true}, "128K-derpp__sealed3": {"forgetting_above_L3": true}, "128K-derpp__sealed4": {"forgetting_above_L3": true}, "128K-derpp__sealed5": {"forgetting_above_L3": true}, "128K-derpp__sealed6": {"forgetting_above_L3": true}, "128K-derpp__sealed7": {"forgetting_above_L3": true}, "128K-derpp__sealed8": {"forgetting_above_L3": true}, "128K-derpp__sealed9": {"forgetting_above_L3": true}}

## 128K-ridge
cells: 128K-ridge__sealed0=done, 128K-ridge__sealed1=done, 128K-ridge__sealed2=done, 128K-ridge__sealed3=done, 128K-ridge__sealed4=done, 128K-ridge__sealed5=done, 128K-ridge__sealed6=done, 128K-ridge__sealed7=done, 128K-ridge__sealed8=done, 128K-ridge__sealed9=done
- C.forgetting_mean: 1.069 [0.9545, 1.183] (n=10)
- C.forgetting_worst: 1.973 [1.963, 1.983] (n=10)
- C.forgetting_worst_transient: 1.973 [1.963, 1.983] (n=10)
- C.bwt: -1.061 [-1.174, -0.9469] (n=10)
- C.final_mean: -0.05121 [-0.1805, 0.07804] (n=10)
- D.acquisition_mean: 0.9085 [0.8787, 0.9383] (n=10)
- D.acquired_frac: 1 [1, 1] (n=10)
- D.ratio_to_fresh_acquisition: 1.026 [1.006, 1.045] (n=10)
- D.late_ratio_to_fresh: 1.094 [1.016, 1.171] (n=10)
- D.curve_auc_mean: 0.8681 [0.8389, 0.8973] (n=10)
- G.forward_transfer_vs_fresh: 1.263 [1.207, 1.318] (n=10)
- B.final_drift_abs_max: 1.737 [1.307, 2.167] (n=10)
- H.per_query.rate: 0.6742 [0.6483, 0.7001] (n=10)
- M.max_state_bytes: 1.282e+05 [1.282e+05, 1.282e+05] (n=10)
- M.cpu_train_s: 0.04081 [0.039, 0.04263] (n=10)
- M.cpu_total_s: 7.965 [7.644, 8.286] (n=10)
- flags: {"128K-ridge__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "128K-ridge__sealed1": {"forgetting_above_L3": true}, "128K-ridge__sealed2": {"forgetting_above_L3": true}, "128K-ridge__sealed3": {"forgetting_above_L3": true}, "128K-ridge__sealed4": {"forgetting_above_L3": true}, "128K-ridge__sealed5": {"forgetting_above_L3": true}, "128K-ridge__sealed6": {"forgetting_above_L3": true}, "128K-ridge__sealed7": {"forgetting_above_L3": true}, "128K-ridge__sealed8": {"forgetting_above_L3": true}, "128K-ridge__sealed9": {"forgetting_above_L3": true}}

## 128K-ridge_disc
cells: 128K-ridge_disc__sealed0=done, 128K-ridge_disc__sealed1=done, 128K-ridge_disc__sealed2=done, 128K-ridge_disc__sealed3=done, 128K-ridge_disc__sealed4=done, 128K-ridge_disc__sealed5=done, 128K-ridge_disc__sealed6=done, 128K-ridge_disc__sealed7=done, 128K-ridge_disc__sealed8=done, 128K-ridge_disc__sealed9=done
- C.forgetting_mean: 1.2 [1.171, 1.229] (n=10)
- C.forgetting_worst: 1.973 [1.963, 1.984] (n=10)
- C.forgetting_worst_transient: 1.973 [1.963, 1.984] (n=10)
- C.bwt: -1.194 [-1.223, -1.165] (n=10)
- C.final_mean: -0.1688 [-0.2195, -0.1181] (n=10)
- D.acquisition_mean: 0.9119 [0.8821, 0.9417] (n=10)
- D.acquired_frac: 1 [1, 1] (n=10)
- D.ratio_to_fresh_acquisition: 1.03 [1.011, 1.05] (n=10)
- D.late_ratio_to_fresh: 1.102 [1.023, 1.181] (n=10)
- D.curve_auc_mean: 0.8734 [0.8439, 0.9028] (n=10)
- G.forward_transfer_vs_fresh: 1.266 [1.21, 1.323] (n=10)
- B.final_drift_abs_max: 1.694 [1.347, 2.04] (n=10)
- H.per_query.rate: 0.711 [0.6889, 0.7331] (n=10)
- M.max_state_bytes: 1.282e+05 [1.282e+05, 1.282e+05] (n=10)
- M.cpu_train_s: 0.04122 [0.03783, 0.0446] (n=10)
- M.cpu_total_s: 7.69 [7.196, 8.184] (n=10)
- flags: {"128K-ridge_disc__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "128K-ridge_disc__sealed1": {"forgetting_above_L3": true}, "128K-ridge_disc__sealed2": {"forgetting_above_L3": true}, "128K-ridge_disc__sealed3": {"forgetting_above_L3": true}, "128K-ridge_disc__sealed4": {"forgetting_above_L3": true}, "128K-ridge_disc__sealed5": {"forgetting_above_L3": true}, "128K-ridge_disc__sealed6": {"forgetting_above_L3": true}, "128K-ridge_disc__sealed7": {"forgetting_above_L3": true}, "128K-ridge_disc__sealed8": {"forgetting_above_L3": true}, "128K-ridge_disc__sealed9": {"forgetting_above_L3": true}}

## 128K-knn
cells: 128K-knn__sealed0=done, 128K-knn__sealed1=done, 128K-knn__sealed2=done, 128K-knn__sealed3=done, 128K-knn__sealed4=done, 128K-knn__sealed5=done, 128K-knn__sealed6=done, 128K-knn__sealed7=done, 128K-knn__sealed8=done, 128K-knn__sealed9=done
- C.forgetting_mean: 0.0005589 [0.0002608, 0.000857] (n=10)
- C.forgetting_worst: 0.004341 [0.002682, 0.006] (n=10)
- C.forgetting_worst_transient: 0.006941 [0.004242, 0.00964] (n=10)
- C.bwt: 0.0212 [0.01664, 0.02576] (n=10)
- C.final_mean: 0.9082 [0.8897, 0.9267] (n=10)
- D.acquisition_mean: 0.889 [0.8673, 0.9107] (n=10)
- D.acquired_frac: 1 [1, 1] (n=10)
- D.ratio_to_fresh_acquisition: 1.066 [1.045, 1.087] (n=10)
- D.late_ratio_to_fresh: 1.199 [1.11, 1.288] (n=10)
- D.curve_auc_mean: 0.7803 [0.7561, 0.8045] (n=10)
- G.forward_transfer_vs_fresh: 0.8882 [0.8288, 0.9476] (n=10)
- B.final_drift_abs_max: 2.745 [2.244, 3.245] (n=10)
- H.per_query.rate: 0.1262 [0.1174, 0.1351] (n=10)
- M.max_state_bytes: 1.295e+05 [1.295e+05, 1.295e+05] (n=10)
- M.cpu_train_s: 0.0295 [0.02669, 0.03231] (n=10)
- M.cpu_total_s: 9.759 [8.927, 10.59] (n=10)
- flags: {"128K-knn__sealed0": {"train_eval_overlap": true}}

## 512K-replay
cells: 512K-replay__sealed0=done, 512K-replay__sealed1=done, 512K-replay__sealed2=done, 512K-replay__sealed3=done, 512K-replay__sealed4=done, 512K-replay__sealed5=done, 512K-replay__sealed6=done, 512K-replay__sealed7=done, 512K-replay__sealed8=done, 512K-replay__sealed9=done
- C.forgetting_mean: 0.8933 [0.6721, 1.115] (n=10)
- C.forgetting_worst: 1.841 [1.584, 2.097] (n=10)
- C.forgetting_worst_transient: 1.962 [1.945, 1.978] (n=10)
- C.bwt: -0.8319 [-1.032, -0.6317] (n=10)
- C.final_mean: 0.09654 [-0.1318, 0.3249] (n=10)
- D.acquisition_mean: 0.8492 [0.7887, 0.9097] (n=10)
- D.acquired_frac: 0.9952 [0.9845, 1.006] (n=10)
- D.ratio_to_fresh_acquisition: 1.317 [1.112, 1.521] (n=10)
- D.late_ratio_to_fresh: 1.159 [1.051, 1.266] (n=10)
- D.curve_auc_mean: 0.737 [0.6516, 0.8225] (n=10)
- G.forward_transfer_vs_fresh: 1.267 [1.105, 1.429] (n=10)
- B.final_drift_abs_max: 2.881 [2.273, 3.49] (n=10)
- H.per_query.rate: 0.6651 [0.636, 0.6942] (n=10)
- M.max_state_bytes: 5.232e+05 [5.232e+05, 5.233e+05] (n=10)
- M.cpu_train_s: 1.4 [1.322, 1.478] (n=10)
- M.cpu_total_s: 14.12 [13.39, 14.86] (n=10)
- flags: {"512K-replay__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "512K-replay__sealed1": {"forgetting_above_L3": true}, "512K-replay__sealed2": {"forgetting_above_L3": true}, "512K-replay__sealed3": {"forgetting_above_L3": true}, "512K-replay__sealed4": {"forgetting_above_L3": true}, "512K-replay__sealed5": {"forgetting_above_L3": true}, "512K-replay__sealed6": {"forgetting_above_L3": true}, "512K-replay__sealed7": {"forgetting_above_L3": true}, "512K-replay__sealed8": {"forgetting_above_L3": true}, "512K-replay__sealed9": {"forgetting_above_L3": true}}

## 512K-derpp
cells: 512K-derpp__sealed0=done, 512K-derpp__sealed1=done, 512K-derpp__sealed2=done, 512K-derpp__sealed3=done, 512K-derpp__sealed4=done, 512K-derpp__sealed5=done, 512K-derpp__sealed6=done, 512K-derpp__sealed7=done, 512K-derpp__sealed8=done, 512K-derpp__sealed9=done
- C.forgetting_mean: 1.19 [1.157, 1.223] (n=10)
- C.forgetting_worst: 1.936 [1.904, 1.969] (n=10)
- C.forgetting_worst_transient: 1.936 [1.904, 1.969] (n=10)
- C.bwt: -1.111 [-1.183, -1.039] (n=10)
- C.final_mean: -0.2072 [-0.2437, -0.1707] (n=10)
- D.acquisition_mean: 0.7977 [0.7098, 0.8856] (n=10)
- D.acquired_frac: 0.981 [0.9571, 1.005] (n=10)
- D.ratio_to_fresh_acquisition: 1.53 [1.242, 1.818] (n=10)
- D.late_ratio_to_fresh: 1.265 [1.133, 1.397] (n=10)
- D.curve_auc_mean: 0.6392 [0.5193, 0.7591] (n=10)
- G.forward_transfer_vs_fresh: 1.138 [0.978, 1.299] (n=10)
- B.final_drift_abs_max: 1.997 [1.699, 2.295] (n=10)
- H.per_query.rate: 0.7245 [0.7089, 0.7402] (n=10)
- M.max_state_bytes: 5.226e+05 [5.226e+05, 5.226e+05] (n=10)
- M.cpu_train_s: 2.104 [1.922, 2.287] (n=10)
- M.cpu_total_s: 15.03 [14.42, 15.64] (n=10)
- flags: {"512K-derpp__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "512K-derpp__sealed1": {"forgetting_above_L3": true}, "512K-derpp__sealed2": {"forgetting_above_L3": true}, "512K-derpp__sealed3": {"forgetting_above_L3": true}, "512K-derpp__sealed4": {"forgetting_above_L3": true}, "512K-derpp__sealed5": {"forgetting_above_L3": true}, "512K-derpp__sealed6": {"forgetting_above_L3": true}, "512K-derpp__sealed7": {"forgetting_above_L3": true}, "512K-derpp__sealed8": {"forgetting_above_L3": true}, "512K-derpp__sealed9": {"forgetting_above_L3": true}}

## 512K-ridge
cells: 512K-ridge__sealed0=done, 512K-ridge__sealed1=done, 512K-ridge__sealed2=done, 512K-ridge__sealed3=done, 512K-ridge__sealed4=done, 512K-ridge__sealed5=done, 512K-ridge__sealed6=done, 512K-ridge__sealed7=done, 512K-ridge__sealed8=done, 512K-ridge__sealed9=done
- C.forgetting_mean: 0.8582 [0.6035, 1.113] (n=10)
- C.forgetting_worst: 1.781 [1.531, 2.031] (n=10)
- C.forgetting_worst_transient: 1.781 [1.531, 2.031] (n=10)
- C.bwt: -0.8527 [-1.106, -0.5991] (n=10)
- C.final_mean: 0.1457 [-0.1098, 0.4012] (n=10)
- D.acquisition_mean: 0.9172 [0.8885, 0.946] (n=10)
- D.acquired_frac: 1 [1, 1] (n=10)
- D.ratio_to_fresh_acquisition: 1.027 [1.006, 1.049] (n=10)
- D.late_ratio_to_fresh: 1.105 [1.007, 1.203] (n=10)
- D.curve_auc_mean: 0.8814 [0.8531, 0.9097] (n=10)
- G.forward_transfer_vs_fresh: 1.284 [1.232, 1.336] (n=10)
- B.final_drift_abs_max: 1.501 [0.969, 2.033] (n=10)
- H.per_query.rate: 0.6386 [0.5958, 0.6814] (n=10)
- M.max_state_bytes: 5.224e+05 [5.224e+05, 5.224e+05] (n=10)
- M.cpu_train_s: 0.09627 [0.08502, 0.1075] (n=10)
- M.cpu_total_s: 8.103 [7.58, 8.626] (n=10)
- flags: {"512K-ridge__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "512K-ridge__sealed1": {"forgetting_above_L3": true}, "512K-ridge__sealed2": {"forgetting_above_L3": true}, "512K-ridge__sealed3": {"forgetting_above_L3": true}, "512K-ridge__sealed4": {"forgetting_above_L3": true}, "512K-ridge__sealed5": {"forgetting_above_L3": true}, "512K-ridge__sealed6": {"forgetting_above_L3": true}, "512K-ridge__sealed7": {"forgetting_above_L3": true}, "512K-ridge__sealed8": {"forgetting_above_L3": true}, "512K-ridge__sealed9": {"forgetting_above_L3": true}}

## 512K-ridge_disc
cells: 512K-ridge_disc__sealed0=done, 512K-ridge_disc__sealed1=done, 512K-ridge_disc__sealed2=done, 512K-ridge_disc__sealed3=done, 512K-ridge_disc__sealed4=done, 512K-ridge_disc__sealed5=done, 512K-ridge_disc__sealed6=done, 512K-ridge_disc__sealed7=done, 512K-ridge_disc__sealed8=done, 512K-ridge_disc__sealed9=done
- C.forgetting_mean: 1.128 [1.031, 1.224] (n=10)
- C.forgetting_worst: 1.974 [1.963, 1.984] (n=10)
- C.forgetting_worst_transient: 1.974 [1.963, 1.984] (n=10)
- C.bwt: -1.124 [-1.219, -1.028] (n=10)
- C.final_mean: -0.09827 [-0.2094, 0.01285] (n=10)
- D.acquisition_mean: 0.9183 [0.8897, 0.947] (n=10)
- D.acquired_frac: 1 [1, 1] (n=10)
- D.ratio_to_fresh_acquisition: 1.029 [1.008, 1.051] (n=10)
- D.late_ratio_to_fresh: 1.109 [1.01, 1.207] (n=10)
- D.curve_auc_mean: 0.8834 [0.8554, 0.9114] (n=10)
- G.forward_transfer_vs_fresh: 1.284 [1.233, 1.335] (n=10)
- B.final_drift_abs_max: 1.51 [0.9441, 2.076] (n=10)
- H.per_query.rate: 0.6915 [0.6576, 0.7254] (n=10)
- M.max_state_bytes: 5.224e+05 [5.224e+05, 5.224e+05] (n=10)
- M.cpu_train_s: 0.094 [0.08171, 0.1063] (n=10)
- M.cpu_total_s: 8.26 [7.457, 9.063] (n=10)
- flags: {"512K-ridge_disc__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "512K-ridge_disc__sealed1": {"forgetting_above_L3": true}, "512K-ridge_disc__sealed2": {"forgetting_above_L3": true}, "512K-ridge_disc__sealed3": {"forgetting_above_L3": true}, "512K-ridge_disc__sealed4": {"forgetting_above_L3": true}, "512K-ridge_disc__sealed5": {"forgetting_above_L3": true}, "512K-ridge_disc__sealed6": {"forgetting_above_L3": true}, "512K-ridge_disc__sealed7": {"forgetting_above_L3": true}, "512K-ridge_disc__sealed8": {"forgetting_above_L3": true}, "512K-ridge_disc__sealed9": {"forgetting_above_L3": true}}

## 512K-knn
cells: 512K-knn__sealed0=done, 512K-knn__sealed1=done, 512K-knn__sealed2=done, 512K-knn__sealed3=done, 512K-knn__sealed4=done, 512K-knn__sealed5=done, 512K-knn__sealed6=done, 512K-knn__sealed7=done, 512K-knn__sealed8=done, 512K-knn__sealed9=done
- C.forgetting_mean: 0.0005589 [0.0002608, 0.000857] (n=10)
- C.forgetting_worst: 0.004341 [0.002682, 0.006] (n=10)
- C.forgetting_worst_transient: 0.006941 [0.004242, 0.00964] (n=10)
- C.bwt: 0.0212 [0.01664, 0.02576] (n=10)
- C.final_mean: 0.9082 [0.8897, 0.9267] (n=10)
- D.acquisition_mean: 0.889 [0.8673, 0.9107] (n=10)
- D.acquired_frac: 1 [1, 1] (n=10)
- D.ratio_to_fresh_acquisition: 1.066 [1.045, 1.087] (n=10)
- D.late_ratio_to_fresh: 1.199 [1.11, 1.288] (n=10)
- D.curve_auc_mean: 0.7803 [0.7561, 0.8045] (n=10)
- G.forward_transfer_vs_fresh: 0.8882 [0.8288, 0.9476] (n=10)
- B.final_drift_abs_max: 2.745 [2.244, 3.245] (n=10)
- H.per_query.rate: 0.1262 [0.1174, 0.1351] (n=10)
- M.max_state_bytes: 5.209e+05 [5.209e+05, 5.209e+05] (n=10)
- M.cpu_train_s: 0.03083 [0.0291, 0.03256] (n=10)
- M.cpu_total_s: 10.25 [9.858, 10.64] (n=10)
- flags: {"512K-knn__sealed0": {"train_eval_overlap": true}}

## 1M-replay
cells: 1M-replay__sealed0=done, 1M-replay__sealed1=done, 1M-replay__sealed2=done, 1M-replay__sealed3=done, 1M-replay__sealed4=done, 1M-replay__sealed5=done, 1M-replay__sealed6=done, 1M-replay__sealed7=done, 1M-replay__sealed8=done, 1M-replay__sealed9=done
- C.forgetting_mean: 0.8631 [0.6664, 1.06] (n=10)
- C.forgetting_worst: 1.912 [1.818, 2.006] (n=10)
- C.forgetting_worst_transient: 1.958 [1.939, 1.976] (n=10)
- C.bwt: -0.7908 [-0.9656, -0.6161] (n=10)
- C.final_mean: 0.1241 [-0.08432, 0.3326] (n=10)
- D.acquisition_mean: 0.8396 [0.7822, 0.8971] (n=10)
- D.acquired_frac: 1 [1, 1] (n=10)
- D.ratio_to_fresh_acquisition: 1.275 [1.069, 1.481] (n=10)
- D.late_ratio_to_fresh: 1.13 [1.022, 1.239] (n=10)
- D.curve_auc_mean: 0.701 [0.6142, 0.7878] (n=10)
- G.forward_transfer_vs_fresh: 1.223 [1.056, 1.39] (n=10)
- B.final_drift_abs_max: 3.04 [2.416, 3.664] (n=10)
- H.per_query.rate: 0.6296 [0.6018, 0.6574] (n=10)
- M.max_state_bytes: 1.042e+06 [1.042e+06, 1.042e+06] (n=10)
- M.cpu_train_s: 1.728 [1.598, 1.858] (n=10)
- M.cpu_total_s: 15.16 [14.24, 16.09] (n=10)
- flags: {"1M-replay__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "1M-replay__sealed1": {"forgetting_above_L3": true}, "1M-replay__sealed2": {"forgetting_above_L3": true}, "1M-replay__sealed3": {"forgetting_above_L3": true}, "1M-replay__sealed4": {"forgetting_above_L3": true}, "1M-replay__sealed5": {"forgetting_above_L3": true}, "1M-replay__sealed6": {"forgetting_above_L3": true}, "1M-replay__sealed7": {"forgetting_above_L3": true}, "1M-replay__sealed8": {"forgetting_above_L3": true}, "1M-replay__sealed9": {"forgetting_above_L3": true}}

## 1M-derpp
cells: 1M-derpp__sealed0=done, 1M-derpp__sealed1=done, 1M-derpp__sealed2=done, 1M-derpp__sealed3=done, 1M-derpp__sealed4=done, 1M-derpp__sealed5=done, 1M-derpp__sealed6=done, 1M-derpp__sealed7=done, 1M-derpp__sealed8=done, 1M-derpp__sealed9=done
- C.forgetting_mean: 1.194 [1.167, 1.221] (n=10)
- C.forgetting_worst: 1.939 [1.911, 1.967] (n=10)
- C.forgetting_worst_transient: 1.939 [1.911, 1.967] (n=10)
- C.bwt: -1.105 [-1.177, -1.034] (n=10)
- C.final_mean: -0.2082 [-0.2431, -0.1732] (n=10)
- D.acquisition_mean: 0.7918 [0.7014, 0.8822] (n=10)
- D.acquired_frac: 0.9905 [0.9761, 1.005] (n=10)
- D.ratio_to_fresh_acquisition: 1.237 [1.07, 1.403] (n=10)
- D.late_ratio_to_fresh: 1.152 [1.04, 1.264] (n=10)
- D.curve_auc_mean: 0.6367 [0.5254, 0.748] (n=10)
- G.forward_transfer_vs_fresh: 1.103 [0.8985, 1.308] (n=10)
- B.final_drift_abs_max: 2.418 [1.87, 2.966] (n=10)
- H.per_query.rate: 0.7238 [0.7063, 0.7413] (n=10)
- M.max_state_bytes: 1.045e+06 [1.045e+06, 1.045e+06] (n=10)
- M.cpu_train_s: 2.305 [2.124, 2.487] (n=10)
- M.cpu_total_s: 15.13 [14.22, 16.04] (n=10)
- flags: {"1M-derpp__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "1M-derpp__sealed1": {"forgetting_above_L3": true}, "1M-derpp__sealed2": {"forgetting_above_L3": true}, "1M-derpp__sealed3": {"forgetting_above_L3": true}, "1M-derpp__sealed4": {"forgetting_above_L3": true}, "1M-derpp__sealed5": {"forgetting_above_L3": true}, "1M-derpp__sealed6": {"forgetting_above_L3": true}, "1M-derpp__sealed7": {"forgetting_above_L3": true}, "1M-derpp__sealed8": {"forgetting_above_L3": true}, "1M-derpp__sealed9": {"forgetting_above_L3": true}}

## 1M-ridge
cells: 1M-ridge__sealed0=done, 1M-ridge__sealed1=done, 1M-ridge__sealed2=done, 1M-ridge__sealed3=done, 1M-ridge__sealed4=done, 1M-ridge__sealed5=done, 1M-ridge__sealed6=done, 1M-ridge__sealed7=done, 1M-ridge__sealed8=done, 1M-ridge__sealed9=done
- C.forgetting_mean: 0.7301 [0.4693, 0.9909] (n=10)
- C.forgetting_worst: 1.646 [1.313, 1.979] (n=10)
- C.forgetting_worst_transient: 1.656 [1.328, 1.984] (n=10)
- C.bwt: -0.725 [-0.9845, -0.4655] (n=10)
- C.final_mean: 0.265 [0.003642, 0.5263] (n=10)
- D.acquisition_mean: 0.9209 [0.892, 0.9499] (n=10)
- D.acquired_frac: 1 [1, 1] (n=10)
- D.ratio_to_fresh_acquisition: 1.026 [1.007, 1.046] (n=10)
- D.late_ratio_to_fresh: 1.097 [1.015, 1.179] (n=10)
- D.curve_auc_mean: 0.8869 [0.8577, 0.9162] (n=10)
- G.forward_transfer_vs_fresh: 1.297 [1.248, 1.346] (n=10)
- B.final_drift_abs_max: 1.459 [1.062, 1.855] (n=10)
- H.per_query.rate: 0.6267 [0.5833, 0.6701] (n=10)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=10)
- M.cpu_train_s: 0.2211 [0.2021, 0.2401] (n=10)
- M.cpu_total_s: 8.229 [7.627, 8.831] (n=10)
- flags: {"1M-ridge__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "1M-ridge__sealed1": {"forgetting_above_L3": true}, "1M-ridge__sealed2": {"forgetting_above_L3": true}, "1M-ridge__sealed3": {"forgetting_above_L3": true}, "1M-ridge__sealed4": {"forgetting_above_L3": true}, "1M-ridge__sealed5": {"forgetting_above_L3": true}, "1M-ridge__sealed6": {"forgetting_above_L3": true}, "1M-ridge__sealed7": {"forgetting_above_L3": true}, "1M-ridge__sealed8": {"forgetting_above_L3": true}, "1M-ridge__sealed9": {"forgetting_above_L3": true}}

## 1M-ridge_disc
cells: 1M-ridge_disc__sealed0=done, 1M-ridge_disc__sealed1=done, 1M-ridge_disc__sealed2=done, 1M-ridge_disc__sealed3=done, 1M-ridge_disc__sealed4=done, 1M-ridge_disc__sealed5=done, 1M-ridge_disc__sealed6=done, 1M-ridge_disc__sealed7=done, 1M-ridge_disc__sealed8=done, 1M-ridge_disc__sealed9=done
- C.forgetting_mean: 1.069 [0.953, 1.186] (n=10)
- C.forgetting_worst: 1.974 [1.964, 1.985] (n=10)
- C.forgetting_worst_transient: 1.974 [1.964, 1.985] (n=10)
- C.bwt: -1.065 [-1.181, -0.9502] (n=10)
- C.final_mean: -0.04275 [-0.1746, 0.08914] (n=10)
- D.acquisition_mean: 0.9213 [0.8926, 0.95] (n=10)
- D.acquired_frac: 1 [1, 1] (n=10)
- D.ratio_to_fresh_acquisition: 1.027 [1.008, 1.046] (n=10)
- D.late_ratio_to_fresh: 1.098 [1.015, 1.18] (n=10)
- D.curve_auc_mean: 0.8879 [0.8588, 0.9169] (n=10)
- G.forward_transfer_vs_fresh: 1.297 [1.249, 1.345] (n=10)
- B.final_drift_abs_max: 1.428 [1.029, 1.827] (n=10)
- H.per_query.rate: 0.6894 [0.6574, 0.7213] (n=10)
- M.max_state_bytes: 1.046e+06 [1.046e+06, 1.046e+06] (n=10)
- M.cpu_train_s: 0.2198 [0.204, 0.2356] (n=10)
- M.cpu_total_s: 8.744 [8.344, 9.144] (n=10)
- flags: {"1M-ridge_disc__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "1M-ridge_disc__sealed1": {"forgetting_above_L3": true}, "1M-ridge_disc__sealed2": {"forgetting_above_L3": true}, "1M-ridge_disc__sealed3": {"forgetting_above_L3": true}, "1M-ridge_disc__sealed4": {"forgetting_above_L3": true}, "1M-ridge_disc__sealed5": {"forgetting_above_L3": true}, "1M-ridge_disc__sealed6": {"forgetting_above_L3": true}, "1M-ridge_disc__sealed7": {"forgetting_above_L3": true}, "1M-ridge_disc__sealed8": {"forgetting_above_L3": true}, "1M-ridge_disc__sealed9": {"forgetting_above_L3": true}}

## 1M-knn
cells: 1M-knn__sealed0=done, 1M-knn__sealed1=done, 1M-knn__sealed2=done, 1M-knn__sealed3=done, 1M-knn__sealed4=done, 1M-knn__sealed5=done, 1M-knn__sealed6=done, 1M-knn__sealed7=done, 1M-knn__sealed8=done, 1M-knn__sealed9=done
- C.forgetting_mean: 0.0005589 [0.0002608, 0.000857] (n=10)
- C.forgetting_worst: 0.004341 [0.002682, 0.006] (n=10)
- C.forgetting_worst_transient: 0.006941 [0.004242, 0.00964] (n=10)
- C.bwt: 0.0212 [0.01664, 0.02576] (n=10)
- C.final_mean: 0.9082 [0.8897, 0.9267] (n=10)
- D.acquisition_mean: 0.889 [0.8673, 0.9107] (n=10)
- D.acquired_frac: 1 [1, 1] (n=10)
- D.ratio_to_fresh_acquisition: 1.066 [1.045, 1.087] (n=10)
- D.late_ratio_to_fresh: 1.199 [1.11, 1.288] (n=10)
- D.curve_auc_mean: 0.7803 [0.7561, 0.8045] (n=10)
- G.forward_transfer_vs_fresh: 0.8882 [0.8288, 0.9476] (n=10)
- B.final_drift_abs_max: 2.745 [2.244, 3.245] (n=10)
- H.per_query.rate: 0.1262 [0.1174, 0.1351] (n=10)
- M.max_state_bytes: 1.042e+06 [1.042e+06, 1.042e+06] (n=10)
- M.cpu_train_s: 0.02928 [0.0269, 0.03166] (n=10)
- M.cpu_total_s: 9.76 [9.13, 10.39] (n=10)
- flags: {"1M-knn__sealed0": {"train_eval_overlap": true}}

## 2M-replay
cells: 2M-replay__sealed0=done, 2M-replay__sealed1=done, 2M-replay__sealed2=done, 2M-replay__sealed3=done, 2M-replay__sealed4=done, 2M-replay__sealed5=done, 2M-replay__sealed6=done, 2M-replay__sealed7=done, 2M-replay__sealed8=done, 2M-replay__sealed9=done
- C.forgetting_mean: 0.8631 [0.6664, 1.06] (n=10)
- C.forgetting_worst: 1.912 [1.818, 2.006] (n=10)
- C.forgetting_worst_transient: 1.958 [1.939, 1.976] (n=10)
- C.bwt: -0.7908 [-0.9656, -0.6161] (n=10)
- C.final_mean: 0.1241 [-0.08432, 0.3326] (n=10)
- D.acquisition_mean: 0.8396 [0.7822, 0.8971] (n=10)
- D.acquired_frac: 1 [1, 1] (n=10)
- D.ratio_to_fresh_acquisition: 1.275 [1.069, 1.481] (n=10)
- D.late_ratio_to_fresh: 1.13 [1.022, 1.239] (n=10)
- D.curve_auc_mean: 0.701 [0.6142, 0.7878] (n=10)
- G.forward_transfer_vs_fresh: 1.223 [1.056, 1.39] (n=10)
- B.final_drift_abs_max: 3.04 [2.416, 3.664] (n=10)
- H.per_query.rate: 0.6296 [0.6018, 0.6574] (n=10)
- M.max_state_bytes: 2.093e+06 [2.093e+06, 2.093e+06] (n=10)
- M.cpu_train_s: 1.747 [1.66, 1.835] (n=10)
- M.cpu_total_s: 15.28 [14.36, 16.19] (n=10)
- flags: {"2M-replay__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "2M-replay__sealed1": {"forgetting_above_L3": true}, "2M-replay__sealed2": {"forgetting_above_L3": true}, "2M-replay__sealed3": {"forgetting_above_L3": true}, "2M-replay__sealed4": {"forgetting_above_L3": true}, "2M-replay__sealed5": {"forgetting_above_L3": true}, "2M-replay__sealed6": {"forgetting_above_L3": true}, "2M-replay__sealed7": {"forgetting_above_L3": true}, "2M-replay__sealed8": {"forgetting_above_L3": true}, "2M-replay__sealed9": {"forgetting_above_L3": true}}

## 2M-derpp
cells: 2M-derpp__sealed0=done, 2M-derpp__sealed1=done, 2M-derpp__sealed2=done, 2M-derpp__sealed3=done, 2M-derpp__sealed4=done, 2M-derpp__sealed5=done, 2M-derpp__sealed6=done, 2M-derpp__sealed7=done, 2M-derpp__sealed8=done, 2M-derpp__sealed9=done
- C.forgetting_mean: 1.194 [1.167, 1.221] (n=10)
- C.forgetting_worst: 1.939 [1.911, 1.967] (n=10)
- C.forgetting_worst_transient: 1.939 [1.911, 1.967] (n=10)
- C.bwt: -1.105 [-1.177, -1.034] (n=10)
- C.final_mean: -0.2082 [-0.2431, -0.1732] (n=10)
- D.acquisition_mean: 0.7918 [0.7014, 0.8822] (n=10)
- D.acquired_frac: 0.9905 [0.9761, 1.005] (n=10)
- D.ratio_to_fresh_acquisition: 1.237 [1.07, 1.403] (n=10)
- D.late_ratio_to_fresh: 1.152 [1.04, 1.264] (n=10)
- D.curve_auc_mean: 0.6367 [0.5254, 0.748] (n=10)
- G.forward_transfer_vs_fresh: 1.103 [0.8985, 1.308] (n=10)
- B.final_drift_abs_max: 2.418 [1.87, 2.966] (n=10)
- H.per_query.rate: 0.7238 [0.7063, 0.7413] (n=10)
- M.max_state_bytes: 2.091e+06 [2.091e+06, 2.091e+06] (n=10)
- M.cpu_train_s: 2.324 [2.183, 2.466] (n=10)
- M.cpu_total_s: 15.46 [14.49, 16.44] (n=10)
- flags: {"2M-derpp__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "2M-derpp__sealed1": {"forgetting_above_L3": true}, "2M-derpp__sealed2": {"forgetting_above_L3": true}, "2M-derpp__sealed3": {"forgetting_above_L3": true}, "2M-derpp__sealed4": {"forgetting_above_L3": true}, "2M-derpp__sealed5": {"forgetting_above_L3": true}, "2M-derpp__sealed6": {"forgetting_above_L3": true}, "2M-derpp__sealed7": {"forgetting_above_L3": true}, "2M-derpp__sealed8": {"forgetting_above_L3": true}, "2M-derpp__sealed9": {"forgetting_above_L3": true}}

## 2M-ridge
cells: 2M-ridge__sealed0=done, 2M-ridge__sealed1=done, 2M-ridge__sealed2=done, 2M-ridge__sealed3=done, 2M-ridge__sealed4=done, 2M-ridge__sealed5=done, 2M-ridge__sealed6=done, 2M-ridge__sealed7=done, 2M-ridge__sealed8=done, 2M-ridge__sealed9=done
- C.forgetting_mean: 0.7113 [0.4316, 0.991] (n=10)
- C.forgetting_worst: 1.592 [1.21, 1.974] (n=10)
- C.forgetting_worst_transient: 1.603 [1.233, 1.974] (n=10)
- C.bwt: -0.7053 [-0.9832, -0.4273] (n=10)
- C.final_mean: 0.2862 [0.01145, 0.5609] (n=10)
- D.acquisition_mean: 0.9243 [0.8965, 0.952] (n=10)
- D.acquired_frac: 1 [1, 1] (n=10)
- D.ratio_to_fresh_acquisition: 1.028 [1.008, 1.048] (n=10)
- D.late_ratio_to_fresh: 1.103 [1.017, 1.19] (n=10)
- D.curve_auc_mean: 0.8906 [0.8622, 0.9189] (n=10)
- G.forward_transfer_vs_fresh: 1.303 [1.253, 1.354] (n=10)
- B.final_drift_abs_max: 1.534 [1.051, 2.016] (n=10)
- H.per_query.rate: 0.6246 [0.5879, 0.6613] (n=10)
- M.max_state_bytes: 2.085e+06 [2.085e+06, 2.085e+06] (n=10)
- M.cpu_train_s: 0.5012 [0.468, 0.5345] (n=10)
- M.cpu_total_s: 9.822 [9.167, 10.48] (n=10)
- flags: {"2M-ridge__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "2M-ridge__sealed1": {"forgetting_above_L3": true}, "2M-ridge__sealed2": {"forgetting_above_L3": true}, "2M-ridge__sealed3": {"forgetting_above_L3": true}, "2M-ridge__sealed4": {"forgetting_above_L3": true}, "2M-ridge__sealed5": {"forgetting_above_L3": true}, "2M-ridge__sealed6": {"forgetting_above_L3": true}, "2M-ridge__sealed7": {"forgetting_above_L3": true}, "2M-ridge__sealed8": {"forgetting_above_L3": true}, "2M-ridge__sealed9": {"forgetting_above_L3": true}}

## 2M-ridge_disc
cells: 2M-ridge_disc__sealed0=done, 2M-ridge_disc__sealed1=done, 2M-ridge_disc__sealed2=done, 2M-ridge_disc__sealed3=done, 2M-ridge_disc__sealed4=done, 2M-ridge_disc__sealed5=done, 2M-ridge_disc__sealed6=done, 2M-ridge_disc__sealed7=done, 2M-ridge_disc__sealed8=done, 2M-ridge_disc__sealed9=done
- C.forgetting_mean: 0.9917 [0.8252, 1.158] (n=10)
- C.forgetting_worst: 1.973 [1.963, 1.984] (n=10)
- C.forgetting_worst_transient: 1.973 [1.963, 1.984] (n=10)
- C.bwt: -0.9874 [-1.153, -0.822] (n=10)
- C.final_mean: 0.03111 [-0.1419, 0.2041] (n=10)
- D.acquisition_mean: 0.9244 [0.8967, 0.9522] (n=10)
- D.acquired_frac: 1 [1, 1] (n=10)
- D.ratio_to_fresh_acquisition: 1.028 [1.009, 1.048] (n=10)
- D.late_ratio_to_fresh: 1.104 [1.017, 1.19] (n=10)
- D.curve_auc_mean: 0.8913 [0.863, 0.9197] (n=10)
- G.forward_transfer_vs_fresh: 1.304 [1.254, 1.354] (n=10)
- B.final_drift_abs_max: 1.547 [1.07, 2.025] (n=10)
- H.per_query.rate: 0.6808 [0.6515, 0.7101] (n=10)
- M.max_state_bytes: 2.085e+06 [2.085e+06, 2.085e+06] (n=10)
- M.cpu_train_s: 0.3812 [0.3533, 0.4092] (n=10)
- M.cpu_total_s: 9.928 [9.164, 10.69] (n=10)
- flags: {"2M-ridge_disc__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "2M-ridge_disc__sealed1": {"forgetting_above_L3": true}, "2M-ridge_disc__sealed2": {"forgetting_above_L3": true}, "2M-ridge_disc__sealed3": {"forgetting_above_L3": true}, "2M-ridge_disc__sealed4": {"forgetting_above_L3": true}, "2M-ridge_disc__sealed5": {"forgetting_above_L3": true}, "2M-ridge_disc__sealed6": {"forgetting_above_L3": true}, "2M-ridge_disc__sealed7": {"forgetting_above_L3": true}, "2M-ridge_disc__sealed8": {"forgetting_above_L3": true}, "2M-ridge_disc__sealed9": {"forgetting_above_L3": true}}

## 2M-knn
cells: 2M-knn__sealed0=done, 2M-knn__sealed1=done, 2M-knn__sealed2=done, 2M-knn__sealed3=done, 2M-knn__sealed4=done, 2M-knn__sealed5=done, 2M-knn__sealed6=done, 2M-knn__sealed7=done, 2M-knn__sealed8=done, 2M-knn__sealed9=done
- C.forgetting_mean: 0.0005589 [0.0002608, 0.000857] (n=10)
- C.forgetting_worst: 0.004341 [0.002682, 0.006] (n=10)
- C.forgetting_worst_transient: 0.006941 [0.004242, 0.00964] (n=10)
- C.bwt: 0.0212 [0.01664, 0.02576] (n=10)
- C.final_mean: 0.9082 [0.8897, 0.9267] (n=10)
- D.acquisition_mean: 0.889 [0.8673, 0.9107] (n=10)
- D.acquired_frac: 1 [1, 1] (n=10)
- D.ratio_to_fresh_acquisition: 1.066 [1.045, 1.087] (n=10)
- D.late_ratio_to_fresh: 1.199 [1.11, 1.288] (n=10)
- D.curve_auc_mean: 0.7803 [0.7561, 0.8045] (n=10)
- G.forward_transfer_vs_fresh: 0.8882 [0.8288, 0.9476] (n=10)
- B.final_drift_abs_max: 2.745 [2.244, 3.245] (n=10)
- H.per_query.rate: 0.1262 [0.1174, 0.1351] (n=10)
- M.max_state_bytes: 2.083e+06 [2.083e+06, 2.083e+06] (n=10)
- M.cpu_train_s: 0.03158 [0.02961, 0.03355] (n=10)
- M.cpu_total_s: 10.34 [9.754, 10.93] (n=10)
- flags: {"2M-knn__sealed0": {"train_eval_overlap": true}}

## cand-certgate
cells: cand-certgate__sealed0=done, cand-certgate__sealed1=done, cand-certgate__sealed2=done, cand-certgate__sealed3=done, cand-certgate__sealed4=done, cand-certgate__sealed5=done, cand-certgate__sealed6=done, cand-certgate__sealed7=done, cand-certgate__sealed8=done, cand-certgate__sealed9=done
- C.forgetting_mean: 0.01195 [0.001178, 0.02272] (n=10)
- C.forgetting_worst: 0.05536 [0.0105, 0.1002] (n=10)
- C.forgetting_worst_transient: 0.06263 [0.01946, 0.1058] (n=10)
- C.bwt: -0.004074 [-0.01627, 0.008121] (n=10)
- C.final_mean: 0.9071 [0.8765, 0.9378] (n=10)
- D.acquisition_mean: 0.9108 [0.8789, 0.9427] (n=10)
- D.acquired_frac: 1 [1, 1] (n=10)
- D.ratio_to_fresh_acquisition: 1.268 [1.241, 1.294] (n=10)
- D.late_ratio_to_fresh: 2.256 [1.982, 2.531] (n=10)
- D.curve_auc_mean: 0.8428 [0.8083, 0.8773] (n=10)
- G.forward_transfer_vs_fresh: 1.22 [1.156, 1.284] (n=10)
- B.final_drift_abs_max: 2.485 [1.76, 3.209] (n=10)
- H.per_query.rate: 0.3368 [0.2568, 0.4167] (n=10)
- M.max_state_bytes: 8.645e+04 [8.644e+04, 8.646e+04] (n=10)
- M.cpu_train_s: 0.5656 [0.518, 0.6133] (n=10)
- M.cpu_total_s: 6.682 [6.278, 7.086] (n=10)
- flags: {"cand-certgate__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "cand-certgate__sealed2": {"forgetting_above_L3": true}, "cand-certgate__sealed4": {"forgetting_above_L3": true}, "cand-certgate__sealed5": {"forgetting_above_L3": true}, "cand-certgate__sealed6": {"forgetting_above_L3": true}, "cand-certgate__sealed7": {"forgetting_above_L3": true}, "cand-certgate__sealed8": {"forgetting_above_L3": true}}

## cand-crisp-posthoc100
cells: cand-crisp-posthoc100__sealed0=done, cand-crisp-posthoc100__sealed1=done, cand-crisp-posthoc100__sealed2=done, cand-crisp-posthoc100__sealed3=done, cand-crisp-posthoc100__sealed4=done, cand-crisp-posthoc100__sealed5=done, cand-crisp-posthoc100__sealed6=done, cand-crisp-posthoc100__sealed7=done, cand-crisp-posthoc100__sealed8=done, cand-crisp-posthoc100__sealed9=done
- C.forgetting_mean: 0.0007539 [0.0001704, 0.001337] (n=10)
- C.forgetting_worst: 0.006879 [0.001295, 0.01246] (n=10)
- C.forgetting_worst_transient: 0.01848 [0.00464, 0.03232] (n=10)
- C.bwt: 0.03054 [0.009337, 0.05173] (n=10)
- C.final_mean: 0.7709 [0.7194, 0.8225] (n=10)
- D.acquisition_mean: 0.7433 [0.6857, 0.801] (n=10)
- D.acquired_frac: 0.9524 [0.907, 0.9978] (n=10)
- D.ratio_to_fresh_acquisition: 1.018 [0.9503, 1.086] (n=10)
- D.late_ratio_to_fresh: 1.143 [0.8447, 1.441] (n=10)
- D.curve_auc_mean: 0.7225 [0.6702, 0.7747] (n=10)
- G.forward_transfer_vs_fresh: 1.174 [1.132, 1.216] (n=10)
- B.final_drift_abs_max: 4.876 [1.879, 7.873] (n=10)
- H.per_query.rate: 0.06542 [0.04476, 0.08608] (n=10)
- M.max_state_bytes: 5.459e+05 [3.108e+05, 7.81e+05] (n=10)
- M.cpu_train_s: 6.191 [3.541, 8.84] (n=10)
- M.cpu_total_s: 10.42 [7.571, 13.27] (n=10)
- flags: {"cand-crisp-posthoc100__sealed0": {"over_budget": true, "train_eval_overlap": true}, "cand-crisp-posthoc100__sealed1": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "cand-crisp-posthoc100__sealed2": {"plasticity_below_fresh": true}, "cand-crisp-posthoc100__sealed7": {"plasticity_below_fresh": true}}
