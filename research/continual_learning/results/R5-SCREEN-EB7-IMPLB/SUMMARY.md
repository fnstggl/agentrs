# R5-SCREEN-EB7-IMPLB summary (generated from metrics.json files by clr.evalx.runner summarize)

Mean [95% t-interval] over completed seeds; per-seed values in SUMMARY.json. Cells without DONE.json are not included and are listed as missing/failed.

## zero-certgate
cells: zero-certgate__sealed0=done, zero-certgate__sealed1=done, zero-certgate__sealed2=done, zero-certgate__sealed3=done, zero-certgate__sealed4=done
- C.forgetting_mean: 0.01689 [-0.001987, 0.03578] (n=5)
- C.forgetting_worst: 0.1167 [-0.007322, 0.2406] (n=5)
- C.forgetting_worst_transient: 0.1541 [-0.05272, 0.3609] (n=5)
- C.bwt: -0.01182 [-0.03266, 0.009025] (n=5)
- C.final_mean: 0.8932 [0.8262, 0.9602] (n=5)
- D.acquisition_mean: 0.9039 [0.8381, 0.9696] (n=5)
- D.acquired_frac: 1 [1, 1] (n=5)
- D.ratio_to_fresh_acquisition: 1.32 [1.265, 1.376] (n=5)
- D.late_ratio_to_fresh: 3.058 [2.622, 3.494] (n=5)
- D.curve_auc_mean: 0.8371 [0.7699, 0.9042] (n=5)
- G.forward_transfer_vs_fresh: 1.208 [1.103, 1.313] (n=5)
- B.final_drift_abs_max: 2.982 [1.297, 4.668] (n=5)
- H.per_query.rate: 0.3399 [0.1938, 0.486] (n=5)
- M.max_state_bytes: 8.645e+04 [8.643e+04, 8.647e+04] (n=5)
- M.cpu_train_s: 0.4531 [0.336, 0.5702] (n=5)
- M.cpu_total_s: 5.772 [4.028, 7.516] (n=5)
- flags: {"zero-certgate__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "zero-certgate__sealed1": {"forgetting_above_L3": true}, "zero-certgate__sealed2": {"forgetting_above_L3": true, "train_eval_overlap": true}, "zero-certgate__sealed3": {"forgetting_above_L3": true}}

## zero-crisp-design
cells: zero-crisp-design__sealed0=done, zero-crisp-design__sealed1=done, zero-crisp-design__sealed2=done, zero-crisp-design__sealed3=done, zero-crisp-design__sealed4=done
- C.forgetting_mean: 0.0004692 [0.000203, 0.0007354] (n=5)
- C.forgetting_worst: 0.004729 [-0.0005566, 0.01001] (n=5)
- C.forgetting_worst_transient: 0.05467 [-0.02018, 0.1295] (n=5)
- C.bwt: 0.01881 [-0.002608, 0.04022] (n=5)
- C.final_mean: 0.7941 [0.7096, 0.8786] (n=5)
- D.acquisition_mean: 0.7771 [0.6932, 0.861] (n=5)
- D.acquired_frac: 0.9905 [0.964, 1.017] (n=5)
- D.ratio_to_fresh_acquisition: 0.8963 [0.8489, 0.9436] (n=5)
- D.late_ratio_to_fresh: 0.7541 [0.5486, 0.9596] (n=5)
- D.curve_auc_mean: 0.743 [0.6579, 0.828] (n=5)
- G.forward_transfer_vs_fresh: 1.121 [1.002, 1.241] (n=5)
- B.final_drift_abs_max: 4.475 [0.5241, 8.425] (n=5)
- H.per_query.rate: 0.1047 [0.06954, 0.1398] (n=5)
- M.max_state_bytes: 1.742e+07 [1.053e+07, 2.43e+07] (n=5)
- M.cpu_train_s: 82.71 [40.19, 125.2] (n=5)
- M.cpu_total_s: 93.48 [48.39, 138.6] (n=5)
- flags: {"zero-crisp-design__sealed0": {"over_budget": true, "plasticity_below_fresh": true, "train_eval_overlap": true}, "zero-crisp-design__sealed1": {"over_budget": true, "plasticity_below_fresh": true}, "zero-crisp-design__sealed2": {"over_budget": true, "plasticity_below_fresh": true, "train_eval_overlap": true}, "zero-crisp-design__sealed3": {"over_budget": true, "plasticity_below_fresh": true}, "zero-crisp-design__sealed4": {"over_budget": true}}

## zero-crisp-posthoc100
cells: zero-crisp-posthoc100__sealed0=done, zero-crisp-posthoc100__sealed1=done, zero-crisp-posthoc100__sealed2=done, zero-crisp-posthoc100__sealed3=done, zero-crisp-posthoc100__sealed4=done
- C.forgetting_mean: 0.003264 [-0.003763, 0.01029] (n=5)
- C.forgetting_worst: 0.02616 [-0.02729, 0.07961] (n=5)
- C.forgetting_worst_transient: 0.03999 [-0.01121, 0.09118] (n=5)
- C.bwt: 0.01791 [-0.01971, 0.05552] (n=5)
- C.final_mean: 0.7293 [0.6169, 0.8418] (n=5)
- D.acquisition_mean: 0.7131 [0.6145, 0.8117] (n=5)
- D.acquired_frac: 0.9619 [0.9124, 1.011] (n=5)
- D.ratio_to_fresh_acquisition: 1.03 [0.9402, 1.121] (n=5)
- D.late_ratio_to_fresh: 1.314 [0.7524, 1.875] (n=5)
- D.curve_auc_mean: 0.6916 [0.5911, 0.7922] (n=5)
- G.forward_transfer_vs_fresh: 1.144 [1.059, 1.23] (n=5)
- B.final_drift_abs_max: 3.866 [0.2203, 7.511] (n=5)
- H.per_query.rate: 0.05773 [0.02514, 0.09032] (n=5)
- M.max_state_bytes: 3.224e+05 [2.021e+05, 4.427e+05] (n=5)
- M.cpu_train_s: 3.821 [0.4846, 7.157] (n=5)
- M.cpu_total_s: 7.672 [4.523, 10.82] (n=5)
- flags: {"zero-crisp-posthoc100__sealed0": {"train_eval_overlap": true}, "zero-crisp-posthoc100__sealed2": {"train_eval_overlap": true}, "zero-crisp-posthoc100__sealed3": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "zero-crisp-posthoc100__sealed4": {"forgetting_above_L3": true}}

## overlap-certgate
cells: overlap-certgate__sealed0=done, overlap-certgate__sealed1=done, overlap-certgate__sealed2=done, overlap-certgate__sealed3=done, overlap-certgate__sealed4=done
- C.forgetting_mean: 0.6204 [0.2295, 1.011] (n=5)
- C.forgetting_worst: 1.793 [1.417, 2.169] (n=5)
- C.forgetting_worst_transient: 1.896 [1.793, 1.998] (n=5)
- C.bwt: -0.5856 [-0.9615, -0.2098] (n=5)
- C.final_mean: 0.2653 [-0.2068, 0.7374] (n=5)
- D.acquisition_mean: 0.7952 [0.5809, 1.009] (n=5)
- D.acquired_frac: 0.9619 [0.8561, 1.068] (n=5)
- D.ratio_to_fresh_acquisition: 1.256 [0.9816, 1.53] (n=5)
- D.late_ratio_to_fresh: 2.948 [2.27, 3.627] (n=5)
- D.curve_auc_mean: 0.6477 [0.3945, 0.901] (n=5)
- G.forward_transfer_vs_fresh: 0.6518 [0.2782, 1.025] (n=5)
- B.final_drift_abs_max: 2.809 [2.039, 3.58] (n=5)
- H.per_query.rate: 0.6354 [0.5417, 0.7291] (n=5)
- M.max_state_bytes: 1.728e+05 [1.128e+05, 2.328e+05] (n=5)
- M.cpu_train_s: 0.663 [0.5447, 0.7814] (n=5)
- M.cpu_total_s: 6.91 [5.348, 8.472] (n=5)
- flags: {"overlap-certgate__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "overlap-certgate__sealed1": {"forgetting_above_L3": true}, "overlap-certgate__sealed2": {"forgetting_above_L3": true, "train_eval_overlap": true}, "overlap-certgate__sealed3": {"forgetting_above_L3": true}, "overlap-certgate__sealed4": {"forgetting_above_L3": true}}

## overlap-crisp-design
cells: overlap-crisp-design__sealed0=done, overlap-crisp-design__sealed1=done, overlap-crisp-design__sealed2=done, overlap-crisp-design__sealed3=done, overlap-crisp-design__sealed4=done
- C.forgetting_mean: 0.001364 [0.0005716, 0.002157] (n=5)
- C.forgetting_worst: 0.009617 [0.0001544, 0.01908] (n=5)
- C.forgetting_worst_transient: 0.04046 [0.004787, 0.07613] (n=5)
- C.bwt: 0.018 [0.0006916, 0.03531] (n=5)
- C.final_mean: 0.8186 [0.7638, 0.8735] (n=5)
- D.acquisition_mean: 0.8023 [0.7496, 0.8551] (n=5)
- D.acquired_frac: 0.9905 [0.964, 1.017] (n=5)
- D.ratio_to_fresh_acquisition: 0.9223 [0.8816, 0.9629] (n=5)
- D.late_ratio_to_fresh: 0.8264 [0.6312, 1.022] (n=5)
- D.curve_auc_mean: 0.7375 [0.6678, 0.8072] (n=5)
- G.forward_transfer_vs_fresh: 0.8896 [0.6959, 1.083] (n=5)
- B.final_drift_abs_max: 4.192 [0.6048, 7.78] (n=5)
- H.per_query.rate: 0.1768 [0.1485, 0.2051] (n=5)
- M.max_state_bytes: 1.672e+07 [8.82e+06, 2.463e+07] (n=5)
- M.cpu_train_s: 77.77 [37.19, 118.4] (n=5)
- M.cpu_total_s: 88.17 [45.33, 131] (n=5)
- flags: {"overlap-crisp-design__sealed0": {"over_budget": true, "plasticity_below_fresh": true, "train_eval_overlap": true}, "overlap-crisp-design__sealed1": {"over_budget": true, "plasticity_below_fresh": true}, "overlap-crisp-design__sealed2": {"over_budget": true, "plasticity_below_fresh": true, "train_eval_overlap": true}, "overlap-crisp-design__sealed3": {"over_budget": true, "plasticity_below_fresh": true}, "overlap-crisp-design__sealed4": {"forgetting_above_L3": true, "over_budget": true}}

## overlap-crisp-posthoc100
cells: overlap-crisp-posthoc100__sealed0=done, overlap-crisp-posthoc100__sealed1=done, overlap-crisp-posthoc100__sealed2=done, overlap-crisp-posthoc100__sealed3=done, overlap-crisp-posthoc100__sealed4=done
- C.forgetting_mean: 0.08954 [0.006133, 0.1729] (n=5)
- C.forgetting_worst: 0.7335 [-0.1475, 1.615] (n=5)
- C.forgetting_worst_transient: 0.7758 [-0.09107, 1.643] (n=5)
- C.bwt: -0.06803 [-0.1383, 0.002252] (n=5)
- C.final_mean: 0.2809 [-0.126, 0.6879] (n=5)
- D.acquisition_mean: 0.3425 [-0.05051, 0.7355] (n=5)
- D.acquired_frac: 0.7714 [0.4866, 1.056] (n=5)
- D.ratio_to_fresh_acquisition: 0.5151 [-0.07159, 1.102] (n=5)
- D.late_ratio_to_fresh: 1.346 [0.7259, 1.965] (n=5)
- D.curve_auc_mean: 0.2479 [-0.1462, 0.642] (n=5)
- G.forward_transfer_vs_fresh: 0.4698 [0.1322, 0.8074] (n=5)
- B.final_drift_abs_max: 2.974 [0.8104, 5.138] (n=5)
- H.per_query.rate: 0.3126 [0.1698, 0.4554] (n=5)
- M.max_state_bytes: 4.589e+05 [1.599e+05, 7.58e+05] (n=5)
- M.cpu_train_s: 18.84 [4.482, 33.2] (n=5)
- M.cpu_total_s: 23.01 [8.516, 37.5] (n=5)
- flags: {"overlap-crisp-posthoc100__sealed0": {"forgetting_above_L3": true, "train_eval_overlap": true}, "overlap-crisp-posthoc100__sealed1": {"forgetting_above_L3": true}, "overlap-crisp-posthoc100__sealed2": {"forgetting_above_L3": true, "train_eval_overlap": true}, "overlap-crisp-posthoc100__sealed3": {"forgetting_above_L3": true, "no_acquisition": true, "plasticity_below_fresh": true}, "overlap-crisp-posthoc100__sealed4": {"forgetting_above_L3": true}}
