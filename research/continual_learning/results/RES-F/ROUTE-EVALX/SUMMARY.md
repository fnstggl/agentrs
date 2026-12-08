# RES-F-ROUTE-EVALX summary (generated from metrics.json files by clr.evalx.runner summarize)

Mean [95% t-interval] over completed seeds; per-seed values in SUMMARY.json. Cells without DONE.json are not included and are listed as missing/failed.

## e5hist-global
cells: e5hist-global__s0=done, e5hist-global__s1=done
- C.forgetting_mean: 0.1067 [0.02893, 0.1845] (n=2)
- C.forgetting_worst: 0.1961 [-0.4538, 0.846] (n=2)
- C.forgetting_worst_transient: 0.7201 [-4.087, 5.527] (n=2)
- C.bwt: 0.8184 [-0.6434, 2.28] (n=2)
- C.final_mean: 0.001443 [-0.8627, 0.8656] (n=2)
- D.acquisition_mean: -0.8169 [-3.143, 1.509] (n=2)
- D.acquired_frac: 0 [0, 0] (n=2)
- D.curve_auc_mean: -0.4165 [-1.252, 0.4194] (n=2)
- G.forward_transfer_vs_fresh: -0.07031 [-0.5146, 0.374] (n=2)
- B.final_drift_abs_max: 6.922 [1.62, 12.22] (n=2)
- H.per_query.rate: 0.2995 [-0.241, 0.8399] (n=2)
- flags: {"e5hist-global__s0": {"forgetting_above_L3": true, "no_acquisition": true, "routing_impure": true}, "e5hist-global__s1": {"forgetting_above_L3": true, "no_acquisition": true, "routing_impure": true}}

## e5hist-bayes
cells: e5hist-bayes__s0=done, e5hist-bayes__s1=done
- C.forgetting_mean: 0.0008831 [-0.003813, 0.00558] (n=2)
- C.forgetting_worst: 0.002337 [-0.01405, 0.01872] (n=2)
- C.forgetting_worst_transient: 0.05505 [-0.6292, 0.7393] (n=2)
- C.bwt: 0.1994 [-1.939, 2.338] (n=2)
- C.final_mean: 0.9827 [0.8866, 1.079] (n=2)
- D.acquisition_mean: 0.7833 [-1.451, 3.018] (n=2)
- D.acquired_frac: 1 [1, 1] (n=2)
- D.ratio_to_fresh_acquisition: 2.155 [-0.5244, 4.834] (n=2)
- D.late_ratio_to_fresh: 1.637 [-0.06465, 3.338] (n=2)
- D.curve_auc_mean: 0.5147 [-4.786, 5.815] (n=2)
- G.forward_transfer_vs_fresh: 0.4763 [-5.808, 6.761] (n=2)
- B.final_drift_abs_max: 1.631 [-2.59, 5.852] (n=2)
- H.per_query.rate: 0.07465 [-0.01358, 0.1629] (n=2)

## e5hist-unc
cells: e5hist-unc__s0=done, e5hist-unc__s1=done
- C.forgetting_mean: 0.0008831 [-0.003813, 0.00558] (n=2)
- C.forgetting_worst: 0.002337 [-0.01405, 0.01872] (n=2)
- C.forgetting_worst_transient: 0.05505 [-0.6292, 0.7393] (n=2)
- C.bwt: 0.1994 [-1.939, 2.338] (n=2)
- C.final_mean: 0.9827 [0.8866, 1.079] (n=2)
- D.acquisition_mean: 0.7833 [-1.451, 3.018] (n=2)
- D.acquired_frac: 1 [1, 1] (n=2)
- D.ratio_to_fresh_acquisition: 2.155 [-0.5244, 4.834] (n=2)
- D.late_ratio_to_fresh: 1.637 [-0.06465, 3.338] (n=2)
- D.curve_auc_mean: 0.5147 [-4.786, 5.815] (n=2)
- G.forward_transfer_vs_fresh: 0.4763 [-5.808, 6.761] (n=2)
- B.final_drift_abs_max: 1.631 [-2.59, 5.852] (n=2)
- H.per_query.rate: 0.07465 [-0.01358, 0.1629] (n=2)

## e5hist-prederr
cells: e5hist-prederr__s0=done, e5hist-prederr__s1=done
- C.forgetting_mean: 0.002402 [-0.02275, 0.02755] (n=2)
- C.forgetting_worst: 0.00421 [-0.03316, 0.04158] (n=2)
- C.forgetting_worst_transient: 0.02924 [-0.1893, 0.2478] (n=2)
- C.bwt: 0.3624 [-3.462, 4.187] (n=2)
- C.final_mean: 0.934 [0.339, 1.529] (n=2)
- D.acquisition_mean: 0.5716 [-3.848, 4.991] (n=2)
- D.acquired_frac: 0.8333 [-1.284, 2.951] (n=2)
- D.ratio_to_fresh_acquisition: 1.014 [-6.625, 8.653] (n=2)
- D.late_ratio_to_fresh: 2.681 [-24.81, 30.18] (n=2)
- D.curve_auc_mean: 0.5201 [-4.33, 5.37] (n=2)
- G.forward_transfer_vs_fresh: 0.4637 [-5.722, 6.649] (n=2)
- B.final_drift_abs_max: 2.386 [-3.868, 8.64] (n=2)
- H.per_query.rate: 0.09462 [-0.09289, 0.2821] (n=2)
- flags: {"e5hist-prederr__s0": {"plasticity_below_fresh": true}}

## e5hist-protected
cells: e5hist-protected__s0=done, e5hist-protected__s1=done
- C.forgetting_mean: 1.481e-05 [-0.0001733, 0.000203] (n=2)
- C.forgetting_worst: 4.442e-05 [-0.00052, 0.0006089] (n=2)
- C.forgetting_worst_transient: 0.05869 [-0.3905, 0.5079] (n=2)
- C.bwt: 0.2071 [-2.025, 2.439] (n=2)
- C.final_mean: 0.9804 [0.8769, 1.084] (n=2)
- D.acquisition_mean: 0.7732 [-1.562, 3.109] (n=2)
- D.acquired_frac: 1 [1, 1] (n=2)
- D.ratio_to_fresh_acquisition: 2.117 [-0.1431, 4.378] (n=2)
- D.late_ratio_to_fresh: 1.57 [-0.9777, 4.118] (n=2)
- D.curve_auc_mean: 0.5123 [-4.831, 5.855] (n=2)
- G.forward_transfer_vs_fresh: 0.4899 [-5.678, 6.658] (n=2)
- B.final_drift_abs_max: 1.619 [-5.504, 8.742] (n=2)
- H.per_query.rate: 0.06684 [-0.01037, 0.144] (n=2)

## e6abcab-global
cells: e6abcab-global__s0=done, e6abcab-global__s1=done
- C.final_mean: 0.1666 [-1.793, 2.126] (n=2)
- D.acquisition_mean: 0.4181 [-0.8952, 1.731] (n=2)
- D.acquired_frac: 0.9 [-0.3706, 2.171] (n=2)
- D.ratio_to_fresh_acquisition: 0.4249 [-0.9078, 1.758] (n=2)
- D.late_ratio_to_fresh: 0.4176 [0.2857, 0.5494] (n=2)
- D.curve_auc_mean: 0.13 [-1.688, 1.948] (n=2)
- G.forward_transfer_vs_fresh: -0.2888 [-2.4, 1.822] (n=2)
- B.final_drift_abs_max: 2.502 [2.123, 2.882] (n=2)
- flags: {"e6abcab-global__s0": {"plasticity_below_fresh": true, "routing_impure": true}, "e6abcab-global__s1": {"plasticity_below_fresh": true, "routing_impure": true}}

## e6abcab-bayes
cells: e6abcab-bayes__s0=done, e6abcab-bayes__s1=done
- C.final_mean: 0.009476 [-0.3153, 0.3342] (n=2)
- D.acquisition_mean: -0.3854 [-1.469, 0.6982] (n=2)
- D.acquired_frac: 0.2 [0.2, 0.2] (n=2)
- D.ratio_to_fresh_acquisition: -0.3923 [-1.501, 0.7161] (n=2)
- D.late_ratio_to_fresh: 1.001 [0.9869, 1.016] (n=2)
- D.curve_auc_mean: 0.7689 [0.7381, 0.7998] (n=2)
- G.forward_transfer_vs_fresh: -0.635 [-1.11, -0.1603] (n=2)
- B.final_drift_abs_max: 3.955 [-3.339, 11.25] (n=2)
- flags: {"e6abcab-bayes__s0": {"no_acquisition": true, "routing_impure": true}, "e6abcab-bayes__s1": {"no_acquisition": true, "routing_impure": true}}

## e6abcab-unc
cells: e6abcab-unc__s0=done, e6abcab-unc__s1=done
- C.final_mean: 0.009476 [-0.3153, 0.3342] (n=2)
- D.acquisition_mean: -0.3854 [-1.469, 0.6982] (n=2)
- D.acquired_frac: 0.2 [0.2, 0.2] (n=2)
- D.ratio_to_fresh_acquisition: -0.3923 [-1.501, 0.7161] (n=2)
- D.late_ratio_to_fresh: 1.001 [0.9869, 1.016] (n=2)
- D.curve_auc_mean: 0.7689 [0.7381, 0.7998] (n=2)
- G.forward_transfer_vs_fresh: -0.635 [-1.11, -0.1603] (n=2)
- B.final_drift_abs_max: 3.955 [-3.339, 11.25] (n=2)
- flags: {"e6abcab-unc__s0": {"no_acquisition": true, "routing_impure": true}, "e6abcab-unc__s1": {"no_acquisition": true, "routing_impure": true}}

## e6abcab-prederr
cells: e6abcab-prederr__s0=done, e6abcab-prederr__s1=done
- C.final_mean: -0.002864 [-0.3268, 0.3211] (n=2)
- D.acquisition_mean: -0.4282 [-1.317, 0.461] (n=2)
- D.acquired_frac: 0.2 [0.2, 0.2] (n=2)
- D.ratio_to_fresh_acquisition: -0.4487 [-1.327, 0.4294] (n=2)
- D.late_ratio_to_fresh: 1.016 [0.9016, 1.13] (n=2)
- D.curve_auc_mean: 0.7401 [0.7295, 0.7508] (n=2)
- G.forward_transfer_vs_fresh: -0.6407 [-1.245, -0.03671] (n=2)
- B.final_drift_abs_max: 4.361 [-0.7971, 9.52] (n=2)
- flags: {"e6abcab-prederr__s0": {"no_acquisition": true, "routing_impure": true}, "e6abcab-prederr__s1": {"no_acquisition": true, "routing_impure": true}}

## e6abcab-protected
cells: e6abcab-protected__s0=done, e6abcab-protected__s1=done
- C.final_mean: 0.004857 [-0.3076, 0.3173] (n=2)
- D.acquisition_mean: -0.3796 [-1.338, 0.5788] (n=2)
- D.acquired_frac: 0.2 [0.2, 0.2] (n=2)
- D.ratio_to_fresh_acquisition: -0.3865 [-1.368, 0.5953] (n=2)
- D.late_ratio_to_fresh: 1.003 [0.9784, 1.027] (n=2)
- D.curve_auc_mean: 0.7443 [0.4692, 1.02] (n=2)
- G.forward_transfer_vs_fresh: -0.6417 [-1.11, -0.1731] (n=2)
- B.final_drift_abs_max: 3.998 [-3.545, 11.54] (n=2)
- flags: {"e6abcab-protected__s0": {"no_acquisition": true, "routing_impure": true}, "e6abcab-protected__s1": {"no_acquisition": true, "routing_impure": true}}
