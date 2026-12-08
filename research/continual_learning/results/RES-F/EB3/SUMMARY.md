# RES-F-EB3 summary (generated from metrics.json files by clr.evalx.runner summarize)

Mean [95% t-interval] over completed seeds; per-seed values in SUMMARY.json. Cells without DONE.json are not included and are listed as missing/failed.

## eb3-ft
cells: eb3-ft__s0=done, eb3-ft__s1=done, eb3-ft__s2=done
- C.forgetting_mean: 1.59 [1.295, 1.884] (n=3)
- C.forgetting_worst: 1.966 [1.95, 1.982] (n=3)
- C.forgetting_worst_transient: 1.971 [1.961, 1.981] (n=3)
- C.bwt: -1.59 [-1.884, -1.295] (n=3)
- C.final_mean: -0.6957 [-1.015, -0.3758] (n=3)
- D.acquisition_mean: 0.8411 [0.7459, 0.9363] (n=3)
- D.acquired_frac: 1 [1, 1] (n=3)
- D.ratio_to_fresh_acquisition: 0.9262 [0.878, 0.9745] (n=3)
- D.late_ratio_to_fresh: 0.8982 [0.8126, 0.9838] (n=3)
- D.curve_auc_mean: 0.3761 [0.2098, 0.5424] (n=3)
- G.forward_transfer_vs_fresh: 0.006158 [-0.0377, 0.05002] (n=3)
- G.novel_final_mean: -0.06972 [-0.3088, 0.1694] (n=3)
- G.novel_gain: 0.3298 [-0.06936, 0.7289] (n=3)
- B.final_drift_abs_max: 5.43 [4.725, 6.135] (n=3)
- H.per_query.rate: 0.9587 [0.9137, 1.004] (n=3)
- flags: {"eb3-ft__s0": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "eb3-ft__s1": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "eb3-ft__s2": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}}

## eb3-disp
cells: eb3-disp__s0=done, eb3-disp__s1=done, eb3-disp__s2=done
- C.forgetting_mean: 0.04261 [0.01139, 0.07382] (n=3)
- C.forgetting_worst: 0.3649 [0.01238, 0.7174] (n=3)
- C.forgetting_worst_transient: 0.3737 [0.02585, 0.7215] (n=3)
- C.bwt: -0.03663 [-0.06871, -0.004545] (n=3)
- C.final_mean: -0.4979 [-0.5813, -0.4145] (n=3)
- D.acquisition_mean: -0.4625 [-0.5728, -0.3522] (n=3)
- D.acquired_frac: 0.2444 [0.1966, 0.2923] (n=3)
- D.ratio_to_fresh_acquisition: -0.5103 [-0.6564, -0.3642] (n=3)
- D.late_ratio_to_fresh: -1.036 [-1.241, -0.8313] (n=3)
- D.curve_auc_mean: -0.6321 [-0.7558, -0.5085] (n=3)
- G.forward_transfer_vs_fresh: 0.03011 [-0.06061, 0.1208] (n=3)
- G.novel_final_mean: -0.4474 [-0.9522, 0.05744] (n=3)
- G.novel_gain: -0.04789 [-0.8952, 0.7994] (n=3)
- B.final_drift_abs_max: 1.87 [0.506, 3.235] (n=3)
- H.per_query.rate: 0.2838 [0.2739, 0.2936] (n=3)
- flags: {"eb3-disp__s0": {"forgetting_above_L3": true, "no_acquisition": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "eb3-disp__s1": {"forgetting_above_L3": true, "no_acquisition": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "eb3-disp__s2": {"forgetting_above_L3": true, "no_acquisition": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}}

## eb3-both
cells: eb3-both__s0=done, eb3-both__s1=done, eb3-both__s2=done
- C.forgetting_mean: 0.02695 [0.02082, 0.03309] (n=3)
- C.forgetting_worst: 0.1733 [0.02617, 0.3204] (n=3)
- C.forgetting_worst_transient: 0.1733 [0.02618, 0.3204] (n=3)
- C.bwt: -0.02431 [-0.03139, -0.01723] (n=3)
- C.final_mean: 0.1022 [-0.1981, 0.4024] (n=3)
- D.acquisition_mean: 0.1257 [-0.1813, 0.4327] (n=3)
- D.acquired_frac: 0.5889 [0.4165, 0.7613] (n=3)
- D.ratio_to_fresh_acquisition: 0.1379 [-0.1964, 0.4722] (n=3)
- D.late_ratio_to_fresh: -0.8821 [-1.536, -0.2279] (n=3)
- D.curve_auc_mean: -0.08556 [-0.4059, 0.2348] (n=3)
- G.forward_transfer_vs_fresh: 0.1541 [-0.2116, 0.5199] (n=3)
- G.novel_final_mean: 0.1794 [-0.04294, 0.4017] (n=3)
- G.novel_gain: 0.5789 [0.06733, 1.09] (n=3)
- B.final_drift_abs_max: 1.21 [0.4188, 2.001] (n=3)
- H.per_query.rate: 0.2689 [0.2475, 0.2903] (n=3)
- flags: {"eb3-both__s0": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "eb3-both__s1": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "eb3-both__s2": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}}

## eb3-both-cfhead
cells: eb3-both-cfhead__s0=done, eb3-both-cfhead__s1=done, eb3-both-cfhead__s2=done
- C.forgetting_mean: 0.6302 [0.4944, 0.766] (n=3)
- C.forgetting_worst: 1.915 [1.759, 2.071] (n=3)
- C.forgetting_worst_transient: 1.948 [1.906, 1.99] (n=3)
- C.bwt: -0.6295 [-0.7654, -0.4936] (n=3)
- C.final_mean: -0.7321 [-0.9567, -0.5075] (n=3)
- D.acquisition_mean: -0.1236 [-0.3547, 0.1075] (n=3)
- D.acquired_frac: 0.4444 [0.2721, 0.6168] (n=3)
- D.ratio_to_fresh_acquisition: -0.133 [-0.3888, 0.1227] (n=3)
- D.late_ratio_to_fresh: -1.064 [-1.104, -1.024] (n=3)
- D.curve_auc_mean: -0.3328 [-0.6003, -0.0653] (n=3)
- G.forward_transfer_vs_fresh: -0.02166 [-0.03191, -0.01142] (n=3)
- G.novel_final_mean: -1 [-1, -1] (n=3)
- G.novel_gain: -0.8552 [-1.131, -0.5795] (n=3)
- B.final_drift_abs_max: 37.03 [0.5293, 73.54] (n=3)
- H.per_query.rate: 0.4654 [0.4435, 0.4873] (n=3)
- flags: {"eb3-both-cfhead__s0": {"forgetting_above_L3": true, "no_acquisition": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "eb3-both-cfhead__s1": {"forgetting_above_L3": true, "no_acquisition": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "eb3-both-cfhead__s2": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}}

## eb3-cfhead-frozen-trunk
cells: eb3-cfhead-frozen-trunk__s0=done, eb3-cfhead-frozen-trunk__s1=done, eb3-cfhead-frozen-trunk__s2=done
- C.forgetting_mean: 0.7922 [0.5661, 1.018] (n=3)
- C.forgetting_worst: 1.969 [1.938, 2] (n=3)
- C.forgetting_worst_transient: 1.969 [1.938, 2] (n=3)
- C.bwt: -0.7922 [-1.018, -0.5661] (n=3)
- C.final_mean: -0.8859 [-1.233, -0.5384] (n=3)
- D.acquisition_mean: -0.12 [-0.3236, 0.08355] (n=3)
- D.acquired_frac: 0.4556 [0.3291, 0.582] (n=3)
- D.ratio_to_fresh_acquisition: -0.1268 [-0.3468, 0.09329] (n=3)
- D.late_ratio_to_fresh: -1.045 [-1.079, -1.012] (n=3)
- D.curve_auc_mean: -0.2984 [-0.5555, -0.04133] (n=3)
- G.forward_transfer_vs_fresh: -0.008701 [-0.09782, 0.08042] (n=3)
- G.novel_final_mean: -1 [-1, -1] (n=3)
- G.novel_gain: -0.8552 [-1.131, -0.5795] (n=3)
- B.final_drift_abs_max: 10.69 [4.957, 16.43] (n=3)
- H.per_query.rate: 0.4944 [0.4509, 0.5378] (n=3)
- flags: {"eb3-cfhead-frozen-trunk__s0": {"forgetting_above_L3": true, "no_acquisition": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "eb3-cfhead-frozen-trunk__s1": {"forgetting_above_L3": true, "no_acquisition": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "eb3-cfhead-frozen-trunk__s2": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}}

## eb3-both-cfhead-grow
cells: eb3-both-cfhead-grow__s0=done, eb3-both-cfhead-grow__s1=done, eb3-both-cfhead-grow__s2=done
- C.forgetting_mean: 0.9185 [0.6761, 1.161] (n=3)
- C.forgetting_worst: 1.959 [1.943, 1.974] (n=3)
- C.forgetting_worst_transient: 1.959 [1.943, 1.974] (n=3)
- C.bwt: -0.9164 [-1.16, -0.673] (n=3)
- C.final_mean: -0.8535 [-1.246, -0.4613] (n=3)
- D.acquisition_mean: 0.03242 [-0.2091, 0.2739] (n=3)
- D.acquired_frac: 0.5333 [0.3677, 0.6989] (n=3)
- D.ratio_to_fresh_acquisition: 0.03314 [-0.2235, 0.2898] (n=3)
- D.late_ratio_to_fresh: -1.064 [-1.104, -1.024] (n=3)
- D.curve_auc_mean: -0.2271 [-0.5287, 0.07462] (n=3)
- G.forward_transfer_vs_fresh: -0.02043 [-0.05922, 0.01836] (n=3)
- G.novel_final_mean: -1 [-1, -1] (n=3)
- G.novel_gain: -0.8552 [-1.131, -0.5795] (n=3)
- B.final_drift_abs_max: 120.2 [-95.87, 336.3] (n=3)
- H.per_query.rate: 0.6169 [0.5555, 0.6782] (n=3)
- flags: {"eb3-both-cfhead-grow__s0": {"forgetting_above_L3": true, "no_acquisition": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "eb3-both-cfhead-grow__s1": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "eb3-both-cfhead-grow__s2": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}}

## eb3-both-cfhead-lam1
cells: eb3-both-cfhead-lam1__s0=done, eb3-both-cfhead-lam1__s1=done, eb3-both-cfhead-lam1__s2=done
- C.forgetting_mean: 0.06405 [0.0313, 0.0968] (n=3)
- C.forgetting_worst: 0.6321 [0.4766, 0.7877] (n=3)
- C.forgetting_worst_transient: 0.642 [0.5027, 0.7813] (n=3)
- C.bwt: -0.06333 [-0.0963, -0.03037] (n=3)
- C.final_mean: 0.07371 [-0.2366, 0.384] (n=3)
- D.acquisition_mean: 0.1349 [-0.1478, 0.4176] (n=3)
- D.acquired_frac: 0.5778 [0.4513, 0.7043] (n=3)
- D.ratio_to_fresh_acquisition: 0.1403 [-0.1517, 0.4322] (n=3)
- D.late_ratio_to_fresh: -0.86 [-1.405, -0.3149] (n=3)
- D.curve_auc_mean: -0.03562 [-0.3466, 0.2753] (n=3)
- G.forward_transfer_vs_fresh: 0.1795 [-0.1572, 0.5162] (n=3)
- G.novel_final_mean: -0.1232 [-1.741, 1.495] (n=3)
- G.novel_gain: 0.02161 [-1.633, 1.676] (n=3)
- B.final_drift_abs_max: 2.338 [0.3557, 4.319] (n=3)
- H.per_query.rate: 0.3267 [0.2567, 0.3968] (n=3)
- flags: {"eb3-both-cfhead-lam1__s0": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "eb3-both-cfhead-lam1__s1": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "eb3-both-cfhead-lam1__s2": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}}

## eb3-analytic-rf1024
cells: eb3-analytic-rf1024__s0=done, eb3-analytic-rf1024__s1=done, eb3-analytic-rf1024__s2=done
- C.forgetting_mean: 0.02248 [0.01365, 0.03131] (n=3)
- C.forgetting_worst: 0.06718 [0.03998, 0.09439] (n=3)
- C.forgetting_worst_transient: 0.07142 [0.05431, 0.08853] (n=3)
- C.bwt: -0.01815 [-0.02171, -0.01458] (n=3)
- C.final_mean: 0.9182 [0.8684, 0.968] (n=3)
- D.acquisition_mean: 0.9358 [0.8873, 0.9842] (n=3)
- D.acquired_frac: 1 [1, 1] (n=3)
- D.ratio_to_fresh_acquisition: 0.9678 [0.9514, 0.9843] (n=3)
- D.late_ratio_to_fresh: 0.9381 [0.9138, 0.9623] (n=3)
- D.curve_auc_mean: 0.6973 [0.5824, 0.8122] (n=3)
- G.forward_transfer_vs_fresh: 0.3925 [-0.1104, 0.8954] (n=3)
- G.novel_final_mean: 0.5739 [0.304, 0.8439] (n=3)
- G.novel_gain: 0.7187 [0.6202, 0.8172] (n=3)
- B.final_drift_abs_max: 1.026 [0.6942, 1.358] (n=3)
- H.per_query.rate: 0.4149 [0.3533, 0.4765] (n=3)
- flags: {"eb3-analytic-rf1024__s0": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "eb3-analytic-rf1024__s1": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "eb3-analytic-rf1024__s2": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}}
