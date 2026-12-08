# EVALX-VALIDATION summary (generated from metrics.json files by clr.evalx.runner summarize)

Mean [95% t-interval] over completed seeds; per-seed values in SUMMARY.json. Cells without DONE.json are not included and are listed as missing/failed.

## cls-analytic-rf1024
cells: cls-analytic-rf1024__s0=done, cls-analytic-rf1024__s1=done, cls-analytic-rf1024__s2=done, cls-analytic-rf1024__sealed0=done
- C.forgetting_mean: 0.007368 [0.003561, 0.01118] (n=4)
- C.forgetting_worst: 0.03 [0.01701, 0.04299] (n=4)
- C.forgetting_worst_transient: 0.0525 [0.03727, 0.06773] (n=4)
- C.bwt: -0.005 [-0.008714, -0.001286] (n=4)
- C.final_mean: 0.9909 [0.9866, 0.9951] (n=4)
- D.acquisition_mean: 0.9956 [0.992, 0.9993] (n=4)
- D.acquired_frac: 1 [1, 1] (n=4)
- D.ratio_to_fresh_acquisition: 0.9961 [0.9927, 0.9996] (n=4)
- D.late_ratio_to_fresh: 0.9887 [0.9802, 0.9972] (n=4)
- D.curve_auc_mean: 0.9313 [0.9269, 0.9358] (n=4)
- G.forward_transfer_vs_fresh: 0 [0, 0] (n=4)
- B.final_drift_abs_max: 0.7662 [0.5647, 0.9676] (n=4)
- H.per_query.rate: 0.007535 [0.004739, 0.01033] (n=4)
- flags: {"cls-analytic-rf1024__s0": {"forgetting_above_L3": true}, "cls-analytic-rf1024__s1": {"forgetting_above_L3": true}, "cls-analytic-rf1024__s2": {"forgetting_above_L3": true}, "cls-analytic-rf1024__sealed0": {"forgetting_above_L3": true}}

## cls-replay
cells: cls-replay__s0=done, cls-replay__s1=done, cls-replay__s2=done, cls-replay__sealed0=done
- C.forgetting_mean: 0.2601 [0.1338, 0.3865] (n=4)
- C.forgetting_worst: 0.5575 [0.4241, 0.6909] (n=4)
- C.forgetting_worst_transient: 0.905 [0.751, 1.059] (n=4)
- C.bwt: -0.2345 [-0.3737, -0.09522] (n=4)
- C.final_mean: 0.6252 [0.5525, 0.698] (n=4)
- D.acquisition_mean: 0.848 [0.7538, 0.9422] (n=4)
- D.acquired_frac: 0.9125 [0.7932, 1.032] (n=4)
- D.ratio_to_fresh_acquisition: 0.8496 [0.7543, 0.9449] (n=4)
- D.late_ratio_to_fresh: 0.7004 [0.4247, 0.9761] (n=4)
- D.curve_auc_mean: 0.3129 [0.2673, 0.3584] (n=4)
- G.forward_transfer_vs_fresh: -0.01908 [-0.02461, -0.01355] (n=4)
- B.final_drift_abs_max: 23.33 [22.37, 24.29] (n=4)
- H.per_query.rate: 0.3264 [0.2103, 0.4425] (n=4)
- flags: {"cls-replay__s0": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "cls-replay__s1": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "cls-replay__s2": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "cls-replay__sealed0": {"forgetting_above_L3": true, "plasticity_below_fresh": true}}

## cls-finetune-adam
cells: cls-finetune-adam__s0=done, cls-finetune-adam__s1=done, cls-finetune-adam__s2=done, cls-finetune-adam__sealed0=done
- C.forgetting_mean: 0.6722 [0.5775, 0.767] (n=4)
- C.forgetting_worst: 0.99 [0.9582, 1.022] (n=4)
- C.forgetting_worst_transient: 1 [1, 1] (n=4)
- C.bwt: -0.6051 [-0.7015, -0.5087] (n=4)
- C.final_mean: 0.1236 [0.04398, 0.2033] (n=4)
- D.acquisition_mean: 0.6985 [0.5966, 0.8004] (n=4)
- D.acquired_frac: 0.6375 [0.3999, 0.8751] (n=4)
- D.ratio_to_fresh_acquisition: 0.7003 [0.5979, 0.8026] (n=4)
- D.late_ratio_to_fresh: 0.3649 [0.1418, 0.5881] (n=4)
- D.curve_auc_mean: 0.2477 [0.2099, 0.2854] (n=4)
- G.forward_transfer_vs_fresh: -0.02132 [-0.02618, -0.01646] (n=4)
- B.final_drift_abs_max: 22.62 [20.52, 24.71] (n=4)
- H.per_query.rate: 0.8842 [0.779, 0.9893] (n=4)
- flags: {"cls-finetune-adam__s0": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "cls-finetune-adam__s1": {"forgetting_above_L3": true, "no_acquisition": true, "plasticity_below_fresh": true}, "cls-finetune-adam__s2": {"forgetting_above_L3": true, "plasticity_below_fresh": true}, "cls-finetune-adam__sealed0": {"forgetting_above_L3": true, "plasticity_below_fresh": true}}

## comp-analytic-rf1024
cells: comp-analytic-rf1024__s0=done, comp-analytic-rf1024__s1=done, comp-analytic-rf1024__s2=done, comp-analytic-rf1024__sealed0=done
- C.forgetting_mean: 0.003701 [0.00186, 0.005542] (n=4)
- C.forgetting_worst: 0.04008 [-0.002235, 0.08239] (n=4)
- C.forgetting_worst_transient: 0.4821 [0.2509, 0.7132] (n=4)
- C.bwt: 0.07018 [0.05837, 0.08198] (n=4)
- C.final_mean: 0.7815 [0.7494, 0.8136] (n=4)
- D.acquisition_mean: 0.7127 [0.6694, 0.7561] (n=4)
- D.acquired_frac: 0.99 [0.9716, 1.008] (n=4)
- D.ratio_to_fresh_acquisition: 0.8999 [0.8707, 0.9291] (n=4)
- D.late_ratio_to_fresh: 0.9858 [0.9105, 1.061] (n=4)
- D.curve_auc_mean: 0.6835 [0.6398, 0.7271] (n=4)
- G.forward_transfer_vs_fresh: 0.5686 [0.5329, 0.6043] (n=4)
- G.novel_final_mean: 0.7367 [0.6867, 0.7866] (n=4)
- G.novel_gain: 0.9869 [0.873, 1.101] (n=4)
- B.final_drift_abs_max: 2.129 [2.001, 2.257] (n=4)
- H.per_query.rate: 0.3594 [0.3498, 0.369] (n=4)
- flags: {"comp-analytic-rf1024__s0": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "comp-analytic-rf1024__s1": {"privileged_context_in_x": true}, "comp-analytic-rf1024__s2": {"forgetting_above_L3": true, "plasticity_below_fresh": true, "privileged_context_in_x": true}, "comp-analytic-rf1024__sealed0": {"forgetting_above_L3": true, "privileged_context_in_x": true}}

## comp-replay
cells: comp-replay__s0=done, comp-replay__s1=done, comp-replay__s2=done, comp-replay__sealed0=done
- C.forgetting_mean: 0.03823 [0.01814, 0.05832] (n=4)
- C.forgetting_worst: 0.1827 [0.1114, 0.254] (n=4)
- C.forgetting_worst_transient: 1.311 [0.9083, 1.713] (n=4)
- C.bwt: 0.009093 [-0.01249, 0.03067] (n=4)
- C.final_mean: 0.7654 [0.7357, 0.7951] (n=4)
- D.acquisition_mean: 0.7565 [0.7405, 0.7725] (n=4)
- D.acquired_frac: 1 [1, 1] (n=4)
- D.ratio_to_fresh_acquisition: 1.069 [1.039, 1.099] (n=4)
- D.late_ratio_to_fresh: 1.106 [1.078, 1.134] (n=4)
- D.curve_auc_mean: 0.6321 [0.6091, 0.6552] (n=4)
- G.forward_transfer_vs_fresh: 1.072 [0.8976, 1.246] (n=4)
- G.novel_final_mean: 0.7244 [0.6579, 0.7908] (n=4)
- G.novel_gain: 1.393 [1.093, 1.693] (n=4)
- B.final_drift_abs_max: 2.017 [1.666, 2.369] (n=4)
- H.per_query.rate: 0.4613 [0.4336, 0.4891] (n=4)
- flags: {"comp-replay__s0": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "comp-replay__s1": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "comp-replay__s2": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "comp-replay__sealed0": {"forgetting_above_L3": true, "privileged_context_in_x": true}}

## comp-finetune-adam
cells: comp-finetune-adam__s0=done, comp-finetune-adam__s1=done, comp-finetune-adam__s2=done, comp-finetune-adam__sealed0=done
- C.forgetting_mean: 0.3065 [0.1735, 0.4395] (n=4)
- C.forgetting_worst: 1.107 [0.6524, 1.562] (n=4)
- C.forgetting_worst_transient: 1.747 [1.628, 1.866] (n=4)
- C.bwt: -0.2832 [-0.4063, -0.16] (n=4)
- C.final_mean: 0.4078 [0.2601, 0.5556] (n=4)
- D.acquisition_mean: 0.6853 [0.6544, 0.7162] (n=4)
- D.acquired_frac: 0.99 [0.9716, 1.008] (n=4)
- D.ratio_to_fresh_acquisition: 0.9804 [0.925, 1.036] (n=4)
- D.late_ratio_to_fresh: 1.04 [1.019, 1.061] (n=4)
- D.curve_auc_mean: 0.3656 [0.3452, 0.386] (n=4)
- G.forward_transfer_vs_fresh: 0.5575 [0.3759, 0.739] (n=4)
- G.novel_final_mean: 0.2494 [0.121, 0.3778] (n=4)
- G.novel_gain: 0.9693 [0.685, 1.254] (n=4)
- B.final_drift_abs_max: 3.982 [3.316, 4.649] (n=4)
- H.per_query.rate: 0.6645 [0.6223, 0.7068] (n=4)
- flags: {"comp-finetune-adam__s0": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "comp-finetune-adam__s1": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "comp-finetune-adam__s2": {"forgetting_above_L3": true, "privileged_context_in_x": true}, "comp-finetune-adam__sealed0": {"forgetting_above_L3": true, "privileged_context_in_x": true}}
