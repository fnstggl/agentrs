# Round 5 screening report (EVAL-P5) — generated from raw files

Generated 2026-12-09 06:11 UTC by `PYTHONPATH=src python reviews/R5/make_report.py` from `results/R5-SCREEN-*/` (**1000 / 1005 screening cells done**; cells without DONE.json are never used). All numbers are [EMP-ours] on SEALED seeds (paired across arms within a family; seeds appear only as commitments), produced by the process-separated evaluator `clr.evalx` v1.4; mean [95% t-interval] over seeds, n = seeds available. Scores: R² clipped at -1 on the sealed split of each capability (higher is better). Bytes = evaluator-measured serialised state, max over evaluation rows and restart points (CHANGELOG v1.4). Hyper-parameters: 8 configurations per arm on dev seed 1000 (R5-DEC-1/2), selection per family below. Byte budget 1 MiB for every sized arm (E-B12: 64 KiB / 256 KiB / 1 MiB); unsized arms (joint, RES-E mech, VCEN) are measured and flagged.

Arms: baselines `replay` (MLP+reservoir replay), `derpp` (DER++), `ridge` (exact RF ridge, no protection), `ridge_disc` (discounted RF ridge), `knn` (reservoir kNN, retrieval); references `fresh` (MLP re-initialised at each hidden boundary: plasticity reference) and `joint` (retraining on all data, unbounded memory) — both use hidden boundaries; candidates `rex0`, `rexc` (REX-0 / REX-C, IMPL-A), `v0p`, `v1` (VCEN V0+ / V1 schema-free, IMPL-A), `v0p_schema`, `v1_schema` (**schema-conditional**: given the generator's declared x_layout), ablations `v1-routoff`, `rex0-gateoff`, `rexc-design`; RES-E's label-free mechanism learner `mech-layout` (public typed layout) / `mech-nolayout` (stand-in for VMWM's change core, R5-DEC-4); IMPL-B's `certgate` (RES-G certified gated features), `crisp-design` and `crisp-posthoc100` (CRISP-lite; the 100-nat rule is POST HOC) and their schema-conditional E-B3 arms, registered after the baselines in R5-SCREEN-EB{3,7}-IMPLB on the same paired sealed episodes.

## 0. Key paired comparisons (main variant of each family; generated)

Primary score: final mean over learned capabilities (E-B6: current-regime final; E-B12: per budget). 'best baseline' = the byte-matched baseline arm (replay, derpp, ridge, ridge_disc, knn; within its byte budget in every seed) with the highest mean primary score; differences are PAIRED per sealed seed (same episode), mean [95% t-interval]. Level-3 = all five checks of section 2 pass (as registered). 'Level-3 post hoc' = the same checks with the trend check read as late-minus-early >= -0.005 instead of >= 0 (R5-DEC-8, coordinator, decided AFTER seeing sealed results: exact learners' trend is about -3e-8 of float rounding). Bytes: 'matched' = within the 1 MiB budget in every seed, else the measured mean is shown (Pareto point, not byte-matched).

| family / variant | arm | n | primary | vs best baseline (which) | mean F | vs best baseline F | bytes | Level-3 | Level-3 post hoc |
|---|---|---|---|---|---|---|---|---|---|
| EB1 / calib | knn | 5 | 0.856 [0.846, 0.867] | – (best baseline) | 0.001 | – | matched | not established (inconclusive: no_late_decline) | not established (inconclusive: no_late_decline) |
| EB1 / calib | fresh | 5 | -0.770 [-0.905, -0.635] | -1.626 [-1.757, -1.495] (knn) | 0.645 | 0.645 [0.478, 0.811] | matched | fail: mean_F,worst_F,acquired_frac,no_late_decline (inconclusive: late_vs_fresh) | fail: mean_F,worst_F,acquired_frac,no_late_decline (inconclusive: late_vs_fresh) |
| EB1 / calib | joint | 5 | 0.564 [0.550, 0.578] | -0.292 [-0.310, -0.273] (knn) | 0.019 | 0.019 [0.007, 0.030] | 678 KiB | fail: mean_F,no_late_decline (inconclusive: worst_F,late_vs_fresh) | fail: mean_F,no_late_decline (inconclusive: worst_F,late_vs_fresh) |
| EB1 / calib | rex0 | 5 | 1.000 [1.000, 1.000] | 0.144 [0.133, 0.154] (knn) | 0.000 | -0.001 [-0.001, -0.001] | matched | fail: no_late_decline | PASS |
| EB1 / calib | rexc | 5 | 1.000 [1.000, 1.000] | 0.144 [0.133, 0.154] (knn) | 0.000 | -0.001 [-0.001, -0.001] | matched | fail: no_late_decline | PASS |
| EB1 / calib | v0p | 5 | 1.000 [1.000, 1.000] | 0.144 [0.133, 0.154] (knn) | 0.000 | -0.001 [-0.001, -0.001] | matched | fail: no_late_decline | PASS |
| EB1 / calib | v1 | 5 | 0.969 [0.964, 0.975] | 0.113 [0.098, 0.128] (knn) | 0.002 | 0.001 [-0.001, 0.004] | 5539 KiB | fail: no_late_decline (inconclusive: worst_F) | fail: no_late_decline (inconclusive: worst_F) |
| EB1 / calib | v1-routoff | 5 | 0.834 [0.804, 0.863] | -0.023 [-0.056, 0.010] (knn) | 0.067 | 0.066 [0.059, 0.074] | 25588 KiB | fail: mean_F,worst_F,no_late_decline | fail: mean_F,worst_F,no_late_decline |
| EB3 / calib | certgate | 5 | 0.821 [0.777, 0.865] | -0.026 [-0.050, -0.003] (ridge) | 0.059 | 0.002 [-0.011, 0.014] | 1501 KiB | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| EB3 / calib | crisp-design | 5 | 0.855 [0.798, 0.912] | 0.007 [-0.019, 0.034] (ridge) | 0.042 | -0.016 [-0.032, 0.001] | 14819 KiB | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| EB3 / calib | crisp-posthoc100 | 5 | 0.886 [0.852, 0.921] | 0.039 [0.031, 0.047] (ridge) | 0.043 | -0.015 [-0.019, -0.011] | 1201 KiB | fail: mean_F,worst_F,no_late_decline (inconclusive: late_vs_fresh) | fail: mean_F,worst_F,no_late_decline (inconclusive: late_vs_fresh) |
| EB3 / calib | crisp-design-schema | 5 | 0.939 [0.920, 0.958] | 0.091 [0.073, 0.109] (ridge) | 0.016 | -0.041 [-0.054, -0.029] | 2483 KiB | fail: mean_F (inconclusive: worst_F,no_late_decline) | fail: mean_F (inconclusive: worst_F,no_late_decline) |
| EB3 / calib | crisp-posthoc100-schema | 5 | 0.941 [0.927, 0.956] | 0.094 [0.072, 0.115] (ridge) | 0.015 | -0.043 [-0.057, -0.029] | 2484 KiB | fail: mean_F (inconclusive: worst_F,no_late_decline) | fail: mean_F (inconclusive: worst_F,no_late_decline) |
| EB3 / calib | ridge | 5 | 0.848 [0.812, 0.883] | – (best baseline) | 0.057 | – | matched | fail: mean_F,worst_F,no_late_decline (inconclusive: late_vs_fresh) | fail: mean_F,worst_F,no_late_decline (inconclusive: late_vs_fresh) |
| EB3 / calib | fresh | 5 | -0.915 [-0.964, -0.866] | -1.763 [-1.814, -1.712] (ridge) | 0.329 | 0.272 [0.164, 0.379] | matched | fail: mean_F,worst_F,acquired_frac (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F,acquired_frac (inconclusive: late_vs_fresh,no_late_decline) |
| EB3 / calib | joint | 5 | 0.817 [0.753, 0.882] | -0.030 [-0.068, 0.008] (ridge) | 0.077 | 0.020 [-0.013, 0.052] | 308 KiB | fail: mean_F,worst_F (inconclusive: late_vs_fresh) | fail: mean_F,worst_F (inconclusive: late_vs_fresh) |
| EB3 / calib | rex0 | 5 | 0.693 [0.571, 0.815] | -0.155 [-0.246, -0.064] (ridge) | 0.115 | 0.058 [0.011, 0.104] | matched | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| EB3 / calib | rexc | 5 | 0.693 [0.571, 0.815] | -0.155 [-0.246, -0.064] (ridge) | 0.115 | 0.058 [0.011, 0.104] | matched | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| EB3 / calib | v0p | 5 | 0.811 [0.761, 0.860] | -0.037 [-0.059, -0.015] (ridge) | 0.075 | 0.017 [0.010, 0.025] | 1166 KiB | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| EB3 / calib | v1 | 5 | 0.911 [0.880, 0.941] | 0.063 [0.012, 0.114] (ridge) | 0.028 | -0.030 [-0.063, 0.003] | 7058 KiB | fail: mean_F (inconclusive: worst_F,late_vs_fresh,no_late_decline) | fail: mean_F (inconclusive: worst_F,late_vs_fresh,no_late_decline) |
| EB3 / calib | v0p_schema | 5 | 0.915 [0.889, 0.940] | 0.067 [0.053, 0.080] (ridge) | 0.024 | -0.033 [-0.040, -0.026] | 7919 KiB | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| EB3 / calib | v1_schema | 5 | 0.798 [0.712, 0.885] | -0.049 [-0.137, 0.038] (ridge) | 0.116 | 0.058 [-0.031, 0.148] | 12475 KiB | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| EB3 / calib | v1-routoff | 5 | 0.174 [-0.164, 0.512] | -0.673 [-1.024, -0.323] (ridge) | 0.460 | 0.402 [0.249, 0.556] | 9532 KiB | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) |
| EB4 / calib | replay | 5 | 0.764 [0.728, 0.801] | – (best baseline) | 0.020 | – | matched | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| EB4 / calib | fresh | 5 | -0.638 [-0.854, -0.422] | -1.403 [-1.600, -1.205] (replay) | 0.486 | 0.466 [0.234, 0.699] | matched | fail: mean_F,worst_F,acquired_frac (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F,acquired_frac (inconclusive: late_vs_fresh,no_late_decline) |
| EB4 / calib | joint | 5 | 0.757 [0.716, 0.798] | -0.007 [-0.021, 0.006] (replay) | 0.028 | 0.007 [0.002, 0.012] | 476 KiB | fail: mean_F,worst_F (inconclusive: late_vs_fresh) | fail: mean_F,worst_F (inconclusive: late_vs_fresh) |
| EB4 / calib | rex0 | 5 | 0.696 [0.663, 0.729] | -0.068 [-0.098, -0.039] (replay) | 0.018 | -0.002 [-0.019, 0.016] | matched | fail: late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) | fail: late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) |
| EB4 / calib | rexc | 5 | 0.696 [0.663, 0.729] | -0.068 [-0.098, -0.039] (replay) | 0.018 | -0.002 [-0.019, 0.016] | matched | fail: late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) | fail: late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) |
| EB4 / calib | v0p | 5 | 0.583 [0.561, 0.605] | -0.181 [-0.222, -0.141] (replay) | 0.076 | 0.056 [0.025, 0.087] | 1908 KiB | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) |
| EB4 / calib | v1 | 5 | 0.676 [0.609, 0.743] | -0.088 [-0.138, -0.038] (replay) | 0.025 | 0.005 [-0.012, 0.022] | 2591 KiB | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) |
| EB4 / calib | v0p_schema | 5 | 0.158 [0.059, 0.257] | -0.607 [-0.700, -0.513] (replay) | 0.220 | 0.200 [0.156, 0.244] | 1661 KiB | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| EB4 / calib | v1_schema | 5 | 0.701 [0.445, 0.956] | -0.064 [-0.322, 0.195] (replay) | 0.285 | 0.264 [0.012, 0.516] | 9596 KiB | fail: mean_F,worst_F (inconclusive: no_late_decline) | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| EB4 / calib | mech-layout | 5 | 0.928 [0.908, 0.947] | 0.164 [0.135, 0.192] (replay) | 0.038 | 0.018 [-0.001, 0.037] | 1501 KiB | fail: mean_F,worst_F (inconclusive: no_late_decline) | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| EB4 / calib | mech-nolayout | 5 | -0.321 [-0.563, -0.079] | -1.086 [-1.344, -0.827] (replay) | 1.294 | 1.274 [1.027, 1.522] | 4423 KiB | fail: mean_F,worst_F | fail: mean_F,worst_F |
| EB4 / calib | v1-routoff | 5 | 0.309 [0.166, 0.452] | -0.456 [-0.610, -0.302] (replay) | 0.239 | 0.218 [0.141, 0.296] | 11664 KiB | fail: mean_F,worst_F,late_vs_fresh (inconclusive: acquired_frac,no_late_decline) | fail: mean_F,worst_F,late_vs_fresh (inconclusive: acquired_frac,no_late_decline) |
| EB5 / history | replay | 5 | 0.687 [0.571, 0.802] | – (best baseline) | 0.047 | – | matched | not established (inconclusive: mean_F,worst_F,acquired_frac,late_vs_fresh,no_late_decline) | not established (inconclusive: mean_F,worst_F,acquired_frac,late_vs_fresh,no_late_decline) |
| EB5 / history | fresh | 5 | -0.840 [-1.160, -0.520] | -1.527 [-1.922, -1.132] (replay) | 1.041 | 0.993 [0.647, 1.340] | matched | fail: mean_F,worst_F,acquired_frac (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F,acquired_frac (inconclusive: late_vs_fresh,no_late_decline) |
| EB5 / history | joint | 5 | 0.719 [0.633, 0.805] | 0.032 [-0.003, 0.068] (replay) | 0.048 | 0.000 [-0.023, 0.023] | 824 KiB | not established (inconclusive: mean_F,worst_F,acquired_frac,late_vs_fresh,no_late_decline) | not established (inconclusive: mean_F,worst_F,acquired_frac,late_vs_fresh,no_late_decline) |
| EB5 / history | rex0 | 5 | 0.679 [0.563, 0.796] | -0.008 [-0.043, 0.028] (replay) | 0.014 | -0.033 [-0.076, 0.010] | matched | not established (inconclusive: mean_F,worst_F,acquired_frac,late_vs_fresh,no_late_decline) | not established (inconclusive: mean_F,worst_F,acquired_frac,late_vs_fresh,no_late_decline) |
| EB5 / history | rexc | 5 | 0.651 [0.521, 0.781] | -0.036 [-0.075, 0.003] (replay) | 0.022 | -0.026 [-0.068, 0.017] | matched | not established (inconclusive: mean_F,worst_F,acquired_frac,late_vs_fresh,no_late_decline) | not established (inconclusive: mean_F,worst_F,acquired_frac,late_vs_fresh,no_late_decline) |
| EB5 / history | v0p | 5 | 0.492 [0.216, 0.768] | -0.195 [-0.426, 0.036] (replay) | 0.084 | 0.037 [-0.049, 0.123] | matched | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| EB5 / history | v1 | 5 | 0.618 [0.474, 0.763] | -0.069 [-0.235, 0.097] (replay) | 0.058 | 0.011 [-0.060, 0.081] | 1016 KiB | not established (inconclusive: mean_F,worst_F,acquired_frac,late_vs_fresh,no_late_decline) | not established (inconclusive: mean_F,worst_F,acquired_frac,late_vs_fresh,no_late_decline) |
| EB5 / history | mech-nolayout | 5 | 0.187 [-0.069, 0.442] | -0.500 [-0.795, -0.205] (replay) | 0.779 | 0.732 [0.432, 1.032] | 2650 KiB | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| EB5 / history | v1-routoff | 5 | 0.587 [0.443, 0.732] | -0.099 [-0.282, 0.083] (replay) | 0.059 | 0.012 [-0.067, 0.091] | 7499 KiB | not established (inconclusive: mean_F,worst_F,acquired_frac,late_vs_fresh,no_late_decline) | not established (inconclusive: mean_F,worst_F,acquired_frac,late_vs_fresh,no_late_decline) |
| EB6 / calib | ridge_disc | 5 | 0.979 [0.969, 0.990] | – (best baseline) | – | – | matched | not established (inconclusive: mean_F,worst_F,no_late_decline) | not established (inconclusive: mean_F,worst_F,no_late_decline) |
| EB6 / calib | fresh | 5 | -0.935 [-1.047, -0.822] | -1.914 [-2.025, -1.803] (ridge_disc) | – | – | matched | fail: acquired_frac (inconclusive: mean_F,worst_F,late_vs_fresh,no_late_decline) | fail: acquired_frac (inconclusive: mean_F,worst_F,late_vs_fresh,no_late_decline) |
| EB6 / calib | joint | 5 | 0.112 [-0.047, 0.271] | -0.867 [-1.020, -0.713] (ridge_disc) | – | – | 322 KiB | not established (inconclusive: mean_F,worst_F,acquired_frac,late_vs_fresh,no_late_decline) | not established (inconclusive: mean_F,worst_F,acquired_frac,late_vs_fresh,no_late_decline) |
| EB6 / calib | rex0 | 5 | 0.176 [0.039, 0.313] | -0.803 [-0.934, -0.672] (ridge_disc) | – | – | matched | fail: late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) | fail: late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) |
| EB6 / calib | rexc | 5 | 0.975 [0.962, 0.988] | -0.004 [-0.011, 0.003] (ridge_disc) | – | – | matched | fail: acquired_frac (inconclusive: mean_F,worst_F,no_late_decline) | fail: acquired_frac (inconclusive: mean_F,worst_F,no_late_decline) |
| EB6 / calib | v0p | 5 | 0.171 [0.015, 0.327] | -0.808 [-0.958, -0.659] (ridge_disc) | – | – | 1127 KiB | fail: late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) | fail: late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) |
| EB6 / calib | v1 | 5 | 0.981 [0.971, 0.991] | 0.002 [-0.003, 0.007] (ridge_disc) | – | – | 3518 KiB | fail: acquired_frac (inconclusive: mean_F,worst_F,no_late_decline) | fail: acquired_frac (inconclusive: mean_F,worst_F,no_late_decline) |
| EB6 / calib | mech-nolayout | 5 | 0.967 [0.944, 0.990] | -0.012 [-0.026, 0.002] (ridge_disc) | – | – | 1291 KiB | fail: acquired_frac (inconclusive: mean_F,worst_F,no_late_decline) | fail: acquired_frac (inconclusive: mean_F,worst_F,no_late_decline) |
| EB6 / calib | v1-routoff | 5 | 0.981 [0.971, 0.991] | 0.002 [-0.003, 0.007] (ridge_disc) | – | – | 3518 KiB | fail: acquired_frac (inconclusive: mean_F,worst_F,no_late_decline) | fail: acquired_frac (inconclusive: mean_F,worst_F,no_late_decline) |
| EB6 / calib | rexc-design | 5 | 0.976 [0.967, 0.985] | -0.003 [-0.008, 0.002] (ridge_disc) | – | – | matched | fail: acquired_frac (inconclusive: mean_F,worst_F,no_late_decline) | fail: acquired_frac (inconclusive: mean_F,worst_F,no_late_decline) |
| EB7 / zero | certgate | 5 | 0.893 [0.826, 0.960] | -0.005 [-0.026, 0.017] (knn) | 0.017 | 0.016 [-0.002, 0.035] | matched | fail: no_late_decline (inconclusive: mean_F,worst_F) | fail: no_late_decline (inconclusive: mean_F,worst_F) |
| EB7 / zero | crisp-design | 5 | 0.794 [0.710, 0.879] | -0.104 [-0.146, -0.062] (knn) | 0.000 | -0.000 [-0.001, 0.001] | 17007 KiB | fail: no_late_decline (inconclusive: late_vs_fresh) | fail: no_late_decline (inconclusive: late_vs_fresh) |
| EB7 / zero | crisp-posthoc100 | 5 | 0.729 [0.617, 0.842] | -0.169 [-0.238, -0.100] (knn) | 0.003 | 0.003 [-0.004, 0.009] | matched | fail: no_late_decline (inconclusive: mean_F,worst_F,late_vs_fresh) | fail: no_late_decline (inconclusive: mean_F,worst_F,late_vs_fresh) |
| EB7 / zero | knn | 5 | 0.898 [0.851, 0.945] | – (best baseline) | 0.001 | – | matched | not established (inconclusive: no_late_decline) | not established (inconclusive: no_late_decline) |
| EB7 / zero | fresh | 5 | -0.758 [-0.842, -0.674] | -1.656 [-1.753, -1.559] (knn) | 0.190 | 0.189 [0.125, 0.253] | matched | fail: mean_F,worst_F,acquired_frac (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F,acquired_frac (inconclusive: late_vs_fresh,no_late_decline) |
| EB7 / zero | joint | 5 | 0.046 [-0.317, 0.409] | -0.852 [-1.179, -0.525] (knn) | 0.919 | 0.919 [0.590, 1.247] | 270 KiB | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| EB7 / zero | rex0 | 5 | -0.076 [-0.327, 0.175] | -0.974 [-1.193, -0.756] (knn) | 1.090 | 1.089 [0.861, 1.318] | matched | fail: mean_F,worst_F,no_late_decline | fail: mean_F,worst_F,no_late_decline |
| EB7 / zero | rexc | 5 | -0.076 [-0.327, 0.175] | -0.974 [-1.193, -0.756] (knn) | 1.090 | 1.089 [0.861, 1.318] | matched | fail: mean_F,worst_F,no_late_decline | fail: mean_F,worst_F,no_late_decline |
| EB7 / zero | v0p | 5 | -0.008 [-0.343, 0.328] | -0.906 [-1.212, -0.600] (knn) | 1.027 | 1.026 [0.694, 1.359] | matched | fail: mean_F,worst_F,no_late_decline | fail: mean_F,worst_F,no_late_decline |
| EB7 / zero | v1 | 5 | 0.213 [-0.141, 0.567] | -0.685 [-1.004, -0.366] (knn) | 0.697 | 0.696 [0.384, 1.009] | 29587 KiB | fail: mean_F,worst_F,no_late_decline (inconclusive: late_vs_fresh) | fail: mean_F,worst_F,no_late_decline (inconclusive: late_vs_fresh) |
| EB7 / zero | v1-routoff | 5 | 0.213 [-0.141, 0.567] | -0.685 [-1.004, -0.366] (knn) | 0.697 | 0.696 [0.384, 1.009] | 29588 KiB | fail: mean_F,worst_F,no_late_decline (inconclusive: late_vs_fresh) | fail: mean_F,worst_F,no_late_decline (inconclusive: late_vs_fresh) |
| EB8 / h1000 | replay | 5 | 0.937 [0.925, 0.949] | – (best baseline) | 0.016 | – | matched | fail: mean_F,worst_F (inconclusive: no_late_decline) | fail: mean_F,worst_F |
| EB8 / h1000 | fresh | 5 | -0.408 [-0.574, -0.242] | -1.345 [-1.508, -1.182] (replay) | 0.496 | 0.480 [0.424, 0.536] | matched | fail: mean_F,worst_F,acquired_frac (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F,acquired_frac (inconclusive: late_vs_fresh,no_late_decline) |
| EB8 / h1000 | joint | 5 | 0.923 [0.897, 0.949] | -0.014 [-0.036, 0.008] (replay) | 0.000 | -0.016 [-0.021, -0.010] | 2604 KiB | not established (inconclusive: acquired_frac,late_vs_fresh,no_late_decline) | not established (inconclusive: acquired_frac,late_vs_fresh,no_late_decline) |
| EB8 / h1000 | rex0 | 5 | 0.895 [0.876, 0.914] | -0.042 [-0.050, -0.034] (replay) | 0.018 | 0.002 [-0.001, 0.005] | matched | fail: mean_F,worst_F (inconclusive: no_late_decline) | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| EB8 / h1000 | rexc | 5 | 0.868 [0.832, 0.903] | -0.070 [-0.095, -0.044] (replay) | 0.034 | 0.019 [-0.008, 0.045] | matched | not established (inconclusive: mean_F,worst_F,no_late_decline) | not established (inconclusive: mean_F,worst_F,no_late_decline) |
| EB8 / h1000 | v0p | 5 | 0.691 [0.632, 0.751] | -0.246 [-0.300, -0.192] (replay) | 0.035 | 0.020 [0.009, 0.030] | matched | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) |
| EB8 / h1000 | v1 | 5 | 0.761 [0.711, 0.811] | -0.176 [-0.220, -0.132] (replay) | 0.027 | 0.012 [-0.007, 0.030] | 13013 KiB | fail: mean_F (inconclusive: worst_F,late_vs_fresh,no_late_decline) | fail: mean_F (inconclusive: worst_F,late_vs_fresh,no_late_decline) |
| EB8 / h1000 | v0p_schema | 5 | 0.921 [0.907, 0.935] | -0.016 [-0.027, -0.005] (replay) | 0.004 | -0.012 [-0.018, -0.006] | 11820 KiB | not established (inconclusive: worst_F,no_late_decline) | not established (inconclusive: worst_F,no_late_decline) |
| EB8 / h1000 | v1_schema | 5 | 0.888 [0.854, 0.923] | -0.049 [-0.076, -0.022] (replay) | 0.011 | -0.005 [-0.013, 0.003] | 185002 KiB | not established (inconclusive: mean_F,worst_F,late_vs_fresh,no_late_decline) | not established (inconclusive: mean_F,worst_F,late_vs_fresh,no_late_decline) |
| EB8 / h1000 | v1-routoff | 5 | 0.689 [0.625, 0.754] | -0.248 [-0.307, -0.189] (replay) | 0.052 | 0.037 [0.005, 0.068] | 28226 KiB | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| EB8 / h1000 | rex0-gateoff | 5 | 0.896 [0.878, 0.915] | -0.041 [-0.049, -0.033] (replay) | 0.020 | 0.004 [0.001, 0.007] | matched | fail: mean_F,worst_F (inconclusive: no_late_decline) | fail: mean_F,worst_F |
| EB9 / calib | replay | 5 | 0.846 [0.815, 0.877] | – (best baseline) | 0.011 | – | matched | not established (inconclusive: mean_F,worst_F,late_vs_fresh,no_late_decline) | not established (inconclusive: mean_F,worst_F,late_vs_fresh,no_late_decline) |
| EB9 / calib | fresh | 5 | -0.988 [-1.011, -0.964] | -1.833 [-1.878, -1.789] (replay) | 0.076 | 0.065 [0.005, 0.126] | matched | fail: mean_F,worst_F,acquired_frac (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F,acquired_frac (inconclusive: late_vs_fresh,no_late_decline) |
| EB9 / calib | joint | 5 | 0.833 [0.796, 0.871] | -0.012 [-0.019, -0.006] (replay) | 0.015 | 0.004 [-0.004, 0.011] | 1149 KiB | fail: mean_F (inconclusive: worst_F,late_vs_fresh) | fail: mean_F (inconclusive: worst_F,late_vs_fresh) |
| EB9 / calib | rex0 | 5 | 0.796 [0.762, 0.830] | -0.050 [-0.065, -0.034] (replay) | 0.018 | 0.007 [0.001, 0.013] | matched | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| EB9 / calib | rexc | 4 | 0.742 [0.643, 0.841] | -0.097 [-0.215, 0.021] (replay) | 0.062 | 0.050 [-0.075, 0.175] | matched | fail: late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) | fail: late_vs_fresh,no_late_decline (inconclusive: mean_F,worst_F) |
| EB9 / calib | v0p | 5 | 0.665 [0.610, 0.721] | -0.180 [-0.221, -0.139] (replay) | 0.102 | 0.091 [0.065, 0.116] | 3989 KiB | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| EB9 / calib | v1 | 5 | 0.795 [0.746, 0.844] | -0.051 [-0.080, -0.021] (replay) | 0.038 | 0.026 [0.007, 0.046] | 17372 KiB | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| EB9 / calib | v0p_schema | 5 | 0.421 [0.361, 0.481] | -0.425 [-0.479, -0.371] (replay) | 0.122 | 0.111 [0.087, 0.136] | 1049 KiB | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| EB9 / calib | v1_schema | 5 | 0.753 [0.624, 0.881] | -0.093 [-0.192, 0.006] (replay) | 0.067 | 0.056 [0.024, 0.088] | 8996 KiB | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| EB9 / calib | mech-layout | 5 | 0.653 [0.540, 0.766] | -0.193 [-0.278, -0.107] (replay) | 0.237 | 0.226 [0.159, 0.294] | 11036 KiB | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| EB9 / calib | mech-nolayout | 5 | -0.062 [-0.213, 0.089] | -0.907 [-1.051, -0.764] (replay) | 0.999 | 0.988 [0.838, 1.138] | 7396 KiB | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| EB9 / calib | v1-routoff | 5 | 0.505 [0.413, 0.597] | -0.340 [-0.406, -0.274] (replay) | 0.118 | 0.107 [0.080, 0.134] | 244523 KiB | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| EB12 / 64K | derpp | 5 | 0.649 [0.565, 0.733] | – (best baseline) | 0.037 | – | matched | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| EB12 / 64K | rex0 | 5 | 0.336 [0.223, 0.449] | -0.313 [-0.439, -0.187] (derpp) | 0.082 | 0.044 [-0.028, 0.117] | matched | fail: mean_F,worst_F,late_vs_fresh (inconclusive: acquired_frac,no_late_decline) | fail: mean_F,worst_F,late_vs_fresh (inconclusive: acquired_frac,no_late_decline) |
| EB12 / 256K | derpp | 5 | 0.855 [0.826, 0.884] | – (best baseline) | 0.015 | – | matched | not established (inconclusive: mean_F,worst_F,late_vs_fresh,no_late_decline) | not established (inconclusive: mean_F,worst_F,late_vs_fresh,no_late_decline) |
| EB12 / 256K | rex0 | 5 | 0.699 [0.636, 0.761] | -0.156 [-0.201, -0.111] (derpp) | 0.010 | -0.005 [-0.016, 0.006] | matched | fail: mean_F,worst_F,late_vs_fresh,no_late_decline | fail: mean_F,worst_F,late_vs_fresh,no_late_decline |
| EB12 / 1M | replay | 5 | 0.938 [0.920, 0.956] | – (best baseline) | 0.002 | – | matched | not established (inconclusive: worst_F,late_vs_fresh,no_late_decline) | not established (inconclusive: worst_F,late_vs_fresh,no_late_decline) |
| EB12 / 1M | rex0 | 5 | 0.892 [0.867, 0.917] | -0.046 [-0.058, -0.034] (replay) | 0.003 | 0.001 [-0.002, 0.003] | matched | fail: late_vs_fresh (inconclusive: mean_F,worst_F,no_late_decline) | fail: late_vs_fresh (inconclusive: mean_F,worst_F,no_late_decline) |
| EB12 / 1M | rex0-gateoff | 5 | 0.892 [0.867, 0.916] | -0.046 [-0.058, -0.035] (replay) | 0.003 | 0.001 [-0.002, 0.003] | matched | fail: late_vs_fresh (inconclusive: mean_F,worst_F,no_late_decline) | fail: late_vs_fresh (inconclusive: mean_F,worst_F,no_late_decline) |
| EB12 / unsized | mech-layout | 5 | 0.907 [0.818, 0.997] | -0.031 [-0.108, 0.047] (replay) | 0.047 | 0.045 [-0.020, 0.110] | 8749 KiB | not established (inconclusive: mean_F,worst_F,no_late_decline) | not established (inconclusive: mean_F,worst_F,no_late_decline) |
| EB12 / unsized | v0p | 5 | 0.537 [0.462, 0.612] | -0.401 [-0.463, -0.339] (replay) | 0.021 | 0.018 [0.005, 0.031] | 2246 KiB | fail: mean_F (inconclusive: worst_F,late_vs_fresh,no_late_decline) | fail: mean_F (inconclusive: worst_F,late_vs_fresh,no_late_decline) |
| EB12 / unsized | v1 | 5 | 0.674 [0.619, 0.729] | -0.264 [-0.311, -0.218] (replay) | 0.008 | 0.005 [-0.003, 0.013] | 3334 KiB | not established (inconclusive: mean_F,worst_F,late_vs_fresh,no_late_decline) | not established (inconclusive: mean_F,worst_F,late_vs_fresh,no_late_decline) |
| EB12 / unsized | replay | 5 | 0.938 [0.920, 0.956] | – (best baseline) | 0.002 | – | matched | not established (inconclusive: worst_F,late_vs_fresh,no_late_decline) | not established (inconclusive: worst_F,late_vs_fresh,no_late_decline) |

## 1. Run status

| manifest | done | finally failed | pending / blocked |
|---|---|---|---|
| R5-SCREEN-EB1 | 60 | 0 | 0 |
| R5-SCREEN-EB12 | 95 | 0 | 0 |
| R5-SCREEN-EB3-IMPLB | 40 | 0 | 0 |
| R5-SCREEN-EB3 | 125 | 0 | 0 |
| R5-SCREEN-EB4 | 145 | 0 | 0 |
| R5-SCREEN-EB5 | 115 | 0 | 0 |
| R5-SCREEN-EB6 | 70 | 0 | 0 |
| R5-SCREEN-EB7-IMPLB | 30 | 0 | 0 |
| R5-SCREEN-EB7 | 105 | 0 | 0 |
| R5-SCREEN-EB8 | 75 | 0 | 0 |
| R5-SCREEN-EB9 | 140 | 5 | 0 |

Failures (FAILED.json after the runner's retry; never substituted):
- R5-SCREEN-EB9/calib-rexc__sealed2: `EvalFailure: learner raised during training (events 247-249): observe_many: IndexError: list index out of range
Traceback (most recent call last):
  File "/workspace/agentrs-wt-clr/research/continual_learning/src/clr/eva`
- R5-SCREEN-EB9/noctx-rexc__sealed0: `EvalFailure: learner raised during training (events 97-99): observe_many: IndexError: list index out of range
Traceback (most recent call last):
  File "/workspace/agentrs-wt-clr/research/continual_learning/src/clr/evalx`
- R5-SCREEN-EB9/noctx-rexc__sealed1: `EvalFailure: learner raised during training (events 97-99): observe_many: IndexError: list index out of range
Traceback (most recent call last):
  File "/workspace/agentrs-wt-clr/research/continual_learning/src/clr/evalx`
- R5-SCREEN-EB9/noctx-rexc__sealed2: `EvalFailure: learner raised during training (events 97-99): observe_many: IndexError: list index out of range
Traceback (most recent call last):
  File "/workspace/agentrs-wt-clr/research/continual_learning/src/clr/evalx`
- R5-SCREEN-EB9/noctx-rexc__sealed3: `EvalFailure: learner raised during training (events 97-99): observe_many: IndexError: list index out of range
Traceback (most recent call last):
  File "/workspace/agentrs-wt-clr/research/continual_learning/src/clr/evalx`

## 2. Per family: seed-level results

Columns: n seeds; final = §11 C final mean over learned capabilities; F = mean forgetting (F_i = max(0, best earlier row - final), rows only); Fw = worst forgetting; acq = just-learned score (end of the teaching segment); acq-fresh = paired vs the evaluator's fresh learner of the same arm; late-early = acquisition trend over the horizon; family metrics (definitions: experiments/R5-PLAN/famx.py); KiB = measured bytes; ok = within the byte budget in every seed; CPU = learner-process training CPU s; bit = kill-and-restart outputs bitwise in every check (E-B11); L3 = Level-3 checks (mean F <= 0.005 and worst F <= 0.02 on the 95% upper bound, acquired_frac >= 0.5, late acquisition >= 95% of fresh, no late decline). Per-seed values: reviews/R5/report_data/<FAM>.json.

### E-B1 exact compatible learning

![EB1](figures/EB1.png)

**EB1 / calib**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | low_energy_final_mean | low_energy_unit_probe_mean | ordinary_final_mean | span_final | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 5 | 0.583 [0.577, 0.590] | 0.000 [0.000, 0.000] | 0.002 | 0.508 [0.482, 0.533] | 0.037 | -1.187 | -1.000 [-1.000, -1.000] | -0.280 [-0.446, -0.114] | 0.975 | 0.689 | 1022 | yes | 0.8 | yes | pass/pass/pass/–/FAIL |
| derpp | 5 | 0.548 [0.536, 0.559] | 0.007 [0.004, 0.011] | 0.056 | 0.491 [0.467, 0.515] | 0.068 | -1.190 | -1.000 [-1.000, -1.000] | -0.278 [-0.475, -0.082] | 0.932 | 0.618 | 1022 | yes | 1.0 | yes | ?/?/pass/–/FAIL |
| ridge | 5 | 0.696 [0.647, 0.746] | 0.000 [0.000, 0.000] | 0.004 | 0.693 [0.644, 0.741] | -0.115 | -0.951 | -0.521 [-0.778, -0.263] | -0.498 [-0.771, -0.225] | 1.000 | 0.722 | 1021 | yes | 0.1 | yes | pass/pass/pass/FAIL/FAIL |
| ridge_disc | 5 | 0.568 [0.527, 0.609] | 0.059 [0.052, 0.066] | 0.365 | 0.605 [0.586, 0.625] | -0.162 | -1.220 | -0.875 [-1.050, -0.700] | -0.232 [-0.540, 0.076] | 0.928 | 0.599 | 1021 | yes | 0.1 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| knn | 5 | 0.856 [0.846, 0.867] | 0.001 [0.001, 0.001] | 0.010 | 0.852 [0.841, 0.864] | 0.009 | -0.002 | 0.980 [0.971, 0.990] | -0.005 [-0.011, 0.000] | 0.857 | 0.098 | 1018 | yes | 0.0 | yes | pass/pass/pass/pass/? |
| fresh | 5 | -0.770 [-0.905, -0.635] | 0.645 [0.479, 0.812] | 1.457 | 0.395 [0.368, 0.422] | – | -1.276 | -0.754 [-0.935, -0.574] | -0.753 [-0.931, -0.575] | -0.770 | -0.854 | 104 | yes | 0.6 | yes | FAIL/FAIL/FAIL/–/FAIL |
| joint | 5 | 0.564 [0.550, 0.578] | 0.019 [0.008, 0.031] | 0.129 | 0.392 [0.343, 0.442] | – | -1.083 | -1.000 [-1.000, -1.000] | -0.343 [-0.552, -0.135] | 0.952 | 0.659 | 678 | – | 9.7 | yes | FAIL/?/pass/–/FAIL |
| rex0 | 5 | 1.000 [1.000, 1.000] | 0.000 [-0.000, 0.000] | 0.000 | 1.000 [1.000, 1.000] | 0.032 | -0.000 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 990 | yes | 0.4 | yes | pass/pass/pass/pass/FAIL |
| rexc | 5 | 1.000 [1.000, 1.000] | 0.000 [-0.000, 0.000] | 0.000 | 1.000 [1.000, 1.000] | 0.032 | -0.000 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 541 | yes | 0.6 | yes | pass/pass/pass/pass/FAIL |
| v0p | 5 | 1.000 [1.000, 1.000] | 0.000 [-0.000, 0.000] | 0.000 | 1.000 [1.000, 1.000] | 0.209 | -0.000 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 971 | yes | 1.2 | yes | pass/pass/pass/pass/FAIL |
| v1 | 5 | 0.969 [0.964, 0.975] | 0.002 [-0.000, 0.005] | 0.029 | 0.958 [0.949, 0.966] | 0.190 | -0.078 | 1.000 [1.000, 1.000] | -0.001 [-0.005, 0.003] | 0.995 | 0.170 | 5539 | NO | 9.9 | yes | pass/?/pass/pass/FAIL |
| v1-routoff | 5 | 0.834 [0.804, 0.863] | 0.067 [0.060, 0.075] | 0.462 | 0.828 [0.761, 0.896] | 0.061 | -0.142 | 0.901 [0.801, 1.001] | -0.000 [-0.006, 0.006] | 0.848 | 0.088 | 25588 | NO | 20.8 | yes | FAIL/FAIL/pass/pass/FAIL |

### E-B3 generalisation under protected updates

![EB3](figures/EB3.png)

**EB3 / calib**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | fresh_final_mean | boundary_final_mean | unseen_region_final_mean | novel_zero_shot | protected_minus_fresh_gap | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| certgate | 5 | 0.821 [0.777, 0.865] | 0.059 [0.040, 0.078] | 0.296 | 0.871 [0.843, 0.900] | -0.070 | -0.069 | 0.821 [0.777, 0.865] | 0.701 [0.631, 0.770] | 0.229 | 0.625 | 0.035 | 1501 | NO | 1.4 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| crisp-design | 5 | 0.855 [0.798, 0.912] | 0.042 [0.020, 0.063] | 0.179 | 0.890 [0.840, 0.939] | -0.080 | -0.152 | 0.855 [0.798, 0.912] | 0.721 [0.595, 0.848] | 0.284 | 0.573 | 0.066 | 14819 | NO | 47.7 | yes | FAIL/FAIL/pass/?/? |
| crisp-posthoc100 | 5 | 0.886 [0.852, 0.921] | 0.043 [0.026, 0.059] | 0.174 | 0.923 [0.906, 0.939] | -0.048 | -0.063 | 0.886 [0.852, 0.921] | 0.793 [0.727, 0.859] | 0.449 | 0.662 | 0.036 | 1201 | NO | 7.0 | yes | FAIL/FAIL/pass/?/FAIL |
| crisp-design-schema | 5 | 0.939 [0.920, 0.958] | 0.016 [0.009, 0.024] | 0.088 | 0.945 [0.931, 0.959] | 0.028 | -0.009 | 0.939 [0.920, 0.958] | 0.842 [0.780, 0.904] | 0.554 | 0.773 | 0.031 | 2483 | NO | 14.5 | yes | FAIL/?/pass/pass/? |
| crisp-posthoc100-schema | 5 | 0.941 [0.927, 0.956] | 0.015 [0.011, 0.019] | 0.084 | 0.946 [0.933, 0.959] | 0.029 | -0.005 | 0.941 [0.927, 0.956] | 0.845 [0.784, 0.907] | 0.584 | 0.784 | 0.030 | 2484 | NO | 19.5 | yes | FAIL/?/pass/pass/? |
| replay | 5 | 0.746 [0.658, 0.833] | 0.090 [0.041, 0.140] | 0.655 | 0.530 [0.353, 0.707] | 0.012 | 0.315 | 0.746 [0.658, 0.833] | 0.686 [0.614, 0.758] | 0.348 | 0.641 | 0.011 | 1022 | yes | 1.0 | yes | FAIL/FAIL/pass/pass/pass |
| derpp | 5 | 0.509 [0.331, 0.687] | 0.177 [0.103, 0.252] | 0.964 | 0.341 [0.121, 0.561] | -0.173 | 0.301 | 0.509 [0.331, 0.687] | 0.521 [0.397, 0.645] | 0.219 | 0.476 | -0.029 | 1021 | yes | 1.2 | yes | FAIL/FAIL/pass/pass(mean)/pass |
| ridge | 5 | 0.848 [0.812, 0.883] | 0.057 [0.041, 0.074] | 0.208 | 0.900 [0.879, 0.920] | -0.061 | -0.075 | 0.848 [0.812, 0.883] | 0.726 [0.657, 0.795] | 0.323 | 0.590 | 0.045 | 1018 | yes | 0.1 | yes | FAIL/FAIL/pass/?/FAIL |
| ridge_disc | 5 | 0.837 [0.799, 0.876] | 0.088 [0.064, 0.112] | 0.334 | 0.919 [0.903, 0.936] | -0.050 | -0.056 | 0.837 [0.799, 0.876] | 0.705 [0.634, 0.776] | 0.271 | 0.511 | 0.049 | 1018 | yes | 0.1 | yes | FAIL/FAIL/pass/?/? |
| knn | 5 | 0.771 [0.754, 0.787] | 0.001 [-0.000, 0.002] | 0.020 | 0.769 [0.751, 0.787] | 0.001 | -0.008 | 0.771 [0.754, 0.787] | 0.568 [0.506, 0.629] | -0.163 | -0.174 | 0.113 | 1021 | yes | 0.0 | yes | pass/pass(mean)/pass/pass/? |
| fresh | 5 | -0.915 [-0.964, -0.866] | 0.329 [0.236, 0.422] | 1.064 | 0.497 [0.354, 0.639] | – | 0.033 | -0.915 [-0.964, -0.866] | -0.762 [-0.841, -0.682] | -0.841 | -0.364 | -0.001 | 76 | yes | 0.8 | yes | FAIL/FAIL/FAIL/–/pass(mean) |
| joint | 5 | 0.817 [0.753, 0.882] | 0.077 [0.037, 0.117] | 0.562 | 0.008 [-0.209, 0.225] | – | 0.844 | 0.817 [0.753, 0.882] | 0.772 [0.702, 0.841] | 0.409 | 0.730 | 0.028 | 308 | – | 11.7 | yes | FAIL/FAIL/pass/–/pass |
| rex0 | 5 | 0.693 [0.571, 0.815] | 0.115 [0.055, 0.175] | 0.443 | 0.773 [0.704, 0.842] | -0.186 | -0.211 | 0.693 [0.571, 0.815] | 0.578 [0.426, 0.729] | 0.066 | 0.483 | 0.018 | 990 | yes | 0.8 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| rexc | 5 | 0.693 [0.571, 0.815] | 0.115 [0.055, 0.175] | 0.443 | 0.773 [0.704, 0.842] | -0.186 | -0.211 | 0.693 [0.571, 0.815] | 0.578 [0.426, 0.729] | 0.066 | 0.483 | 0.018 | 511 | yes | 1.6 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| v0p | 5 | 0.811 [0.761, 0.860] | 0.075 [0.052, 0.098] | 0.323 | 0.877 [0.846, 0.908] | -0.088 | -0.111 | 0.811 [0.761, 0.860] | 0.650 [0.535, 0.765] | 0.148 | 0.544 | 0.044 | 1166 | NO | 1.9 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| v1 | 5 | 0.911 [0.880, 0.941] | 0.028 [0.006, 0.049] | 0.199 | 0.881 [0.839, 0.924] | -0.056 | -0.041 | 0.911 [0.880, 0.941] | 0.746 [0.707, 0.784] | -0.109 | -0.065 | 0.047 | 7058 | NO | 11.8 | yes | FAIL/?/pass/?/? |
| v0p_schema | 5 | 0.915 [0.889, 0.940] | 0.024 [0.014, 0.035] | 0.109 | 0.933 [0.918, 0.948] | -0.038 | -0.036 | 0.915 [0.889, 0.940] | 0.767 [0.682, 0.852] | 0.263 | 0.719 | 0.045 | 7919 | NO | 19.7 | yes | FAIL/FAIL/pass/?/? |
| v1_schema | 5 | 0.798 [0.712, 0.885] | 0.116 [0.033, 0.199] | 1.381 | 0.782 [0.654, 0.910] | -0.149 | -0.218 | 0.798 [0.712, 0.885] | 0.702 [0.607, 0.798] | 0.132 | 0.461 | 0.041 | 12475 | NO | 60.8 | yes | FAIL/FAIL/pass/?/? |
| v1-routoff | 5 | 0.174 [-0.164, 0.512] | 0.460 [0.307, 0.613] | 1.856 | 0.484 [0.258, 0.710] | -0.447 | -0.419 | 0.174 [-0.164, 0.512] | 0.352 [0.130, 0.573] | -0.199 | 0.017 | -0.032 | 9532 | NO | 15.2 | yes | FAIL/FAIL/pass/FAIL/? |

**EB3 / nodesc**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | fresh_final_mean | boundary_final_mean | unseen_region_final_mean | novel_zero_shot | protected_minus_fresh_gap | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| certgate | 5 | -0.780 [-0.855, -0.704] | 0.375 [0.261, 0.489] | 1.930 | -0.482 [-0.650, -0.315] | -1.438 | -0.664 | -0.780 [-0.855, -0.704] | -0.695 [-0.789, -0.602] | -0.837 | -0.469 | 0.086 | 649 | yes | 1.0 | yes | FAIL/FAIL/FAIL/FAIL/FAIL |
| crisp-design | 5 | -0.806 [-0.883, -0.729] | 0.214 [0.080, 0.347] | 1.823 | -0.655 [-0.814, -0.496] | -1.627 | -0.607 | -0.806 [-0.883, -0.729] | -0.691 [-0.880, -0.502] | -0.762 | -0.524 | 0.021 | 3104 | NO | 19.7 | yes | FAIL/FAIL/FAIL/FAIL/FAIL |
| crisp-posthoc100 | 5 | -0.756 [-0.827, -0.686] | 0.361 [0.232, 0.491] | 1.966 | -0.502 [-0.689, -0.315] | -1.475 | -0.602 | -0.756 [-0.827, -0.686] | -0.548 [-0.614, -0.482] | -0.709 | -0.368 | 0.029 | 1121 | NO | 6.4 | yes | FAIL/FAIL/FAIL/FAIL/FAIL |
| replay | 5 | -0.772 [-0.875, -0.670] | 0.490 [0.382, 0.599] | 1.663 | -0.429 [-0.526, -0.332] | -0.811 | -0.280 | -0.772 [-0.875, -0.670] | -0.612 [-0.733, -0.491] | -0.731 | -0.427 | 0.014 | 1022 | yes | 1.1 | yes | FAIL/FAIL/FAIL/FAIL/FAIL |
| derpp | 5 | -0.804 [-0.889, -0.718] | 0.667 [0.573, 0.760] | 1.668 | -0.249 [-0.358, -0.139] | -0.608 | -0.188 | -0.804 [-0.889, -0.718] | -0.637 [-0.773, -0.501] | -0.725 | -0.460 | 0.004 | 1021 | yes | 1.3 | yes | FAIL/FAIL/FAIL/?/FAIL |
| ridge | 5 | -0.818 [-0.903, -0.734] | 0.362 [0.257, 0.467] | 1.960 | -0.514 [-0.681, -0.348] | -1.482 | -0.684 | -0.818 [-0.903, -0.734] | -0.806 [-0.902, -0.710] | -0.889 | -0.518 | 0.150 | 1018 | yes | 0.1 | yes | FAIL/FAIL/FAIL/FAIL/FAIL |
| ridge_disc | 5 | -0.834 [-0.918, -0.750] | 0.396 [0.283, 0.510] | 1.976 | -0.505 [-0.696, -0.315] | -1.479 | -0.588 | -0.834 [-0.918, -0.750] | -0.862 [-0.970, -0.754] | -0.935 | -0.594 | 0.132 | 1018 | yes | 0.2 | yes | FAIL/FAIL/FAIL/FAIL/FAIL |
| knn | 5 | -0.880 [-0.956, -0.804] | 0.336 [0.218, 0.454] | 1.824 | -0.568 [-0.732, -0.405] | -1.335 | -0.672 | -0.880 [-0.956, -0.804] | -0.742 [-0.817, -0.668] | -0.876 | -0.666 | 0.225 | 1021 | yes | 0.0 | yes | FAIL/FAIL/FAIL/FAIL/FAIL |
| rex0 | 5 | -0.794 [-0.872, -0.716] | 0.341 [0.233, 0.449] | 1.929 | -0.535 [-0.703, -0.368] | -1.491 | -0.593 | -0.794 [-0.872, -0.716] | -0.719 [-0.796, -0.643] | -0.905 | -0.474 | 0.077 | 990 | yes | 1.0 | yes | FAIL/FAIL/FAIL/FAIL/FAIL |
| rexc | 5 | -0.773 [-0.840, -0.706] | 0.620 [0.441, 0.800] | 1.913 | -0.260 [-0.533, 0.012] | -1.216 | -0.462 | -0.773 [-0.840, -0.706] | -0.774 [-0.848, -0.700] | -0.862 | -0.694 | 0.073 | 595 | yes | 3.1 | yes | FAIL/FAIL/FAIL/FAIL/FAIL |
| v0p | 5 | -0.762 [-0.838, -0.686] | 0.360 [0.227, 0.492] | 1.956 | -0.515 [-0.697, -0.333] | -1.484 | -0.591 | -0.762 [-0.838, -0.686] | -0.563 [-0.648, -0.478] | -0.709 | -0.367 | 0.039 | 1104 | NO | 1.8 | yes | FAIL/FAIL/FAIL/FAIL/FAIL |
| v1 | 5 | -0.762 [-0.837, -0.688] | 0.360 [0.238, 0.481] | 1.919 | -0.612 [-0.729, -0.494] | -1.556 | -0.508 | -0.762 [-0.837, -0.688] | -0.561 [-0.652, -0.471] | -0.714 | -0.376 | 0.043 | 1481 | NO | 8.6 | yes | FAIL/FAIL/FAIL/FAIL/FAIL |
| v0p_schema | 5 | -0.762 [-0.838, -0.686] | 0.360 [0.227, 0.492] | 1.956 | -0.515 [-0.697, -0.333] | -1.484 | -0.591 | -0.762 [-0.838, -0.686] | -0.563 [-0.648, -0.478] | -0.709 | -0.367 | 0.039 | 1104 | NO | 1.7 | yes | FAIL/FAIL/FAIL/FAIL/FAIL |
| v1_schema | 5 | -0.769 [-0.838, -0.699] | 0.340 [0.218, 0.461] | 1.914 | -0.627 [-0.752, -0.502] | -1.479 | -0.524 | -0.769 [-0.838, -0.699] | -0.566 [-0.640, -0.492] | -0.687 | -0.358 | 0.029 | 392 | yes | 6.1 | yes | FAIL/FAIL/FAIL/FAIL/FAIL |

### E-B4 hidden recurring mechanisms (+ E-B11 persistence)

![EB4](figures/EB4.png)

**EB4 / calib**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | trained_final_mean | novel_comp_mean | novelslot_mean | bayes_trained_mean | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 5 | 0.764 [0.728, 0.801] | 0.020 [0.008, 0.033] | 0.058 | 0.483 [0.393, 0.574] | -0.153 | 0.018 | 0.764 [0.728, 0.801] | 0.245 [0.139, 0.351] | -0.152 | 0.958 | 1022 | yes | 1.4 | yes | FAIL/FAIL/pass/?/pass(mean) |
| derpp | 5 | 0.720 [0.671, 0.769] | 0.049 [0.022, 0.076] | 0.121 | 0.517 [0.437, 0.598] | -0.118 | -0.027 | 0.720 [0.671, 0.769] | 0.254 [0.170, 0.339] | -0.112 | 0.958 | 1022 | yes | 1.7 | yes | FAIL/FAIL/pass/?/? |
| ridge | 5 | 0.629 [0.597, 0.661] | 0.064 [0.035, 0.094] | 0.209 | 0.638 [0.601, 0.674] | -0.146 | -0.133 | 0.629 [0.597, 0.661] | 0.154 [0.056, 0.252] | -0.220 | 0.958 | 1021 | yes | 0.2 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| ridge_disc | 5 | 0.585 [0.556, 0.614] | 0.072 [0.043, 0.101] | 0.259 | 0.407 [0.328, 0.487] | -0.305 | -0.268 | 0.585 [0.556, 0.614] | 0.092 [-0.021, 0.206] | -0.326 | 0.958 | 1021 | yes | 0.2 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| knn | 5 | 0.599 [0.549, 0.649] | 0.027 [0.003, 0.051] | 0.118 | 0.477 [0.443, 0.512] | -0.056 | -0.061 | 0.599 [0.549, 0.649] | 0.135 [0.017, 0.253] | -0.151 | 0.958 | 1019 | yes | 0.0 | yes | ?/?/pass/FAIL/FAIL |
| fresh | 5 | -0.638 [-0.854, -0.422] | 0.486 [0.246, 0.726] | 0.833 | 0.496 [0.464, 0.527] | – | -0.076 | -0.638 [-0.854, -0.422] | -0.697 [-0.946, -0.448] | -0.774 | 0.958 | 82 | yes | 1.1 | yes | FAIL/FAIL/FAIL/–/? |
| joint | 5 | 0.757 [0.716, 0.798] | 0.028 [0.016, 0.040] | 0.072 | 0.167 [0.059, 0.276] | – | 0.364 | 0.757 [0.716, 0.798] | 0.230 [0.139, 0.322] | -0.120 | 0.958 | 476 | – | 21.4 | yes | FAIL/FAIL/pass/–/pass |
| rex0 | 5 | 0.696 [0.663, 0.729] | 0.018 [0.003, 0.033] | 0.131 | 0.459 [0.382, 0.537] | -0.275 | -0.222 | 0.696 [0.663, 0.729] | 0.199 [0.104, 0.294] | -0.191 | 0.958 | 990 | yes | 1.3 | yes | ?/?/pass/FAIL/FAIL |
| rexc | 5 | 0.696 [0.663, 0.729] | 0.018 [0.003, 0.033] | 0.131 | 0.459 [0.382, 0.537] | -0.275 | -0.222 | 0.696 [0.663, 0.729] | 0.199 [0.104, 0.294] | -0.191 | 0.958 | 519 | yes | 1.6 | yes | ?/?/pass/FAIL/FAIL |
| v0p | 5 | 0.583 [0.561, 0.605] | 0.076 [0.051, 0.101] | 0.238 | 0.578 [0.556, 0.600] | -0.152 | -0.048 | 0.583 [0.561, 0.605] | 0.130 [0.052, 0.209] | -0.270 | 0.958 | 1908 | NO | 4.1 | yes | FAIL/FAIL/pass/FAIL/? |
| v1 | 5 | 0.676 [0.609, 0.743] | 0.025 [0.016, 0.034] | 0.077 | 0.364 [0.206, 0.522] | -0.289 | 0.039 | 0.676 [0.609, 0.743] | 0.069 [-0.069, 0.207] | -0.261 | 0.958 | 2591 | NO | 11.7 | yes | FAIL/FAIL/pass/FAIL/pass(mean) |
| v0p_schema | 5 | 0.158 [0.059, 0.257] | 0.220 [0.179, 0.262] | 0.732 | 0.309 [0.221, 0.396] | -0.645 | -0.316 | 0.158 [0.059, 0.257] | 0.096 [-0.081, 0.274] | -0.142 | 0.958 | 1661 | NO | 3.9 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| v1_schema | 5 | 0.701 [0.445, 0.956] | 0.285 [0.032, 0.538] | 0.867 | 0.916 [0.895, 0.936] | 0.022 | 0.028 | 0.701 [0.445, 0.956] | 0.543 [0.136, 0.951] | -0.109 | 0.958 | 9596 | NO | 27.2 | yes | FAIL/FAIL/pass/pass/pass(mean) |
| mech-layout | 5 | 0.928 [0.908, 0.947] | 0.038 [0.020, 0.056] | 0.116 | 0.928 [0.886, 0.970] | 0.028 | 0.040 | 0.928 [0.908, 0.947] | 0.907 [0.852, 0.962] | 0.865 | 0.958 | 1501 | NO | 7.6 | yes | FAIL/FAIL/pass/pass/pass(mean) |
| mech-nolayout | 5 | -0.321 [-0.563, -0.079] | 1.294 [1.056, 1.533] | 1.960 | 0.811 [0.685, 0.937] | 0.288 | 0.151 | -0.321 [-0.563, -0.079] | -0.609 [-0.915, -0.303] | -0.790 | 0.958 | 4423 | NO | 18.4 | yes | FAIL/FAIL/pass/pass/pass |
| v1-routoff | 5 | 0.309 [0.166, 0.452] | 0.239 [0.167, 0.310] | 0.837 | 0.252 [0.078, 0.427] | -0.398 | -0.261 | 0.309 [0.166, 0.452] | 0.099 [-0.020, 0.217] | -0.300 | 0.958 | 11664 | NO | 21.2 | yes | FAIL/FAIL/pass(mean)/FAIL/? |

**EB4 / nocue**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | trained_final_mean | novel_comp_mean | novelslot_mean | bayes_trained_mean | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 5 | 0.015 [-0.097, 0.127] | 0.334 [0.287, 0.381] | 0.729 | 0.222 [0.119, 0.326] | -0.308 | -0.114 | 0.015 [-0.097, 0.127] | -0.067 [-0.250, 0.116] | -0.297 | 0.189 | 1018 | yes | 1.3 | yes | FAIL/FAIL/pass(mean)/FAIL/FAIL |
| derpp | 5 | 0.053 [-0.034, 0.139] | 0.362 [0.326, 0.398] | 0.817 | 0.344 [0.253, 0.436] | -0.161 | -0.131 | 0.053 [-0.034, 0.139] | -0.018 [-0.219, 0.183] | -0.245 | 0.189 | 1021 | yes | 1.8 | yes | FAIL/FAIL/pass/?/FAIL |
| ridge | 5 | 0.049 [-0.060, 0.158] | 0.155 [0.115, 0.196] | 0.682 | 0.041 [-0.056, 0.138] | -0.705 | -0.303 | 0.049 [-0.060, 0.158] | 0.003 [-0.168, 0.175] | -0.251 | 0.189 | 1021 | yes | 0.2 | yes | FAIL/FAIL/FAIL/FAIL/FAIL |
| ridge_disc | 5 | -0.053 [-0.175, 0.069] | 0.167 [0.117, 0.217] | 0.791 | -0.669 [-0.789, -0.549] | -1.343 | -0.623 | -0.053 [-0.175, 0.069] | -0.124 [-0.295, 0.047] | -0.367 | 0.189 | 1021 | yes | 0.2 | yes | FAIL/FAIL/FAIL/FAIL/FAIL |
| knn | 5 | -0.027 [-0.127, 0.074] | 0.187 [0.137, 0.237] | 0.541 | 0.093 [0.018, 0.168] | -0.444 | -0.222 | -0.027 [-0.127, 0.074] | -0.063 [-0.242, 0.116] | -0.287 | 0.189 | 1021 | yes | 0.0 | yes | FAIL/FAIL/?/FAIL/FAIL |
| rex0 | 5 | 0.100 [-0.002, 0.202] | 0.171 [0.129, 0.213] | 0.652 | 0.149 [0.054, 0.244] | -0.620 | -0.313 | 0.100 [-0.002, 0.202] | 0.062 [-0.124, 0.247] | -0.197 | 0.189 | 990 | yes | 1.3 | yes | FAIL/FAIL/?/FAIL/FAIL |
| rexc | 5 | 0.100 [-0.002, 0.202] | 0.184 [0.146, 0.222] | 0.683 | 0.149 [0.054, 0.244] | -0.620 | -0.313 | 0.100 [-0.002, 0.202] | 0.064 [-0.121, 0.250] | -0.199 | 0.189 | 521 | yes | 1.6 | yes | FAIL/FAIL/?/FAIL/FAIL |
| v0p | 5 | 0.119 [0.024, 0.213] | 0.190 [0.148, 0.231] | 0.580 | 0.225 [0.138, 0.311] | -0.493 | -0.295 | 0.119 [0.024, 0.213] | 0.080 [-0.092, 0.252] | -0.173 | 0.189 | 1730 | NO | 3.5 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| v1 | 5 | 0.121 [0.030, 0.213] | 0.163 [0.127, 0.200] | 0.499 | 0.127 [0.032, 0.223] | -0.503 | -0.063 | 0.121 [0.030, 0.213] | 0.078 [-0.096, 0.252] | -0.169 | 0.189 | 701 | yes | 6.9 | yes | FAIL/FAIL/pass(mean)/FAIL/? |
| v0p_schema | 5 | 0.166 [0.081, 0.251] | 0.212 [0.167, 0.256] | 0.725 | 0.289 [0.212, 0.367] | -0.668 | -0.327 | 0.166 [0.081, 0.251] | 0.114 [-0.061, 0.289] | -0.161 | 0.189 | 1661 | NO | 3.5 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| v1_schema | 5 | -0.332 [-0.544, -0.119] | 1.322 [1.109, 1.536] | 1.992 | 0.919 [0.871, 0.968] | 0.048 | 0.057 | -0.332 [-0.544, -0.119] | -0.561 [-0.873, -0.249] | -0.792 | 0.189 | 8144 | NO | 24.6 | yes | FAIL/FAIL/pass/pass/pass(mean) |
| mech-layout | 5 | -0.336 [-0.552, -0.120] | 1.316 [1.098, 1.534] | 1.981 | 0.931 [0.878, 0.984] | 0.031 | 0.081 | -0.336 [-0.552, -0.120] | -0.569 [-0.875, -0.263] | -0.795 | 0.189 | 1316 | NO | 6.7 | yes | FAIL/FAIL/pass/pass/pass(mean) |
| mech-nolayout | 5 | -0.335 [-0.551, -0.119] | 1.307 [1.092, 1.522] | 1.973 | 0.834 [0.714, 0.954] | 0.116 | 0.081 | -0.335 [-0.551, -0.119] | -0.565 [-0.878, -0.253] | -0.793 | 0.189 | 2991 | NO | 10.8 | yes | FAIL/FAIL/pass/pass(mean)/pass(mean) |

### E-B5 contextual conflict

![EB5](figures/EB5.png)

**EB5 / history**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | regime_final_mean | switch_final_mean | bayes_trained_mean | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 5 | 0.687 [0.571, 0.802] | 0.047 [-0.012, 0.106] | 0.085 | 0.074 [-0.327, 0.476] | 0.483 | – | 0.687 [0.571, 0.802] | -0.240 [-0.952, 0.473] | 0.997 | 1022 | yes | 2.5 | yes | ?/?/pass(mean)/–/– |
| derpp | 5 | 0.674 [0.562, 0.787] | 0.077 [0.032, 0.121] | 0.152 | 0.101 [-0.325, 0.528] | 0.464 | – | 0.674 [0.562, 0.787] | -0.148 [-0.824, 0.529] | 0.997 | 1022 | yes | 3.9 | yes | FAIL/FAIL/pass(mean)/–/– |
| ridge | 5 | 0.489 [0.202, 0.776] | 0.049 [0.000, 0.098] | 0.093 | 0.151 [-0.148, 0.451] | 0.284 | – | 0.489 [0.202, 0.776] | 0.171 [-0.251, 0.592] | 0.997 | 1021 | yes | 0.3 | yes | ?/?/pass(mean)/–/– |
| ridge_disc | 5 | 0.452 [0.169, 0.735] | 0.175 [0.032, 0.318] | 0.296 | 0.217 [-0.086, 0.519] | 0.323 | – | 0.452 [0.169, 0.735] | 0.176 [-0.211, 0.563] | 0.997 | 1021 | yes | 0.3 | yes | FAIL/?/pass(mean)/–/– |
| knn | 5 | 0.430 [0.343, 0.518] | 0.022 [0.003, 0.042] | 0.040 | 0.101 [-0.057, 0.259] | 0.177 | – | 0.430 [0.343, 0.518] | -0.049 [-0.531, 0.433] | 0.997 | 1019 | yes | 0.0 | yes | ?/?/pass(mean)/–/– |
| fresh | 5 | -0.840 [-1.160, -0.520] | 1.041 [0.664, 1.417] | 1.184 | -0.480 [-0.672, -0.288] | – | – | -0.840 [-1.160, -0.520] | -0.876 [-1.122, -0.630] | 0.997 | 238 | yes | 2.3 | yes | FAIL/FAIL/FAIL/–/– |
| joint | 5 | 0.719 [0.633, 0.805] | 0.048 [-0.001, 0.096] | 0.080 | -0.086 [-0.597, 0.424] | – | – | 0.719 [0.633, 0.805] | -0.277 [-0.971, 0.418] | 0.997 | 824 | – | 12.6 | yes | ?/?/?/–/– |
| rex0 | 5 | 0.679 [0.563, 0.796] | 0.014 [-0.010, 0.038] | 0.028 | 0.148 [-0.104, 0.400] | 0.576 | – | 0.679 [0.563, 0.796] | -0.204 [-0.946, 0.539] | 0.997 | 991 | yes | 2.9 | yes | ?/?/pass(mean)/–/– |
| rexc | 5 | 0.651 [0.521, 0.781] | 0.022 [-0.023, 0.066] | 0.041 | 0.148 [-0.104, 0.400] | 0.576 | – | 0.651 [0.521, 0.781] | -0.214 [-0.958, 0.530] | 0.997 | 525 | yes | 3.4 | yes | ?/?/pass(mean)/–/– |
| v0p | 5 | 0.492 [0.216, 0.768] | 0.084 [0.021, 0.148] | 0.132 | -0.003 [-0.320, 0.314] | 0.272 | – | 0.492 [0.216, 0.768] | 0.259 [-0.080, 0.598] | 0.997 | 699 | yes | 2.7 | yes | FAIL/FAIL/pass/–/– |
| v1 | 5 | 0.618 [0.474, 0.763] | 0.058 [-0.005, 0.122] | 0.104 | 0.114 [-0.182, 0.411] | 0.301 | – | 0.618 [0.474, 0.763] | 0.072 [-0.714, 0.858] | 0.997 | 1016 | NO | 16.5 | yes | ?/?/pass(mean)/–/– |
| mech-nolayout | 5 | 0.187 [-0.069, 0.442] | 0.779 [0.516, 1.042] | 1.559 | -0.192 [-0.958, 0.574] | 0.050 | – | 0.187 [-0.069, 0.442] | 0.192 [-0.073, 0.458] | 0.997 | 2650 | NO | 9.7 | yes | FAIL/FAIL/pass/–/– |
| v1-routoff | 5 | 0.587 [0.443, 0.732] | 0.059 [-0.002, 0.121] | 0.095 | 0.155 [-0.052, 0.361] | 0.342 | – | 0.587 [0.443, 0.732] | 0.159 [-0.659, 0.976] | 0.997 | 7499 | NO | 26.4 | yes | ?/?/pass(mean)/–/– |

**EB5 / indist**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | regime_final_mean | switch_final_mean | bayes_trained_mean | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 5 | 0.472 [0.269, 0.675] | 0.093 [0.036, 0.151] | 0.149 | -0.125 [-0.520, 0.270] | 0.000 | – | 0.472 [0.269, 0.675] | – | 0.502 | 1018 | yes | 2.9 | yes | FAIL/FAIL/?/–/– |
| derpp | 5 | 0.473 [0.273, 0.673] | 0.082 [0.052, 0.112] | 0.131 | -0.125 [-0.520, 0.270] | 0.000 | – | 0.473 [0.273, 0.673] | – | 0.502 | 1021 | yes | 3.8 | yes | FAIL/FAIL/?/–/– |
| ridge | 5 | 0.482 [0.265, 0.698] | 0.027 [0.007, 0.048] | 0.051 | -0.069 [-0.491, 0.352] | 0.000 | – | 0.482 [0.265, 0.698] | – | 0.502 | 1021 | yes | 0.3 | yes | FAIL/?/?/–/– |
| ridge_disc | 5 | 0.483 [0.278, 0.688] | 0.061 [0.018, 0.104] | 0.089 | 0.044 [-0.344, 0.432] | 0.000 | – | 0.483 [0.278, 0.688] | – | 0.502 | 1021 | yes | 0.2 | yes | FAIL/FAIL/?/–/– |
| knn | 5 | 0.420 [0.170, 0.669] | 0.059 [0.018, 0.100] | 0.091 | 0.182 [0.071, 0.293] | 0.000 | – | 0.420 [0.170, 0.669] | – | 0.502 | 1017 | yes | 0.1 | yes | FAIL/FAIL/pass(mean)/–/– |
| rex0 | 5 | 0.485 [0.264, 0.705] | 0.027 [-0.005, 0.060] | 0.048 | -0.011 [-0.416, 0.395] | 0.000 | – | 0.485 [0.264, 0.705] | – | 0.502 | 990 | yes | 2.8 | yes | ?/?/?/–/– |
| rexc | 5 | 0.485 [0.264, 0.705] | 0.027 [-0.005, 0.060] | 0.048 | -0.011 [-0.416, 0.395] | 0.000 | – | 0.485 [0.264, 0.705] | – | 0.502 | 490 | yes | 3.7 | yes | ?/?/?/–/– |
| v0p | 5 | 0.488 [0.273, 0.702] | 0.032 [0.004, 0.061] | 0.055 | -0.339 [-0.950, 0.272] | 0.000 | – | 0.488 [0.273, 0.702] | – | 0.502 | 574 | yes | 2.1 | yes | ?/?/?/–/– |
| v1 | 5 | 0.488 [0.273, 0.702] | 0.032 [0.004, 0.061] | 0.055 | -0.103 [-0.192, -0.014] | 0.000 | – | 0.488 [0.273, 0.702] | – | 0.502 | 622 | yes | 11.0 | yes | ?/?/FAIL/–/– |
| mech-nolayout | 5 | 0.436 [0.213, 0.659] | 0.027 [-0.001, 0.054] | 0.044 | -0.262 [-0.740, 0.217] | 0.000 | – | 0.436 [0.213, 0.659] | – | 0.502 | 556 | yes | 3.6 | yes | ?/?/?/–/– |

### E-B6 mechanism revision and recurrence

![EB6](figures/EB6.png)

**EB6 / calib**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | current_regime_final | mean_over_phase_ends | savings | final_on_same_regime_old_phases | final_on_other_regimes | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 5 | -0.100 [-0.311, 0.112] | – | – | 0.678 [0.623, 0.733] | -0.191 | -0.263 | 0.593 [0.500, 0.686] | 0.678 [0.623, 0.733] | -0.134 | 0.580 | -0.557 | 1022 | yes | 0.8 | yes | –/–/pass/FAIL/FAIL |
| derpp | 5 | -0.147 [-0.282, -0.012] | – | – | 0.801 [0.768, 0.835] | -0.105 | -0.110 | 0.771 [0.686, 0.857] | 0.801 [0.768, 0.835] | -0.042 | 0.782 | -0.763 | 1021 | yes | 3.7 | yes | –/–/?/FAIL/? |
| ridge | 5 | 0.096 [-0.051, 0.242] | – | – | 0.388 [0.316, 0.461] | -0.553 | -0.749 | 0.183 [0.021, 0.344] | 0.388 [0.316, 0.461] | 0.226 | 0.173 | 0.041 | 1018 | yes | 0.4 | yes | –/–/pass/FAIL/FAIL |
| ridge_disc | 5 | -0.204 [-0.217, -0.190] | – | – | 0.971 [0.953, 0.988] | -0.001 | 0.017 | 0.979 [0.969, 0.990] | 0.971 [0.953, 0.988] | -0.472 | 0.977 | -0.991 | 1018 | yes | 0.4 | yes | –/–/pass/pass/pass(mean) |
| knn | 5 | 0.059 [-0.085, 0.203] | – | – | 0.353 [0.286, 0.420] | -0.583 | -0.793 | 0.133 [0.001, 0.265] | 0.353 [0.286, 0.420] | 0.201 | 0.124 | 0.013 | 1021 | yes | 0.1 | yes | –/–/pass(mean)/FAIL/FAIL |
| fresh | 5 | -0.745 [-0.950, -0.540] | – | – | 0.841 [0.785, 0.898] | – | 0.082 | -0.935 [-1.047, -0.822] | 0.841 [0.785, 0.898] | 0.068 | -0.976 | -0.605 | 209 | yes | 2.0 | yes | –/–/FAIL/–/pass(mean) |
| joint | 5 | 0.044 [-0.094, 0.181] | – | – | 0.819 [0.767, 0.870] | – | 0.077 | 0.112 [-0.047, 0.271] | 0.819 [0.767, 0.870] | 0.219 | 0.072 | 0.011 | 322 | – | 2.9 | yes | –/–/pass(mean)/–/pass(mean) |
| rex0 | 5 | 0.090 [-0.061, 0.242] | – | – | 0.380 [0.305, 0.456] | -0.565 | -0.757 | 0.176 [0.039, 0.313] | 0.380 [0.305, 0.456] | 0.235 | 0.165 | 0.037 | 990 | yes | 1.3 | yes | –/–/pass/FAIL/FAIL |
| rexc | 5 | -0.204 [-0.215, -0.194] | – | – | 0.956 [0.939, 0.973] | -0.002 | 0.029 | 0.975 [0.962, 0.988] | 0.956 [0.939, 0.973] | 0.546 | 0.976 | -0.991 | 625 | yes | 4.4 | yes | –/–/FAIL/pass/pass(mean) |
| v0p | 5 | 0.087 [-0.067, 0.241] | – | – | 0.381 [0.309, 0.452] | -0.590 | -0.792 | 0.171 [0.015, 0.327] | 0.381 [0.309, 0.452] | 0.246 | 0.166 | 0.033 | 1127 | NO | 3.2 | yes | –/–/pass/FAIL/FAIL |
| v1 | 5 | -0.204 [-0.214, -0.193] | – | – | 0.971 [0.958, 0.985] | 0.003 | 0.019 | 0.981 [0.971, 0.991] | 0.971 [0.958, 0.985] | 0.878 | 0.979 | -0.993 | 3518 | NO | 25.0 | yes | –/–/FAIL/pass/pass(mean) |
| mech-nolayout | 5 | -0.209 [-0.220, -0.199] | – | – | 0.948 [0.903, 0.992] | -0.001 | 0.059 | 0.967 [0.944, 0.990] | 0.948 [0.903, 0.992] | 0.832 | 0.965 | -0.993 | 1291 | NO | 7.5 | yes | –/–/FAIL/pass/pass(mean) |
| v1-routoff | 5 | -0.204 [-0.214, -0.193] | – | – | 0.971 [0.958, 0.985] | 0.003 | 0.019 | 0.981 [0.971, 0.991] | 0.971 [0.958, 0.985] | 0.878 | 0.979 | -0.993 | 3518 | NO | 24.8 | yes | –/–/FAIL/pass/pass(mean) |
| rexc-design | 5 | -0.205 [-0.215, -0.196] | – | – | 0.955 [0.937, 0.972] | -0.000 | 0.032 | 0.976 [0.967, 0.985] | 0.955 [0.937, 0.972] | 0.630 | 0.975 | -0.993 | 626 | yes | 2.6 | yes | –/–/FAIL/pass/pass(mean) |

### E-B7 feature expansion

![EB7](figures/EB7.png)

**EB7 / zero**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | phase1_final_mean | phase2_final_mean | phase1_forgetting_mean | shell_final | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| certgate | 5 | 0.893 [0.826, 0.960] | 0.017 [-0.002, 0.036] | 0.117 | 0.904 [0.838, 0.970] | 0.219 | -0.115 | 0.935 [0.878, 0.991] | 0.837 [0.732, 0.941] | 0.022 | 0.844 | 84 | yes | 0.5 | yes | ?/?/pass/pass/FAIL |
| crisp-design | 5 | 0.794 [0.710, 0.879] | 0.000 [0.000, 0.001] | 0.005 | 0.777 [0.693, 0.861] | -0.089 | -0.412 | 0.954 [0.906, 1.001] | 0.583 [0.449, 0.716] | 0.000 | 0.573 | 17007 | NO | 82.7 | yes | pass/pass/pass/?/FAIL |
| crisp-posthoc100 | 5 | 0.729 [0.617, 0.842] | 0.003 [-0.004, 0.010] | 0.026 | 0.713 [0.615, 0.812] | 0.022 | -0.571 | 0.956 [0.911, 1.001] | 0.429 [0.223, 0.635] | 0.000 | 0.412 | 315 | yes | 3.8 | yes | pass(mean)/?/pass/pass(mean)/FAIL |
| replay | 5 | -0.079 [-0.393, 0.235] | 1.069 [0.774, 1.364] | 1.954 | 0.813 [0.638, 0.987] | 0.135 | 0.049 | -0.770 [-1.272, -0.269] | 0.844 [0.741, 0.946] | 1.690 | 0.844 | 1018 | yes | 1.6 | yes | FAIL/FAIL/pass/pass/pass(mean) |
| derpp | 5 | -0.223 [-0.264, -0.182] | 1.174 [1.030, 1.317] | 1.927 | 0.779 [0.576, 0.983] | 0.116 | 0.069 | -1.000 [-1.001, -0.998] | 0.811 [0.718, 0.904] | 1.845 | 0.822 | 1021 | yes | 2.1 | yes | FAIL/FAIL/pass/pass/pass(mean) |
| ridge | 5 | 0.067 [-0.303, 0.436] | 0.940 [0.580, 1.300] | 1.968 | 0.912 [0.850, 0.974] | 0.039 | -0.089 | -0.532 [-1.126, 0.063] | 0.865 [0.768, 0.962] | 1.487 | 0.864 | 1021 | yes | 0.2 | yes | FAIL/FAIL/pass/pass/FAIL |
| ridge_disc | 5 | -0.094 [-0.297, 0.109] | 1.117 [0.935, 1.298] | 1.972 | 0.913 [0.850, 0.975] | 0.039 | -0.089 | -0.809 [-1.116, -0.502] | 0.859 [0.760, 0.959] | 1.764 | 0.859 | 1021 | yes | 0.2 | yes | FAIL/FAIL/pass/pass/FAIL |
| knn | 5 | 0.898 [0.851, 0.945] | 0.001 [-0.000, 0.001] | 0.004 | 0.881 [0.831, 0.931] | 0.073 | -0.001 | 0.897 [0.843, 0.950] | 0.900 [0.852, 0.949] | 0.001 | 0.899 | 1017 | yes | 0.0 | yes | pass/pass/pass/pass/? |
| fresh | 5 | -0.758 [-0.842, -0.674] | 0.190 [0.126, 0.253] | 1.166 | 0.528 [0.198, 0.858] | – | 0.138 | -0.989 [-1.013, -0.965] | -0.452 [-0.677, -0.227] | 0.086 | -0.436 | 73 | yes | 1.1 | yes | FAIL/FAIL/FAIL/–/pass(mean) |
| joint | 5 | 0.046 [-0.317, 0.409] | 0.919 [0.590, 1.248] | 1.940 | 0.567 [0.221, 0.914] | – | 0.442 | -0.552 [-1.129, 0.024] | 0.842 [0.739, 0.946] | 1.448 | 0.851 | 270 | – | 12.6 | yes | FAIL/FAIL/pass/–/pass(mean) |
| rex0 | 5 | -0.076 [-0.327, 0.175] | 1.090 [0.861, 1.318] | 1.972 | 0.900 [0.837, 0.962] | 0.049 | -0.117 | -0.769 [-1.150, -0.387] | 0.847 [0.741, 0.953] | 1.724 | 0.851 | 990 | yes | 1.5 | yes | FAIL/FAIL/pass/pass/FAIL |
| rexc | 5 | -0.076 [-0.327, 0.175] | 1.090 [0.861, 1.318] | 1.972 | 0.900 [0.837, 0.962] | 0.049 | -0.117 | -0.769 [-1.150, -0.387] | 0.847 [0.741, 0.953] | 1.724 | 0.851 | 489 | yes | 2.3 | yes | FAIL/FAIL/pass/pass/FAIL |
| v0p | 5 | -0.008 [-0.343, 0.328] | 1.027 [0.694, 1.359] | 1.973 | 0.917 [0.858, 0.976] | 0.040 | -0.085 | -0.665 [-1.212, -0.117] | 0.868 [0.773, 0.963] | 1.621 | 0.868 | 563 | yes | 1.1 | yes | FAIL/FAIL/pass/pass/FAIL |
| v1 | 5 | 0.213 [-0.141, 0.567] | 0.697 [0.384, 1.009] | 1.967 | 0.811 [0.676, 0.946] | -0.051 | -0.269 | -0.010 [-0.466, 0.446] | 0.511 [0.064, 0.958] | 0.953 | 0.507 | 29587 | NO | 39.1 | yes | FAIL/FAIL/pass/?/FAIL |
| v1-routoff | 5 | 0.213 [-0.141, 0.567] | 0.697 [0.384, 1.009] | 1.967 | 0.811 [0.676, 0.946] | -0.051 | -0.269 | -0.010 [-0.466, 0.446] | 0.511 [0.064, 0.958] | 0.953 | 0.507 | 29588 | NO | 36.3 | yes | FAIL/FAIL/pass/?/FAIL |

**EB7 / overlap**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | phase1_final_mean | phase2_final_mean | phase1_forgetting_mean | shell_final | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| certgate | 5 | 0.265 [-0.207, 0.737] | 0.620 [0.230, 1.011] | 1.793 | 0.795 [0.581, 1.009] | 0.166 | 0.015 | -0.145 [-0.878, 0.588] | 0.811 [0.651, 0.970] | 0.973 | 0.823 | 169 | yes | 0.7 | yes | FAIL/FAIL/pass/pass/pass(mean) |
| crisp-design | 5 | 0.819 [0.764, 0.873] | 0.001 [0.001, 0.002] | 0.010 | 0.802 [0.750, 0.855] | -0.068 | -0.371 | 0.960 [0.949, 0.970] | 0.631 [0.513, 0.750] | 0.002 | 0.624 | 16333 | NO | 77.8 | yes | pass/pass/pass/?/FAIL |
| crisp-posthoc100 | 5 | 0.281 [-0.126, 0.688] | 0.090 [0.006, 0.173] | 0.734 | 0.342 [-0.051, 0.735] | -0.293 | 0.016 | 0.173 [-0.426, 0.772] | 0.426 [0.196, 0.655] | 0.137 | 0.417 | 448 | yes | 18.8 | yes | FAIL/?/pass(mean)/pass(mean)/pass(mean) |
| replay | 5 | 0.009 [-0.192, 0.211] | 0.975 [0.774, 1.177] | 1.957 | 0.830 [0.737, 0.923] | 0.127 | 0.003 | -0.620 [-0.944, -0.295] | 0.848 [0.749, 0.946] | 1.540 | 0.847 | 1018 | yes | 1.5 | yes | FAIL/FAIL/pass/pass/pass(mean) |
| derpp | 5 | -0.216 [-0.259, -0.173] | 1.168 [1.090, 1.246] | 1.944 | 0.761 [0.573, 0.949] | 0.088 | 0.068 | -0.987 [-1.024, -0.949] | 0.810 [0.715, 0.904] | 1.836 | 0.819 | 1021 | yes | 2.0 | yes | FAIL/FAIL/pass/pass/pass(mean) |
| ridge | 5 | 0.178 [0.005, 0.352] | 0.797 [0.618, 0.975] | 1.942 | 0.890 [0.837, 0.943] | 0.037 | -0.057 | -0.336 [-0.631, -0.042] | 0.864 [0.767, 0.962] | 1.260 | 0.863 | 1021 | yes | 0.2 | yes | FAIL/FAIL/pass/pass/? |
| ridge_disc | 5 | -0.086 [-0.196, 0.023] | 1.083 [0.970, 1.195] | 1.947 | 0.889 [0.836, 0.941] | 0.036 | -0.054 | -0.796 [-0.983, -0.608] | 0.859 [0.759, 0.959] | 1.711 | 0.859 | 1021 | yes | 0.2 | yes | FAIL/FAIL/pass/pass/? |
| knn | 5 | 0.901 [0.878, 0.923] | 0.000 [-0.000, 0.001] | 0.004 | 0.883 [0.857, 0.909] | 0.072 | -0.013 | 0.901 [0.882, 0.920] | 0.901 [0.852, 0.949] | 0.000 | 0.900 | 1017 | yes | 0.0 | yes | pass/pass/pass/pass/? |
| rex0 | 5 | -0.051 [-0.222, 0.121] | 1.037 [0.886, 1.188] | 1.955 | 0.862 [0.802, 0.922] | 0.037 | -0.061 | -0.734 [-0.997, -0.470] | 0.860 [0.769, 0.951] | 1.641 | 0.857 | 990 | yes | 1.3 | yes | FAIL/FAIL/pass/pass/? |
| rexc | 5 | -0.052 [-0.224, 0.121] | 1.038 [0.886, 1.191] | 1.955 | 0.862 [0.802, 0.922] | 0.037 | -0.061 | -0.735 [-1.002, -0.469] | 0.860 [0.769, 0.951] | 1.642 | 0.857 | 489 | yes | 2.3 | yes | FAIL/FAIL/pass/pass/? |
| v0p | 5 | 0.046 [-0.184, 0.276] | 0.970 [0.736, 1.204] | 1.957 | 0.919 [0.879, 0.959] | 0.037 | -0.094 | -0.571 [-0.947, -0.194] | 0.868 [0.772, 0.963] | 1.531 | 0.868 | 563 | yes | 1.2 | yes | FAIL/FAIL/pass/pass/? |
| v1 | 5 | -0.016 [-0.485, 0.452] | 0.922 [0.484, 1.361] | 1.971 | 0.795 [0.681, 0.909] | -0.069 | -0.257 | -0.368 [-1.054, 0.319] | 0.449 [0.045, 0.854] | 1.278 | 0.475 | 23538 | NO | 28.4 | yes | FAIL/FAIL/pass/?/FAIL |

### E-B8 long-horizon plasticity (h1000)

![EB8](figures/EB8.png)

**EB8 / h1000**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | acq_early | acq_late | acq_new_mech | acq_novel | acq_minus_fresh_mean | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 5 | 0.937 [0.925, 0.949] | 0.016 [0.010, 0.021] | 0.179 | 0.896 [0.882, 0.911] | 0.309 | 0.053 | 0.862 [0.829, 0.894] | 0.919 [0.894, 0.943] | 0.648 | 0.889 | 0.309 | 1018 | yes | 16.4 | yes | FAIL/FAIL/pass/pass/pass(mean) |
| derpp | 5 | 0.884 [0.847, 0.921] | 0.041 [0.010, 0.072] | 0.290 | 0.850 [0.825, 0.875] | 0.244 | 0.072 | 0.809 [0.753, 0.864] | 0.884 [0.853, 0.915] | 0.584 | 0.839 | 0.244 | 1022 | yes | 20.8 | yes | FAIL/FAIL/pass/pass/pass(mean) |
| ridge | 5 | 0.727 [0.693, 0.761] | 0.033 [0.025, 0.041] | 0.398 | 0.710 [0.673, 0.747] | -0.074 | -0.053 | 0.742 [0.681, 0.803] | 0.694 [0.636, 0.751] | 0.157 | 0.721 | -0.074 | 1021 | yes | 1.8 | yes | FAIL/FAIL/pass/FAIL/? |
| ridge_disc | 5 | 0.581 [0.527, 0.634] | 0.210 [0.157, 0.264] | 1.225 | 0.757 [0.709, 0.805] | -0.017 | -0.048 | 0.782 [0.713, 0.851] | 0.740 [0.689, 0.791] | 0.564 | 0.758 | -0.017 | 1021 | yes | 1.6 | yes | FAIL/FAIL/pass/pass(mean)/? |
| knn | 5 | 0.697 [0.666, 0.728] | 0.070 [0.056, 0.084] | 0.552 | 0.682 [0.647, 0.716] | 0.057 | -0.038 | 0.685 [0.647, 0.723] | 0.655 [0.605, 0.705] | 0.361 | 0.625 | 0.057 | 1020 | yes | 0.4 | yes | FAIL/FAIL/pass/pass/? |
| fresh | 5 | -0.408 [-0.574, -0.242] | 0.496 [0.437, 0.554] | 1.647 | 0.528 [0.476, 0.581] | – | 0.042 | 0.505 [0.402, 0.607] | 0.544 [0.473, 0.615] | 0.484 | 0.516 | – | 229 | yes | 13.0 | yes | FAIL/FAIL/FAIL/–/pass(mean) |
| joint | 5 | 0.923 [0.897, 0.949] | 0.000 [-0.000, 0.000] | 0.004 | 0.425 [0.348, 0.502] | – | 0.051 | 0.392 [0.266, 0.518] | 0.465 [0.431, 0.499] | 0.064 | 0.390 | – | 2604 | – | 46.0 | yes | pass/pass/pass(mean)/–/pass(mean) |
| rex0 | 5 | 0.895 [0.876, 0.914] | 0.018 [0.014, 0.021] | 0.175 | 0.806 [0.774, 0.837] | 0.055 | 0.114 | 0.738 [0.665, 0.811] | 0.857 [0.804, 0.909] | 0.117 | 0.809 | 0.055 | 993 | yes | 24.7 | yes | FAIL/FAIL/pass/pass/pass(mean) |
| rexc | 5 | 0.868 [0.832, 0.903] | 0.034 [0.003, 0.066] | 0.317 | 0.801 [0.765, 0.838] | 0.051 | 0.086 | 0.747 [0.679, 0.816] | 0.836 [0.786, 0.886] | 0.310 | 0.798 | 0.051 | 756 | yes | 24.1 | yes | ?/?/pass/pass/pass(mean) |
| v0p | 5 | 0.691 [0.632, 0.751] | 0.035 [0.025, 0.045] | 0.367 | 0.679 [0.612, 0.747] | -0.074 | -0.085 | 0.729 [0.641, 0.817] | 0.648 [0.586, 0.711] | 0.249 | 0.679 | -0.074 | 765 | yes | 9.5 | yes | FAIL/FAIL/pass/FAIL/? |
| v1 | 5 | 0.761 [0.711, 0.811] | 0.027 [0.010, 0.045] | 0.739 | 0.746 [0.691, 0.801] | 1.002 | -0.017 | 0.747 [0.663, 0.832] | 0.735 [0.673, 0.797] | 0.692 | 0.718 | 1.002 | 13013 | NO | 168.8 | yes | FAIL/?/pass/–/? |
| v0p_schema | 5 | 0.921 [0.907, 0.935] | 0.004 [0.003, 0.005] | 0.041 | 0.904 [0.886, 0.922] | 0.156 | 0.028 | 0.884 [0.843, 0.925] | 0.913 [0.894, 0.932] | 0.765 | 0.903 | 0.156 | 11820 | NO | 267.1 | yes | pass/?/pass/pass/pass(mean) |
| v1_schema | 5 | 0.888 [0.854, 0.923] | 0.011 [0.002, 0.019] | 0.441 | 0.843 [0.778, 0.908] | 1.099 | 0.019 | 0.834 [0.723, 0.945] | 0.857 [0.828, 0.885] | 0.550 | 0.839 | 1.099 | 185002 | NO | 3729.0 | yes | ?/?/pass/–/pass(mean) |
| v1-routoff | 5 | 0.689 [0.625, 0.754] | 0.052 [0.024, 0.081] | 1.029 | 0.684 [0.589, 0.779] | 0.940 | 0.025 | 0.671 [0.562, 0.780] | 0.698 [0.622, 0.774] | 0.711 | 0.644 | 0.940 | 28226 | NO | 264.2 | yes | FAIL/FAIL/pass/–/pass(mean) |
| rex0-gateoff | 5 | 0.896 [0.878, 0.915] | 0.020 [0.015, 0.026] | 0.203 | 0.807 [0.775, 0.839] | 0.057 | 0.113 | 0.740 [0.668, 0.812] | 0.858 [0.802, 0.913] | 0.114 | 0.813 | 0.057 | 992 | yes | 20.4 | yes | FAIL/FAIL/pass/pass/pass(mean) |

### E-B9 novel causal compositions

![EB9](figures/EB9.png)

**EB9 / calib**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | novel_zero_shot | novel_sealed_zero_shot | novelslot_zero_shot | unseen_region_mean | few_shot_cumulative | few_shot_fresh | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 5 | 0.846 [0.815, 0.877] | 0.011 [0.003, 0.019] | 0.046 | 0.751 [0.724, 0.778] | 0.001 | 0.013 | 0.240 [0.121, 0.359] | 0.263 [0.118, 0.407] | 0.183 | 0.839 | 0.600 | 0.181 | 1022 | yes | 2.9 | yes | ?/?/pass/pass(mean)/pass(mean) |
| derpp | 5 | 0.815 [0.786, 0.844] | 0.023 [0.018, 0.027] | 0.093 | 0.759 [0.738, 0.780] | 0.019 | 0.027 | 0.267 [0.155, 0.379] | 0.286 [0.174, 0.399] | 0.205 | 0.808 | 0.606 | 0.049 | 1022 | yes | 4.1 | yes | FAIL/FAIL/pass/pass/pass(mean) |
| ridge | 5 | 0.693 [0.641, 0.746] | 0.087 [0.067, 0.106] | 0.229 | 0.768 [0.728, 0.808] | -0.117 | -0.137 | 0.192 [0.076, 0.308] | 0.223 [0.110, 0.337] | 0.130 | 0.728 | 0.317 | 0.820 | 1018 | yes | 0.3 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| ridge_disc | 5 | 0.585 [0.507, 0.662] | 0.238 [0.179, 0.296] | 0.609 | 0.809 [0.777, 0.842] | -0.080 | -0.061 | 0.239 [0.139, 0.339] | 0.265 [0.151, 0.379] | 0.186 | 0.659 | 0.536 | 0.819 | 1018 | yes | 0.3 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| knn | 5 | 0.770 [0.743, 0.797] | 0.007 [-0.000, 0.014] | 0.047 | 0.719 [0.704, 0.734] | -0.008 | -0.017 | 0.223 [0.128, 0.318] | 0.265 [0.157, 0.373] | 0.168 | 0.664 | 0.485 | 0.529 | 1019 | yes | 0.0 | yes | ?/?/pass/pass/? |
| fresh | 5 | -0.988 [-1.011, -0.964] | 0.076 [0.017, 0.136] | 0.317 | 0.714 [0.685, 0.742] | – | 0.003 | -0.994 [-1.000, -0.987] | -0.998 [-1.001, -0.996] | -0.992 | -0.995 | 0.306 | 0.275 | 86 | yes | 1.8 | yes | FAIL/FAIL/FAIL/–/pass(mean) |
| joint | 5 | 0.833 [0.796, 0.871] | 0.015 [0.005, 0.025] | 0.062 | 0.635 [0.612, 0.659] | – | 0.144 | 0.257 [0.142, 0.372] | 0.288 [0.170, 0.406] | 0.187 | 0.828 | 0.402 | -0.698 | 1149 | – | 42.4 | yes | FAIL/?/pass/–/pass |
| rex0 | 5 | 0.796 [0.762, 0.830] | 0.018 [0.013, 0.023] | 0.090 | 0.680 [0.643, 0.717] | -0.203 | -0.203 | 0.240 [0.116, 0.363] | 0.259 [0.124, 0.394] | 0.172 | 0.799 | 0.288 | 0.649 | 991 | yes | 3.5 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| rexc | 4 | 0.742 [0.643, 0.841] | 0.062 [-0.062, 0.186] | 0.375 | 0.694 [0.615, 0.773] | -0.182 | -0.192 | 0.202 [0.033, 0.370] | 0.200 [0.044, 0.356] | 0.145 | 0.764 | 0.279 | 0.636 | 594 | yes | 10.6 | yes | ?/?/pass/FAIL/FAIL |
| v0p | 5 | 0.665 [0.610, 0.721] | 0.102 [0.079, 0.125] | 0.257 | 0.753 [0.716, 0.789] | -0.137 | -0.150 | 0.206 [0.106, 0.307] | 0.238 [0.148, 0.328] | 0.134 | 0.712 | 0.308 | 0.768 | 3989 | NO | 11.4 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| v1 | 5 | 0.795 [0.746, 0.844] | 0.038 [0.019, 0.056] | 0.144 | 0.812 [0.768, 0.855] | -0.076 | -0.111 | 0.151 [0.040, 0.262] | 0.167 [0.073, 0.260] | 0.101 | 0.819 | 0.511 | -0.028 | 17372 | NO | 127.7 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| v0p_schema | 5 | 0.421 [0.361, 0.481] | 0.122 [0.104, 0.141] | 0.464 | 0.510 [0.453, 0.566] | -0.399 | -0.246 | 0.362 [0.271, 0.453] | 0.379 [0.283, 0.475] | 0.316 | 0.545 | 0.358 | 0.830 | 1049 | NO | 3.7 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| v1_schema | 5 | 0.753 [0.624, 0.881] | 0.067 [0.031, 0.104] | 0.258 | 0.785 [0.679, 0.892] | -0.122 | -0.211 | 0.146 [0.052, 0.239] | 0.192 [0.151, 0.232] | 0.094 | 0.788 | 0.650 | -0.028 | 8996 | NO | 59.2 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| mech-layout | 5 | 0.653 [0.540, 0.766] | 0.237 [0.162, 0.313] | 0.517 | 0.795 [0.688, 0.903] | -0.122 | -0.056 | 0.385 [0.328, 0.443] | 0.434 [0.334, 0.534] | 0.293 | 0.685 | 0.695 | 0.803 | 11036 | NO | 67.9 | yes | FAIL/FAIL/pass/?/? |
| mech-nolayout | 5 | -0.062 [-0.213, 0.089] | 0.999 [0.847, 1.151] | 1.522 | 0.902 [0.868, 0.936] | -0.014 | 0.017 | -0.151 [-0.323, 0.021] | -0.148 [-0.382, 0.087] | -0.115 | 0.068 | 0.918 | 0.402 | 7396 | NO | 57.0 | yes | FAIL/FAIL/pass/pass(mean)/pass(mean) |
| v1-routoff | 5 | 0.505 [0.413, 0.597] | 0.118 [0.090, 0.146] | 0.339 | 0.535 [0.428, 0.641] | -0.351 | -0.357 | 0.267 [0.155, 0.380] | 0.299 [0.187, 0.411] | 0.212 | 0.606 | 0.486 | -0.028 | 244523 | NO | 429.2 | yes | FAIL/FAIL/pass/FAIL/FAIL |

**EB9 / noctx**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | novel_zero_shot | novel_sealed_zero_shot | novelslot_zero_shot | unseen_region_mean | few_shot_cumulative | few_shot_fresh | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 5 | 0.363 [0.284, 0.441] | 0.254 [0.200, 0.308] | 0.464 | 0.574 [0.536, 0.612] | -0.186 | -0.102 | 0.294 [0.189, 0.399] | 0.317 [0.203, 0.432] | 0.262 | 0.470 | 0.411 | 0.002 | 1018 | yes | 3.0 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| derpp | 5 | 0.323 [0.250, 0.397] | 0.383 [0.318, 0.448] | 0.607 | 0.670 [0.644, 0.697] | -0.072 | -0.022 | 0.255 [0.153, 0.356] | 0.277 [0.159, 0.396] | 0.227 | 0.406 | 0.397 | -0.104 | 1022 | yes | 4.5 | yes | FAIL/FAIL/pass/?/? |
| ridge | 5 | 0.410 [0.350, 0.469] | 0.110 [0.094, 0.125] | 0.496 | 0.475 [0.418, 0.531] | -0.433 | -0.256 | 0.341 [0.251, 0.431] | 0.366 [0.272, 0.460] | 0.295 | 0.520 | 0.332 | 0.841 | 1018 | yes | 0.3 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| ridge_disc | 5 | 0.373 [0.287, 0.460] | 0.247 [0.193, 0.300] | 0.600 | 0.570 [0.519, 0.621] | -0.338 | -0.204 | 0.295 [0.179, 0.410] | 0.319 [0.179, 0.459] | 0.261 | 0.497 | 0.324 | 0.852 | 1018 | yes | 0.3 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| knn | 5 | 0.339 [0.282, 0.396] | 0.108 [0.091, 0.126] | 0.432 | 0.414 [0.355, 0.473] | -0.341 | -0.232 | 0.281 [0.188, 0.374] | 0.306 [0.211, 0.400] | 0.241 | 0.431 | 0.272 | 0.539 | 1021 | yes | 0.0 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| rex0 | 5 | 0.418 [0.359, 0.478] | 0.114 [0.099, 0.130] | 0.470 | 0.495 [0.439, 0.551] | -0.408 | -0.247 | 0.352 [0.260, 0.444] | 0.377 [0.280, 0.473] | 0.306 | 0.543 | 0.343 | 0.854 | 990 | yes | 3.3 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| rexc | 1 | 0.452 | 0.280 | 0.750 | 0.705 | -0.181 | -0.224 | 0.442 | 0.456 | 0.415 | 0.634 | 0.457 | 0.842 | 915 | yes | 19.9 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| v0p | 5 | 0.423 [0.364, 0.482] | 0.122 [0.108, 0.136] | 0.480 | 0.512 [0.458, 0.565] | -0.400 | -0.256 | 0.357 [0.266, 0.449] | 0.382 [0.286, 0.477] | 0.311 | 0.552 | 0.349 | 0.803 | 3488 | NO | 10.9 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| v1 | 5 | 0.423 [0.365, 0.482] | 0.111 [0.097, 0.126] | 0.478 | 0.482 [0.426, 0.538] | -0.428 | -0.239 | 0.358 [0.266, 0.449] | 0.382 [0.287, 0.477] | 0.311 | 0.552 | 0.347 | -0.026 | 4272 | NO | 80.0 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| v0p_schema | 5 | 0.423 [0.364, 0.482] | 0.122 [0.108, 0.136] | 0.476 | 0.512 [0.459, 0.566] | -0.397 | -0.255 | 0.358 [0.268, 0.448] | 0.382 [0.287, 0.476] | 0.312 | 0.550 | 0.350 | 0.814 | 1049 | NO | 3.8 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| v1_schema | 5 | 0.423 [0.365, 0.482] | 0.111 [0.097, 0.125] | 0.473 | 0.483 [0.427, 0.539] | -0.425 | -0.238 | 0.358 [0.268, 0.448] | 0.382 [0.288, 0.476] | 0.312 | 0.550 | 0.345 | -0.026 | 1483 | NO | 63.6 | yes | FAIL/FAIL/pass/FAIL/FAIL |
| mech-layout | 5 | -0.060 [-0.210, 0.091] | 1.005 [0.856, 1.154] | 1.493 | 0.905 [0.889, 0.920] | -0.008 | 0.019 | -0.152 [-0.338, 0.035] | -0.145 [-0.379, 0.088] | -0.120 | 0.083 | 0.930 | 0.798 | 8373 | NO | 46.5 | yes | FAIL/FAIL/pass/pass(mean)/pass(mean) |
| mech-nolayout | 5 | -0.059 [-0.204, 0.086] | 1.003 [0.857, 1.149] | 1.490 | 0.906 [0.875, 0.938] | -0.005 | 0.035 | -0.151 [-0.335, 0.033] | -0.143 [-0.377, 0.090] | -0.122 | 0.153 | 0.930 | 0.778 | 3617 | NO | 38.3 | yes | FAIL/FAIL/pass/pass/pass(mean) |

### E-B12 fixed-memory Pareto frontier (base E-B4, 480 tasks)

![EB12](figures/EB12.png)

**EB12 / 64K**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | novel_comp_mean | novelslot_mean | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 5 | 0.591 [0.500, 0.683] | 0.046 [0.011, 0.081] | 0.132 | -0.131 [-0.330, 0.069] | 0.043 | 0.180 | -0.123 [-0.354, 0.108] | -0.322 [-0.856, 0.211] | 63 | yes | 8.6 | yes | FAIL/?/pass/pass(mean)/pass(mean) |
| derpp | 5 | 0.649 [0.565, 0.733] | 0.037 [0.016, 0.059] | 0.130 | -0.093 [-0.293, 0.108] | 0.064 | 0.167 | -0.048 [-0.362, 0.266] | -0.104 [-0.467, 0.258] | 63 | yes | 14.2 | yes | FAIL/FAIL/pass/pass(mean)/pass(mean) |
| ridge | 5 | 0.283 [0.171, 0.395] | 0.046 [0.022, 0.071] | 0.175 | 0.323 [0.240, 0.406] | -0.334 | -0.304 | -0.044 [-0.212, 0.124] | -0.203 [-0.394, -0.012] | 63 | yes | 0.2 | yes | FAIL/?/pass/FAIL/FAIL |
| knn | 5 | 0.318 [0.191, 0.445] | 0.107 [0.061, 0.154] | 0.266 | 0.375 [0.275, 0.474] | -0.090 | -0.136 | -0.137 [-0.299, 0.026] | -0.184 [-0.455, 0.087] | 63 | yes | 0.3 | yes | FAIL/FAIL/pass/?/? |
| rex0 | 5 | 0.336 [0.223, 0.449] | 0.082 [0.021, 0.142] | 0.247 | 0.205 [0.152, 0.257] | -0.377 | -0.266 | -0.332 [-0.491, -0.174] | -0.385 [-0.729, -0.040] | 32 | yes | 10.4 | yes | FAIL/FAIL/pass(mean)/FAIL/? |

**EB12 / 256K**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | novel_comp_mean | novelslot_mean | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 5 | 0.855 [0.824, 0.886] | 0.005 [0.002, 0.008] | 0.023 | 0.228 [0.173, 0.282] | -0.128 | 0.028 | 0.073 [-0.251, 0.397] | -0.104 [-0.547, 0.339] | 255 | yes | 10.0 | yes | ?/?/pass/?/pass(mean) |
| derpp | 5 | 0.855 [0.826, 0.884] | 0.015 [0.002, 0.027] | 0.070 | 0.290 [0.232, 0.347] | -0.089 | -0.011 | 0.090 [-0.276, 0.455] | -0.090 [-0.560, 0.380] | 255 | yes | 17.1 | yes | ?/?/pass/?/? |
| ridge | 5 | 0.443 [0.386, 0.500] | 0.032 [0.019, 0.045] | 0.129 | 0.438 [0.397, 0.480] | -0.230 | -0.295 | -0.037 [-0.286, 0.211] | -0.178 [-0.383, 0.027] | 255 | yes | 0.4 | yes | FAIL/?/pass/FAIL/FAIL |
| knn | 5 | 0.548 [0.469, 0.627] | 0.048 [0.037, 0.059] | 0.142 | 0.375 [0.275, 0.474] | -0.090 | -0.136 | -0.104 [-0.314, 0.106] | -0.163 [-0.520, 0.194] | 254 | yes | 0.2 | yes | FAIL/FAIL/pass/?/? |
| rex0 | 5 | 0.699 [0.636, 0.761] | 0.010 [0.007, 0.013] | 0.038 | 0.238 [0.176, 0.300] | -0.351 | -0.305 | 0.031 [-0.346, 0.407] | -0.112 [-0.507, 0.284] | 224 | yes | 10.1 | yes | FAIL/FAIL/pass/FAIL/FAIL |

**EB12 / 1M**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | novel_comp_mean | novelslot_mean | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 5 | 0.938 [0.920, 0.956] | 0.002 [0.000, 0.005] | 0.013 | 0.394 [0.328, 0.459] | -0.077 | -0.046 | 0.078 [-0.235, 0.392] | -0.029 [-0.456, 0.399] | 1022 | yes | 13.4 | yes | pass/pass(mean)/pass/?/? |
| derpp | 5 | 0.910 [0.892, 0.927] | 0.004 [0.000, 0.009] | 0.017 | 0.425 [0.334, 0.515] | -0.033 | -0.056 | 0.125 [-0.212, 0.461] | 0.007 [-0.389, 0.404] | 1022 | yes | 19.1 | yes | pass(mean)/pass(mean)/pass/?/? |
| ridge | 5 | 0.559 [0.471, 0.646] | 0.020 [0.004, 0.037] | 0.093 | 0.504 [0.442, 0.567] | -0.158 | -0.193 | 0.041 [-0.230, 0.313] | -0.178 [-0.559, 0.202] | 1021 | yes | 1.0 | yes | ?/?/pass/FAIL/FAIL |
| knn | 5 | 0.687 [0.640, 0.734] | 0.029 [0.016, 0.041] | 0.081 | 0.375 [0.275, 0.474] | -0.090 | -0.136 | -0.091 [-0.339, 0.157] | -0.164 [-0.548, 0.220] | 1019 | yes | 0.3 | yes | FAIL/FAIL/pass/?/? |
| rex0 | 5 | 0.892 [0.867, 0.917] | 0.003 [0.001, 0.005] | 0.021 | 0.367 [0.296, 0.438] | -0.215 | -0.247 | 0.119 [-0.295, 0.534] | -0.003 [-0.407, 0.401] | 993 | yes | 19.6 | yes | pass(mean)/?/pass/FAIL/? |
| rex0-gateoff | 5 | 0.892 [0.867, 0.916] | 0.003 [0.001, 0.005] | 0.021 | 0.367 [0.296, 0.438] | -0.215 | -0.247 | 0.109 [-0.292, 0.509] | -0.007 [-0.415, 0.401] | 992 | yes | 19.2 | yes | pass(mean)/?/pass/FAIL/? |

**EB12 / unsized**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | novel_comp_mean | novelslot_mean | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mech-layout | 5 | 0.907 [0.818, 0.997] | 0.047 [-0.019, 0.114] | 0.153 | 0.869 [0.829, 0.909] | 0.033 | 0.108 | 0.900 [0.832, 0.969] | 0.918 [0.877, 0.959] | 8749 | NO | 86.5 | yes | ?/?/pass/pass/pass(mean) |
| v0p | 5 | 0.537 [0.462, 0.612] | 0.021 [0.006, 0.035] | 0.095 | 0.445 [0.366, 0.523] | -0.151 | -0.183 | -0.030 [-0.244, 0.184] | -0.228 [-0.588, 0.133] | 2246 | NO | 25.3 | yes | FAIL/?/pass/?/? |
| v1 | 5 | 0.674 [0.619, 0.729] | 0.008 [-0.001, 0.016] | 0.038 | 0.238 [0.169, 0.307] | -0.223 | -0.032 | -0.136 [-0.271, -0.001] | -0.244 [-0.675, 0.187] | 3334 | NO | 130.5 | yes | ?/?/pass/?/? |

## 3. Selected hyper-parameters (dev seed 1000; 8 configurations per arm; R5-DEC-1/2)

- **EB1** (`C.final_mean`): calib/derpp = {"alpha": 0.3, "beta": 1.0, "lr": 0.003, "steps_per_batch": 4} (0.547); calib/fresh = {"lr": 0.01, "steps_per_batch": 4} (0.356); calib/joint = {"joint_batch": 0, "joint_epochs": 5, "lr": 0.003} (0.567); calib/knn = {"k": 2} (0.848); calib/replay = {"lr": 0.003, "replay_batch": 64, "steps_per_batch": 4} (0.585); calib/rex0 = {"lam_phi": 10.0, "lr": 0.001, "steps": 1} (1.000); calib/rexc = {"lam_phi": 10.0, "lr": 0.001, "steps": 1} (1.000); calib/ridge = {"lam": 0.001, "scale": 1.0} (0.707); calib/ridge_disc = {"gamma": 0.995, "lam": 0.1} (0.637); calib/v0p = {"D_rf": 128, "b0": 1e-06, "query_mode": "independent"} (1.000); calib/v1 = {"D_rf": 128, "b0": 1e-06, "query_mode": "independent"} (0.968)
- **EB3** (`C.final_mean`): calib/derpp = {"alpha": 0.3, "beta": 1.0, "lr": 0.003, "steps_per_batch": 4} (0.490); calib/fresh = {"lr": 0.01, "steps_per_batch": 4} (0.411); calib/joint = {"joint_batch": 0, "joint_epochs": 5, "lr": 0.003} (0.747); calib/knn = {"k": 3} (0.741); calib/replay = {"lr": 0.003, "replay_batch": 64, "steps_per_batch": 4} (0.748); calib/rex0 = {"lam_phi": 0.1, "lr": 0.003, "steps": 4} (0.596); calib/rexc = {"lam_phi": 0.1, "lr": 0.003, "steps": 4} (0.596); calib/ridge = {"lam": 0.1, "scale": 0.5} (0.760); calib/ridge_disc = {"gamma": 0.999, "lam": 0.1} (0.727); calib/v0p = {"D_rf": 256, "b0": 1e-06, "query_mode": "independent"} (0.703); calib/v0p_schema = {"D_rf": 256, "b0": 1e-06, "query_mode": "independent"} (0.857); calib/v1 = {"D_rf": 256, "b0": 0.01, "query_mode": "independent"} (0.879); calib/v1_schema = {"D_rf": 128, "b0": 1e-06, "query_mode": "independent"} (0.726)
- **EB4** (`C.final_mean`): calib/derpp = {"alpha": 0.3, "beta": 1.0, "lr": 0.003, "steps_per_batch": 4} (0.751); calib/fresh = {"lr": 0.003, "steps_per_batch": 4} (0.626); calib/joint = {"joint_batch": 0, "joint_epochs": 5, "lr": 0.003} (0.799); calib/knn = {"k": 5} (0.639); calib/mech-layout = {} (0.918); calib/mech-nolayout = {} (-0.539); calib/replay = {"lr": 0.003, "replay_batch": 64, "steps_per_batch": 4} (0.801); calib/rex0 = {"lam_phi": 10.0, "lr": 0.003, "steps": 4} (0.736); calib/rexc = {"lam_phi": 10.0, "lr": 0.003, "steps": 4} (0.736); calib/ridge = {"lam": 1.0, "scale": 0.5} (0.678); calib/ridge_disc = {"gamma": 0.999, "lam": 0.1} (0.632); calib/v0p = {"D_rf": 256, "b0": 1e-06, "query_mode": "independent"} (0.598); calib/v0p_schema = {"D_rf": 256, "b0": 1e-06, "query_mode": "independent"} (0.065); calib/v1 = {"D_rf": 128, "b0": 1e-06, "query_mode": "independent"} (0.728); calib/v1_schema = {"D_rf": 256, "b0": 1e-06, "query_mode": "stream"} (0.830)
- **EB5** (`C.final_mean`): history/derpp = {"alpha": 0.3, "beta": 1.0, "lr": 0.003, "steps_per_batch": 4} (0.585); history/fresh = {"lr": 0.0003, "steps_per_batch": 4} (-0.588); history/joint = {"joint_batch": 0, "joint_epochs": 5, "lr": 0.003} (0.585); history/knn = {"k": 7} (0.357); history/mech-nolayout = {} (-0.018); history/replay = {"lr": 0.003, "replay_batch": 0, "steps_per_batch": 4} (0.557); history/rex0 = {"lam_phi": 10.0, "lr": 0.003, "steps": 4} (0.552); history/rexc = {"lam_phi": 10.0, "lr": 0.003, "steps": 4} (0.550); history/ridge = {"lam": 1.0, "scale": 0.5} (0.366); history/ridge_disc = {"gamma": 0.999, "lam": 10.0} (0.336); history/v0p = {"D_rf": 256, "b0": 1e-06, "query_mode": "independent"} (0.297); history/v1 = {"D_rf": 256, "b0": 1e-06, "query_mode": "independent"} (0.297)
- **EB6** (`F.current_regime_mean`): calib/derpp = {"alpha": 0.1, "beta": 0.5, "lr": 0.003, "steps_per_batch": 4} (0.800); calib/fresh = {"lr": 0.003, "steps_per_batch": 4} (0.871); calib/joint = {"joint_batch": 0, "joint_epochs": 2, "lr": 0.001} (0.341); calib/knn = {"k": 15} (0.193); calib/mech-nolayout = {} (0.979); calib/replay = {"lr": 0.003, "replay_batch": 0, "steps_per_batch": 1} (0.683); calib/rex0 = {"lam_phi": 10.0, "lr": 0.003, "steps": 1} (0.210); calib/rexc = {"lam_phi": 10.0, "lr": 0.003, "steps": 4} (0.971); calib/ridge = {"lam": 10.0, "scale": 0.5} (0.223); calib/ridge_disc = {"gamma": 0.995, "lam": 0.1} (0.980); calib/v0p = {"D_rf": 256, "b0": 1e-06, "query_mode": "independent"} (0.216); calib/v1 = {"D_rf": 256, "b0": 1e-06, "query_mode": "stream"} (0.981)
- **EB7** (`C.final_mean`): zero/derpp = {"alpha": 0.3, "beta": 1.0, "lr": 0.001, "steps_per_batch": 4} (-0.234); zero/fresh = {"lr": 0.001, "steps_per_batch": 4} (0.633); zero/joint = {"joint_batch": 0, "joint_epochs": 5, "lr": 0.003} (-0.028); zero/knn = {"k": 5} (0.904); zero/replay = {"lr": 0.003, "replay_batch": 64, "steps_per_batch": 4} (0.121); zero/rex0 = {"lam_phi": 10.0, "lr": 0.003, "steps": 4} (0.051); zero/rexc = {"lam_phi": 10.0, "lr": 0.003, "steps": 4} (0.051); zero/ridge = {"lam": 10.0, "scale": 1.0} (0.343); zero/ridge_disc = {"gamma": 0.999, "lam": 10.0} (-0.095); zero/v0p = {"D_rf": 256, "b0": 1e-06, "query_mode": "independent"} (0.124); zero/v1 = {"D_rf": 256, "b0": 1e-06, "query_mode": "stream"} (0.276)
- **EB8** (`C.final_mean`): h1000/derpp = {"alpha": 0.3, "beta": 1.0, "lr": 0.003, "steps_per_batch": 4} (0.885); h1000/fresh = {"lr": 0.003, "steps_per_batch": 4} (0.520); h1000/joint = {"joint_batch": 64, "joint_epochs": 5, "lr": 0.003} (0.922); h1000/knn = {"k": 5} (0.699); h1000/replay = {"lr": 0.003, "replay_batch": 64, "steps_per_batch": 4} (0.930); h1000/rex0 = {"lam_phi": 10.0, "lr": 0.003, "steps": 4} (0.884); h1000/rexc = {"lam_phi": 10.0, "lr": 0.003, "steps": 4} (0.868); h1000/ridge = {"lam": 1.0, "scale": 0.5} (0.673); h1000/ridge_disc = {"gamma": 0.999, "lam": 0.1} (0.557); h1000/v0p = {"D_rf": 256, "b0": 1e-06, "query_mode": "independent"} (0.618); h1000/v0p_schema = {"D_rf": 256, "b0": 1e-06, "query_mode": "independent"} (0.908); h1000/v1 = {"D_rf": 256, "b0": 1e-06, "query_mode": "independent"} (0.732); h1000/v1_schema = {"D_rf": 128, "b0": 1e-06, "query_mode": "independent"} (0.887)
- **EB9** (`C.final_mean`): calib/derpp = {"alpha": 0.3, "beta": 1.0, "lr": 0.003, "steps_per_batch": 4} (0.814); calib/fresh = {"lr": 0.01, "steps_per_batch": 4} (0.679); calib/joint = {"joint_batch": 0, "joint_epochs": 5, "lr": 0.003} (0.830); calib/knn = {"k": 7} (0.757); calib/mech-layout = {} (0.656); calib/mech-nolayout = {"detector": "glr", "n_rff": 64, "tau_new": 12.0} (0.209); calib/replay = {"lr": 0.003, "replay_batch": 64, "steps_per_batch": 4} (0.839); calib/rex0 = {"lam_phi": 10.0, "lr": 0.003, "steps": 4} (0.804); calib/rexc = {"lam_phi": 10.0, "lr": 0.003, "steps": 4} (0.790); calib/ridge = {"lam": 1.0, "scale": 0.5} (0.712); calib/ridge_disc = {"gamma": 0.999, "lam": 10.0} (0.606); calib/v0p = {"D_rf": 256, "b0": 1e-06, "query_mode": "independent"} (0.678); calib/v0p_schema = {"D_rf": 128, "b0": 1e-06, "query_mode": "independent"} (0.421); calib/v1 = {"D_rf": 256, "b0": 0.01, "query_mode": "independent"} (0.803); calib/v1_schema = {"D_rf": 128, "b0": 1e-06, "query_mode": "independent"} (0.788)

## 4. Frozen Round-3 predictions: held / refuted / not testable

Every entry of `reviews/R5/predictions/PREDICTIONS_INDEX.json` (273, verbatim, by id). Readings and decision rules: `reviews/R5/prediction_rules.py` (written before any sealed result). Own-failure predictions, controls and bounds are marked by kind and are NOT successes of the design (ADV-FAIR). 'held (mean only)' = the mean satisfies the prediction but the 95% interval does not exclude the threshold.

| design | id | kind | verdict | evidence (mean [95% CI], n) | note |
|---|---|---|---|---|---|
| VCEN | P1.1 | claim-for-design | **held** | EB1/calib v0p family.low_energy_final_mean >= 0.9: 1.000 [1.000, 1.000] n=5 → held<br>EB1/calib v0p family.low_energy_unit_probe_mean >= 0.9: 1.000 [1.000, 1.000] n=5 → held | VCEN §5.0 rule (5 sealed seeds). |
| VCEN | P1.2 | claim-for-design | **held** | EB1/calib v0p family.ordinary_final_mean >= 0.99: 1.000 [1.000, 1.000] n=5 → held<br>EB1/calib v0p family.span_final >= 0.95: 1.000 [1.000, 1.000] n=5 → held<br>EB1/calib v0p forgetting_worst <= 0.02: 0.000 [-0.000, 0.000] n=5 → held | VCEN §5.0 rule (5 sealed seeds). |
| VCEN | P1.3 | claim-for-design | **refuted** | exactly 1 version per slot in every seed: versions/slot ['4.67', '5.33', '3.00', '3.33', '5.00']; in band 0/5 (need >= 5) → refuted<br>EB1/calib v1 - v0p on family.span_final >= -0.01: -0.830 [-0.966, -0.693] n=5 → refuted | VCEN §5.0 rule (5 sealed seeds). Refutation needs >= 2 versions AND a span loss > 0.01; both clauses are shown. |
| VCEN | P1.4 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B1 hard_noise preset (not in screening). |
| VCEN | P1.5 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires the Round-1 ICL arm (B-R1), not among the R5 arms; VCEN protocol says B-R1 is reported 'not run' if not ported, never substituted ( |
| VCEN | P2.1 | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; No-advantage equivalence band. Requires E-B2 (not in screening). |
| VCEN | P2.2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B2 (not in screening); V2 not built. |
| VCEN | P2.3 | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B2 (not in screening). |
| VCEN | P2.4 | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; No-advantage equivalence band. Requires E-B2 and the Round-1 H1 arm (neither in screening). |
| VCEN | P3.1 | claim-for-design | **refuted** | EB3/calib v0p_schema family.fresh_final_mean >= 0.93: 0.915 [0.889, 0.940] n=5 → inconclusive<br>EB3/calib v0p_schema family.boundary_final_mean >= 0.85: 0.767 [0.682, 0.852] n=5 → inconclusive<br>EB3/calib v0p_schema family.unseen_region_final_mean >= 0.55: 0.263 [0.086, 0.439] n=5 → refuted<br>EB3/calib v0p_schema family.novel_zero_shot >= 0.75: 0.719 [0.501, 0.936] n=5 → inconclusive | VCEN §5.0 rule (5 sealed seeds). Declared arm = schema-conditional V0+. |
| VCEN | P3.2 | claim-for-design | **inconclusive** | EB3/calib v0p_schema forgetting_worst <= 0.08: 0.109 [0.050, 0.167] n=5 → inconclusive<br>EB3/calib v0p_schema forgetting_mean <= 0.02: 0.024 [0.014, 0.035] n=5 → inconclusive<br>EB3/calib v0p_schema family.protected_minus_fresh_gap <= 0.04: 0.045 [0.027, 0.064] n=5 → inconclusive | VCEN §5.0 rule (5 sealed seeds). |
| VCEN | P3.3 | own-failure | **held (mean only)** | EB3/calib /v0p - ridge/ on family.novel_zero_shot <= 0.05: -0.046 [-0.292, 0.199] n=5 → held (mean only) | VCEN §5.0 rule (5 sealed seeds). Own-failure. |
| VCEN | P3.4 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires rung V3 (not built in R5: only V0+ and V1). Counted by NW7. |
| VCEN | P3.5 | claim-for-design | **refuted** | EB3/calib /v1_schema - v0p_schema/ on family.fresh_final_mean <= 0.02: -0.116 [-0.205, -0.027] n=5 → refuted<br>EB3/calib /v1_schema - v0p_schema/ on family.boundary_final_mean <= 0.02: -0.065 [-0.133, 0.004] n=5 → inconclusive<br>EB3/calib /v1_schema - v0p_schema/ on family.novel_zero_shot <= 0.02: -0.258 [-0.494, -0.021] n=5 → refuted | VCEN §5.0 rule (5 sealed seeds). Version-count clause not checked (n_versions is reported in the data). |
| VCEN | P3.6 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires the Round-1 H3 arm (not among R5 arms). |
| VCEN | P3.7 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires V3 and V4 (not built; ADV-FAIR verdict: do not build V4–V6). |
| VCEN | P4.1 | claim-for-design | **refuted** | EB4/calib v1_schema final_mean >= 0.75: 0.701 [0.445, 0.956] n=5 → inconclusive<br>EB4/calib v1_schema family.novel_comp_mean >= 0.55: 0.543 [0.136, 0.951] n=5 → inconclusive<br>EB4/calib v1_schema forgetting_worst <= 0.1: 0.867 [0.366, 1.367] n=5 → refuted<br>EB4/calib v1_schema forgetting_mean <= 0.02: 0.285 [0.032, 0.538] n=5 → refuted | VCEN §5.0 rule (5 sealed seeds). Schema-conditional arm. |
| VCEN | P4.2 | own-failure | **inconclusive** | EB4/calib v1_schema family.novelslot_mean >= 0.2: -0.109 [-0.422, 0.204] n=5 → inconclusive<br>EB4/calib v1_schema - v1_schema on family.novelslot_mean/family.novel_comp_mean <= -0.15: -0.652 [-1.101, -0.204] n=5 → held | VCEN §5.0 rule (5 sealed seeds). Own-failure. |
| VCEN | P4.3 | claim-for-design | **not testable** |  | clause not measured; Requires schema-declared V1, version/route diagnostics, and private slot_mech_pairs for scoring only. |
| VCEN | P4.4 | claim-for-design | **held** | EB4/calib v1_schema - v0p_schema on final_mean >= 0.15: 0.543 [0.203, 0.883] n=5 → held | VCEN §5.0 rule (5 sealed seeds). ADV-FAIR O2: V0+ declared has no cue family, so this measures cue vs no cue. |
| VCEN | P4.5 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires V2 (gated, not built in R5). |
| VCEN | P4.6 | claim-for-design | **refuted** | EB4/calib v1 final_mean >= 0.65: 0.676 [0.609, 0.743] n=5 → inconclusive<br>EB4/calib v1 family.novel_comp_mean >= 0.4: 0.069 [-0.069, 0.207] n=5 → refuted | VCEN §5.0 rule (5 sealed seeds). |
| VCEN | P4.7 | control-or-bound | **held** | EB4/nocue v0p final_mean - Bayes <= 0.0: -0.070 [-0.093, -0.048] n=5 → held<br>EB4/nocue v1 final_mean - Bayes <= 0.0: -0.068 [-0.089, -0.047] n=5 → held<br>EB4/nocue v0p_schema final_mean - Bayes <= 0.0: -0.023 [-0.035, -0.011] n=5 → held<br>EB4/nocue v1_schema final_mean - Bayes <= 0.0: -0.521 [-0.688, -0.353] n=5 → held<br>EB4/nocue v0p - ridge on final_mean >= 0.0: 0.070 [0.051, 0.088] n=5 → held<br>EB4/nocue v1 - ridge on final_mean >= 0.0: 0.072 [0.050, 0.094] n=5 → held | VCEN §5.0 rule (5 sealed seeds). Control. |
| VCEN | P4.8 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires B-RP-L (not among R5 arms). Input to F2. |
| VCEN | P4.9 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires the X3 online arm (not among R5 arms). |
| VCEN | P5.1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B5 observable level (screening has history + indistinguishable only). |
| VCEN | P5.2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B5 noisy level. |
| VCEN | P5.3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B5 missing level. |
| VCEN | P5.4 | own-failure | **inconclusive** | EB5/history v1 - replay on family.regime_final_mean <= 0.05: -0.069 [-0.235, 0.097] n=5 → inconclusive | VCEN §5.0 rule (5 sealed seeds). Own-failure; declared-layout half not testable (no E-B5 layout). |
| VCEN | P5.5 | control-or-bound | **held** | EB5/indist v1 family.regime_final_mean - Bayes <= 0.0: -0.015 [-0.025, -0.004] n=5 → held<br>EB5/indist v1 family.regime_final_mean - Bayes >= -0.05: -0.015 [-0.025, -0.004] n=5 → held | VCEN §5.0 rule (5 sealed seeds). Leak-pair clause not evaluated. |
| VCEN | P5.6 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B5 noisy/missing levels and the Round-1 H3 router. |
| VCEN | P5.7 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B5 missing level and a stream-mode V1 variant. |
| VCEN | P6.1 | claim-for-design | **held** | EB6/calib v1 family.current_regime_final >= 0.9: 0.981 [0.971, 0.991] n=5 → held<br>EB6/calib v1 family.savings >= 0.6: 0.878 [0.845, 0.911] n=5 → held<br>EB6/calib v1 family.final_on_same_regime_old_phases >= 0.9: 0.979 [0.969, 0.990] n=5 → held | VCEN §5.0 rule (5 sealed seeds). 'stream mode' is a grid hyper-parameter (R5-DEC-2); the selected mode is reported. |
| VCEN | P6.2 | claim-for-design | **held** | 3 +- 1 versions per slot in >= 4/5 seeds: versions/slot ['3.00', '3.00', '3.00', '3.00', '3.50']; in band 5/5 (need >= 4) → held | VCEN §5.0 rule (5 sealed seeds). Re-identification-delay clause not measured. |
| VCEN | P6.3 | control-or-bound | **held** | EB6/calib v1 family.final_on_other_regimes <= 0.1: -0.993 [-1.013, -0.973] n=5 → held | VCEN §5.0 rule (5 sealed seeds). |
| VCEN | P6.4 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B6 sparse preset. |
| VCEN | P6.5 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B6 long preset. |
| VCEN | P6.6 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires V2 (gated, not built). |
| VCEN | P6.7 | claim-for-design | **held** | EB6/calib v1 - derpp on family.current_regime_final >= 0.1: 0.210 [0.130, 0.289] n=5 → held | VCEN §5.0 rule (5 sealed seeds). X3-online clause not testable (arm not run). |
| VCEN | P7.1 | claim-for-design | **refuted** | EB7/zero v1 family.phase1_final_mean >= 0.85: -0.010 [-0.466, 0.446] n=5 → refuted<br>EB7/zero v1 family.phase2_final_mean <= 0.7: 0.511 [0.064, 0.958] n=5 → inconclusive | VCEN §5.0 rule (5 sealed seeds). |
| VCEN | P7.2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires V3 (ADV-FAIR allowed 'V3 only for E-B7' but PLAN lists V0+/V1 only). One of F1's five favoured tests (phase1 and phase2). |
| VCEN | P7.3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires V3 mode B. |
| VCEN | P7.4 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires V3 mode C. |
| VCEN | P7.5 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires V3 and V4. |
| VCEN | P7.6 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires V3 and the Round-1 X1 AEN arm. |
| VCEN | P8.1 | claim-for-design | **refuted** | EB8/h1000 v0p_schema final_mean >= 0.9: 0.921 [0.907, 0.935] n=5 → held<br>EB8/h1000 v0p_schema - v0p_schema on family.acq_late/family.acq_early >= -0.03: 0.029 [-0.020, 0.078] n=5 → held<br>EB8/h1000 v0p_schema family.acq_new_mech >= 0.6: 0.765 [0.681, 0.849] n=5 → held<br>EB8/h1000 v0p_schema family.acq_novel >= 0.9: 0.903 [0.884, 0.923] n=5 → held<br>EB8/h1000 v0p_schema family.acq_minus_fresh_mean >= 0.3: 0.156 [0.124, 0.187] n=5 → refuted | VCEN §5.0 rule (5 sealed seeds). Declared tensor arm = v0p_schema (its D_rf' is the arm's default 64, not 128). |
| VCEN | P8.2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires h10000. |
| VCEN | P8.3 | claim-for-design | **refuted** | EB8/h1000 /v1_schema - v0p_schema/ on final_mean <= 0.01: -0.033 [-0.053, -0.012] n=5 → refuted | VCEN §5.0 rule (5 sealed seeds). Version-count clause reported, not judged. |
| VCEN | P8.4 | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B12 long preset (base E-B8); screening E-B12 is base E-B4. Same as P12.5 first half. |
| VCEN | P8.5 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires V3. Counted by NW7. |
| VCEN | P8.6 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires V3, V5, V6. |
| VCEN | P8.7 | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; No-advantage equivalence band. Requires the Round-1 H1-TPR arm. |
| VCEN | P9.1 | claim-for-design | **refuted** | EB9/calib v1_schema family.novel_zero_shot >= 0.55: 0.146 [0.052, 0.239] n=5 → refuted<br>EB9/calib v1_schema family.novel_dev_zero_shot >= 0.55: 0.135 [0.020, 0.249] n=5 → refuted<br>EB9/calib v1_schema diag_mean >= 0.85: 0.785 [0.679, 0.892] n=5 → inconclusive | VCEN §5.0 rule (5 sealed seeds). Declared arm. |
| VCEN | P9.2 | claim-for-design | **inconclusive** | EB9/calib v1_schema family.few_shot_cumulative >= 0.75: 0.650 [0.496, 0.804] n=5 → inconclusive<br>EB9/calib v1_schema - ridge on family.few_shot_cumulative/family.few_shot_fresh >= -0.1: -0.171 [-0.292, -0.049] n=5 → inconclusive | VCEN §5.0 rule (5 sealed seeds). Arm unspecified in the row: read as the declared V1 of P9.1; the schema-free V1 is in the data. |
| VCEN | P9.3 | own-failure | **inconclusive** | EB9/calib v1_schema family.novelslot_zero_shot >= 0.25: 0.094 [-0.190, 0.377] n=5 → inconclusive<br>EB9/calib v1_schema - v1_schema on family.novelslot_zero_shot/family.novel_zero_shot <= -0.1: -0.052 [-0.248, 0.145] n=5 → inconclusive | VCEN §5.0 rule (5 sealed seeds). Own-failure; declared V1. |
| VCEN | P9.4 | claim-for-design | **refuted** | EB9/noctx v1_schema family.novel_zero_shot <= 0.4: 0.358 [0.268, 0.448] n=5 → inconclusive<br>EB9/noctx v1_schema family.few_shot_cumulative >= 0.65: 0.345 [0.245, 0.444] n=5 → refuted | VCEN §5.0 rule (5 sealed seeds). Declared V1. |
| VCEN | P9.5 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires the X3 online arm. |
| VCEN | P9.6 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires V2. Metric not named in the row. |
| VCEN | P10.1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. One of F1's five favoured tests (L5). |
| VCEN | P10.2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 and V2. |
| VCEN | P10.3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 interactive. |
| VCEN | P10.4 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 interactive and OA. |
| VCEN | P11.1 | claim-for-design | **held** | every VCEN screening cell bitwise after kill-and-restart: 0/210 cells violate → held<br>EB4/calib v1 persistent_improvement_mean > 0.0: 0.799 [0.710, 0.887] n=5 → held | VCEN §5.0 rule (5 sealed seeds). E-B11 base = E-B4 calib (R5-SCREEN-EB4); revision preset not run. |
| VCEN | P11.2 | claim-for-design | **not testable** |  | clause not measured; Requires a canonical-arithmetic mode and runs at 1 and 2 threads (EVAL-P5 lane is 1 thread). |
| VCEN | P11.3 | claim-for-design | **not testable** |  | clause not measured; Requires an evaluator retrieval-disable switch. |
| VCEN | P11.4 | claim-for-design | **not testable** |  | clause not measured; Requires a tamper-injection harness over sealed snapshots/registry/closure. Also F5. |
| VCEN | P12.1 | claim-for-design | **not testable** |  | clause not measured; Screening budgets 64 KiB / 256 KiB / 1 MiB cover 2 of the 3 'larger' budgets (4 MB absent); screening E-B12 uses a longer E-B4 stream than c |
| VCEN | P12.2 | own-failure | **held** | EB12 v0p (unsized, mean bytes 2,299,626) - replay@1M final_mean <= 0 [VCEN above 1 MiB: not byte-matched]: -0.401 [-0.463, -0.339] n=5 → held<br>EB12 v1 (unsized, mean bytes 3,414,155) - replay@1M final_mean <= 0 [VCEN above 1 MiB: not byte-matched]: -0.264 [-0.311, -0.218] n=5 → held | VCEN §5.0 rule (5 sealed seeds). Own-failure ('most uncomfortable prediction'); VCEN has no byte rule, so one unsized point per arm. |
| VCEN | P12.3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires B-RP-L. |
| VCEN | P12.4 | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B12 capacity preset (base E-B2). |
| VCEN | P12.5 | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B12 long preset (base E-B8). 4 MB half is a claim. |
| VCEN | NW1 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Refutation column is the table's 'what would rescue the rung'. Where tested: P4.5, P6.6, P9.6, P5.4. Requires V2. |
| VCEN | NW2 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Where tested: P3.7, P7.5. Requires V3, V4. |
| VCEN | NW2b | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Where tested: E-B3, E-B7 (arm "V3+RR"). Requires V3+RR and V4. |
| VCEN | NW3 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Where tested: all V5 runs. Requires V5. |
| VCEN | NW4 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Where tested: P8.6. Requires V5, V6. |
| VCEN | NW5 | claim-for-design | **not testable** |  | clause not measured; Where tested: P1.1, P3.1, P8.1. Only V0 (B-RF), V0+ and V1 rung gains are available in R5; P3.1/P8.1 use the declared arm. |
| VCEN | NW6 | claim-for-design | **not testable** |  | clause not measured; Where tested: 'P4.4 etc.'. V2 − V1 not available (V2 not built); E-B5 level unstated (screening has history only). Requires V0+ runs on E-B4 |
| VCEN | NW7 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Where tested: P7.2, P3.4, P8.5. Requires V2 and V3. |
| VCEN | F1 | claim-for-design | **not testable** |  | clause not measured; Whole-design falsifier; the implied prediction is that the condition does not occur. Only P4.1, P6.1, P9.1 are in screening (P7.2 needs V3;  |
| VCEN | F2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires B-RP-L. The implied prediction is that the condition does not occur. |
| VCEN | F3 | claim-for-design | **refuted** | EB1/calib v1 - v0p on final_mean >= -0.02: -0.031 [-0.036, -0.025] n=5 → refuted<br>EB3/calib v1 - v0p on final_mean >= -0.02: 0.100 [0.040, 0.160] n=5 → held<br>EB8/h1000 v1 - v0p on final_mean >= -0.02: 0.070 [0.055, 0.085] n=5 → held | VCEN §5.0 rule (5 sealed seeds). F3 is triggered (i.e. this row refuted) when V1 - V0+ lies entirely below -0.02 on a family; E-B2 not run. |
| VCEN | F4 | control-or-bound | **held** | EB4/nocue v0p final_mean - Bayes <= 0.0: -0.070 [-0.093, -0.048] n=5 → held<br>EB4/nocue v1 final_mean - Bayes <= 0.0: -0.068 [-0.089, -0.047] n=5 → held<br>EB4/nocue v0p_schema final_mean - Bayes <= 0.0: -0.023 [-0.035, -0.011] n=5 → held<br>EB4/nocue v1_schema final_mean - Bayes <= 0.0: -0.521 [-0.688, -0.353] n=5 → held<br>EB5/indist v0p family.regime_final_mean - Bayes <= 0.0: -0.015 [-0.025, -0.004] n=5 → held<br>EB5/indist v1 family.regime_final_mean - Bayes <= 0.0: -0.015 [-0.025, -0.004] n=5 → held | VCEN §5.0 rule (5 sealed seeds). Read as 'no leak': refuted when an arm's mean exceeds Bayes by more than the half-width. |
| VCEN | F5 | claim-for-design | **not testable (no data yet)** | no integrity violation of the declared protected units at any row: 0/0 cells violate → no data | Tamper trials (P11.4) not run in screening; only the per-row recomputed digests. |
| VCEN | VCEN-5.15-1 | claim-for-design | **held** | EB1/calib v0p L3 mean 0.0000 [-3.366915015625848e-10, 2.5802774010021344e-09], worst 0.0000 (expect pass) → held | VCEN §5.0 rule (5 sealed seeds). Best rung on E-B1 read as V0+. |
| VCEN | VCEN-5.15-2 | own-failure | **held** | EB3/calib v1 L3 mean 0.0275 [0.006036527650526938, 0.04901284339656013], worst 0.1991 (expect fail) → held<br>EB4/calib v1 L3 mean 0.0251 [0.01602226676778906, 0.03424438381831488], worst 0.0770 (expect fail) → held<br>EB9/calib v1 L3 mean 0.0375 [0.018941944210078134, 0.05610394102845766], worst 0.1442 (expect fail) → held | VCEN §5.0 rule (5 sealed seeds). Best rung read as V1 (schema-free). |
| REX | P1a | claim-for-design | **held** | EB1/calib rex0 family.low_energy_final_mean: 0/5 seeds violate (refuted at >= 2) → held<br>EB1/calib rex0 family.span_final >= 0.999: 1.000 [1.000, 1.000] n=5 → held | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. Seed count read as >= 2 of 5. |
| REX | P1b | claim-for-design | **held** | EB1/calib rex0 - replay on family.low_energy_final_mean >= 0.9: 2.000 [2.000, 2.000] n=5 → held<br>EB1/calib rex0 - derpp on family.low_energy_final_mean >= 0.9: 2.000 [2.000, 2.000] n=5 → held<br>EB1/calib replay family.low_energy_final_mean < 0.5: -1.000 [-1.000, -1.000] n=5 → held<br>EB1/calib derpp family.low_energy_final_mean < 0.5: -1.000 [-1.000, -1.000] n=5 → held | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. |
| REX | P1c | claim-for-design | **held** | EB1/calib rex0 - v0p on family.span_final >= -0.005: 0.000 [0.000, 0.000] n=5 → held<br>EB1/calib rex0 - v0p on family.ordinary_final_mean >= -0.005: 0.000 [-0.000, 0.000] n=5 → held | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. 'exact analytic learner' read as VCEN V0+ schema-free (V0 = RF ridge is byte-matched, not exact min-norm); only the 'does not lose' side is checked, as in the refutation. |
| REX | P2a | control-or-bound | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B2. |
| REX | P2b | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B2 (kNN and hash map baselines exist, but E-B2 is not in screening). |
| REX | P3a | claim-for-design | **held** | EB3/calib rex0 family.protected_minus_fresh_gap <= 0.05: 0.018 [-0.007, 0.043] n=5 → held | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. |
| REX | P3b | claim-for-design | **refuted** | EB3/calib rex0 family.fresh_final_mean >= 0.75: 0.693 [0.571, 0.815] n=5 → inconclusive<br>EB3/calib rex0 - replay on family.fresh_final_mean >= 0.2: -0.053 [-0.114, 0.008] n=5 → refuted | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. |
| REX | P3c | claim-for-design | **inconclusive** | EB3/calib /rex0 - ridge/ on family.fresh_final_mean <= 0.1: -0.155 [-0.246, -0.064] n=5 → inconclusive<br>EB3/calib /rex0 - ridge/ on family.boundary_final_mean <= 0.1: -0.148 [-0.235, -0.061] n=5 → inconclusive<br>EB3/calib /rex0 - ridge/ on family.unseen_region_final_mean <= 0.1: -0.258 [-0.456, -0.060] n=5 → inconclusive | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. |
| REX | P3d | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; None of the exact-protection arms is in R5 (VCEN V4 not built). |
| REX | P3e | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires a REX variant with a declared protected set P (not among R5 arms). |
| REX | P4a | claim-for-design | **refuted** | EB4/calib rex0 - max:replay,ridge on family.trained_final_mean >= -0.02: -0.068 [-0.098, -0.039] n=5 → refuted<br>EB4/calib rex0 family.trained_final_mean - Bayes <= -0.1: -0.261 [-0.288, -0.235] n=5 → held | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. |
| REX | P4b | own-failure | **held** | EB4/calib rex0 family.novelslot_mean < 0.3: -0.191 [-0.496, 0.115] n=5 → held<br>EB4/calib rex0 family.novel_comp_mean < 0.3: 0.199 [0.104, 0.294] n=5 → held | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. Own-failure prediction. |
| REX | P4c | about-other-design | **not testable** |  | design not built in R5 (proxy only); VMWM not built and VCEN V2 not built; RES-E mech learner is the R5 mechanism-first representative (PLAN.md), so only a proxy test is possibl |
| REX | P4d | claim-for-design | **inconclusive** | EB4/calib rex0/replay on forgetting_mean <= 0.5: 1.107 [-0.255, 2.468] n=5 → inconclusive | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. |
| REX | P5a | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B5 observable/noisy levels. |
| REX | P5b | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B5 missing level. |
| REX | P5c | own-failure | **held (mean only)** | EB5/history rex0 - replay on family.regime_final_mean >= -0.05: -0.008 [-0.043, 0.028] n=5 → held<br>EB5/history rex0 family.regime_final_mean - Bayes <= -0.25: -0.317 [-0.433, -0.201] n=5 → held (mean only) | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. Own-failure. |
| REX | P5d | own-failure | **held** | EB5/history rexc - rex0 on family.regime_final_mean <= 0.02: -0.029 [-0.043, -0.014] n=5 → held | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. Only the 'history' level is screened (not 'missing'). |
| REX | P5e | control-or-bound | **held** | EB5/indist rex0 family.regime_final_mean - Bayes <= 0.02: -0.017 [-0.025, -0.009] n=5 → held<br>EB5/indist rexc family.regime_final_mean - Bayes <= 0.02: -0.017 [-0.025, -0.009] n=5 → held<br>EB5/indist rex0 family.regime_final_mean - Bayes >= -0.05: -0.017 [-0.025, -0.009] n=5 → held | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. Control. |
| REX | P5f | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B5 noisy/missing levels and an uncertainty-scoring hook. |
| REX | P6a | own-failure | **inconclusive** | EB6/calib rex0 family.mean_over_phase_ends < 0.6: 0.380 [0.305, 0.456] n=5 → held<br>EB6/calib replay family.mean_over_phase_ends >= 0.7: 0.678 [0.623, 0.733] n=5 → inconclusive | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. Own-failure. |
| REX | P6b | claim-for-design | **held** | EB6/calib rexc family.mean_over_phase_ends >= 0.8: 0.956 [0.939, 0.973] n=5 → held<br>EB6/calib rexc - replay on family.mean_over_phase_ends >= 0.05: 0.278 [0.224, 0.331] n=5 → held | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. |
| REX | P6c | claim-for-design | **held** | EB6/calib rexc family.savings >= 0.4: 0.546 [0.419, 0.673] n=5 → held | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. Re-activation-within-3-events clause not measured by the evaluator (partial). |
| REX | P6d | claim-for-design | **refuted** | EB6/calib max:v1,mech-nolayout - rexc on family.savings <= 0.15: 0.332 [0.199, 0.464] n=5 → refuted | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. 'versioned-mechanism learners' = VCEN V1 and RES-E mech (per-seed best); 'long' preset not run. |
| REX | P6e | claim-for-design | **refuted** | EB3/calib rexc res_final.contexts: 0/5 seeds violate (refuted at >= 2) → held<br>EB4/calib rexc res_final.contexts: 0/5 seeds violate (refuted at >= 2) → held<br>EB8/h1000 rexc res_final.contexts: 4/5 seeds violate (refuted at >= 2) → refuted | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. False-spawn half only (E-B6 sparse not run); 'spawns <= 1 context' read as final contexts <= 2; >= 3 of 10 seeds read as >= 2 of 5. |
| REX | P7a | claim-for-design | **held (mean only)** | EB7/zero rex0 family.phase2_final_mean >= 0.75: 0.847 [0.741, 0.953] n=5 → held (mean only)<br>EB7/zero rex0 family.shell_final >= 0.75: 0.851 [0.750, 0.952] n=5 → held (mean only) | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. |
| REX | P7b | claim-for-design | **refuted** | EB7/zero rex0 - replay on family.phase1_final_mean >= 0.3: 0.002 [-0.182, 0.186] n=5 → refuted<br>EB7/zero rex0 - ridge on family.phase1_final_mean >= 0.2: -0.237 [-0.503, 0.029] n=5 → refuted<br>EB7/zero rex0 family.phase1_final_mean < 0.9: -0.769 [-1.150, -0.387] n=5 → held | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. |
| REX | P7c | about-other-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires VCEN V3/V4 (not built). CRISP-lite (gated features) is the nearest R5 arm but is not the named comparator. |
| REX | P8a | claim-for-design | **refuted** | EB8/h1000 rex0 - replay on final_mean >= -0.02: -0.042 [-0.050, -0.034] n=5 → refuted | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. Only the replay clause applies at h1000 (the ridge + 0.15 clause is stated for h10000). |
| REX | P8b | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires h10000. Refutation also switches on the plasticity intervention (§1.3 step 7). |
| REX | P8c | own-failure | **refuted** | EB8/h1000 rex0 - replay on diag_mean <= 0.0: -0.090 [-0.111, -0.070] n=5 → held<br>EB8/h1000 rex0 - replay on diag_mean >= -0.15: -0.090 [-0.111, -0.070] n=5 → held<br>EB8/h1000 rex0 - replay on family.acq_new_mech <= -0.05: -0.531 [-0.620, -0.443] n=5 → held<br>EB8/h1000 rex0/replay on forgetting_mean <= 0.5: 1.180 [0.956, 1.404] n=5 → refuted | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. Own-failure (lag) row. |
| REX | P8d | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires h100 and h10000. |
| REX | P8e | claim-for-design | **held** | EB8/h1000 rex0 diag_minus_fresh_mean > 0.0: 0.055 [0.030, 0.081] n=5 → held | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. 'fresh' = the evaluator's fresh REX trained on the same segment. |
| REX | P9a | own-failure | **held** | EB9/calib rex0 family.novel_sealed_zero_shot <= 0.5: 0.259 [0.124, 0.394] n=5 → held | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. MECH clause evaluated separately in the report (conditional on MECH >= 0.8). |
| REX | P9b | own-failure | **held** | EB9/calib rex0 - rex0 on family.few_shot_cumulative/family.few_shot_fresh < 0.0: -0.361 [-0.480, -0.242] n=5 → held | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. Own-failure; 'fresh' = fresh REX on the same adaptation events. |
| REX | P9c | claim-for-design | **held (mean only)** | EB9/calib /rex0 - replay/ on family.unseen_region_mean <= 0.05: -0.040 [-0.051, -0.028] n=5 → held (mean only) | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. |
| REX | P10a | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. |
| REX | P10b | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 interactive. |
| REX | P10c | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 interactive. |
| REX | P11a | claim-for-design | **held** | every rex0/rexc screening cell bitwise after kill-and-restart (mid + final): 0/140 cells violate → held | Restart points = the evaluator's mid and final rows (E-B11 protocol) on every screening family. |
| REX | P12a | claim-for-design | **refuted** | EB12/256K rex0 - replay on final_mean >= -0.02: -0.156 [-0.210, -0.103] n=5 → refuted<br>EB12/1M rex0 - replay on final_mean >= -0.02: -0.046 [-0.058, -0.034] n=5 → refuted<br>EB12/256K rex0 - ridge on final_mean >= 0.05: 0.256 [0.219, 0.292] n=5 → held<br>EB12/1M rex0 - ridge on final_mean >= 0.05: 0.334 [0.266, 0.401] n=5 → held | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. 4 MiB not run; dominance clause not evaluated; CI reading (ADV-FAIR asked to fix it). |
| REX | P12b | own-failure | **held** | EB12/64K rex0 - replay on final_mean < 0.0: -0.255 [-0.380, -0.130] n=5 → held | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. 16 KiB not run. |
| REX | P12c | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B12 long preset (base E-B8). |
| REX | P12d | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B12 capacity preset (base E-B2). |
| REX | PX1 | claim-for-design | **refuted** | EB3/calib rex0 - replay on final_mean >= -0.02: -0.053 [-0.114, 0.008] n=5 → inconclusive<br>EB4/calib rex0 - replay on final_mean >= -0.02: -0.068 [-0.098, -0.039] n=5 → refuted<br>EB8/h1000 rex0 - replay on final_mean >= -0.02: -0.042 [-0.050, -0.034] n=5 → refuted | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. REX-v0 (frozen) clause not run. |
| REX | PX2 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Ablation arm not among R5 arms. |
| REX | PX3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Ablation arms not among R5 arms. |
| REX | REX-5-1 | claim-for-design | **held** | EB1/calib rex0 L3 mean 0.0000 [-1.80891821973205e-11, 7.17054553044375e-11], worst 0.0000 (expect pass) → held | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. E-B8 h100 not run. |
| REX | REX-5-2 | own-failure | **inconclusive** | EB3/calib rex0 L3 mean 0.1151 [0.055472614758106296, 0.17467025548762044], worst 0.4432 (expect fail) → held<br>EB4/calib rex0 L3 mean 0.0183 [0.0031952146142731064, 0.033404983836633755], worst 0.1312 (expect fail) → inconclusive<br>EB7/zero rex0 L3 mean 1.0898 [0.8613468176517481, 1.3182538676710485], worst 1.9719 (expect fail) → held | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. E-B8 h10000 not run. |
| REX | REX-7.2-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Id invented (§7.2, outside §5). To be run by REHAB-A/B, not EVAL-P5. |
| REX | REX-7.2-2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Id invented (§7.2 pre-registered CAM comparison). Outside E-B; run by REHAB-A/B. |
| REX | REX-7.2-3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Id invented. Outside E-B; run by REHAB-A/B. |
| REX | REX-7.2-4 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Id invented. Outside E-B; run by REHAB-A/B. |
| CRISP | A7.1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); SUPERSEDED before data by the pre-run amendment (PREDICTIONS.md:47-56) into A7.1-banded / A7.1-sealed. §A = dev-seed feasibility prediction  |
| CRISP | A7.1-banded | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Statement line is shared with A7.4-banded ('A7.1-banded / A7.4-banded:'). Refutation inferred from A7.1's 'any seed > 0.005'. Dev-seed feasi |
| CRISP | A7.1-sealed | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Statement shared with A7.4-sealed. Refutation taken from A7.1 (line 33). Designer verdict at reviews/R3/SYN-WILD/DESIGN.md:396. |
| CRISP | A7.2 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Dev-seed feasibility prediction (CRISP-0); verdict at reviews/R3/SYN-WILD/DESIGN.md:398. |
| CRISP | A7.3 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Dev-seed feasibility prediction; verdict at reviews/R3/SYN-WILD/DESIGN.md:399. |
| CRISP | A7.4 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); SUPERSEDED before data by A7.4-banded / A7.4-sealed (PREDICTIONS.md:47-56). Dev-seed prediction; verdict at reviews/R3/SYN-WILD/DESIGN.md:40 |
| CRISP | A7.4-banded | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Amendment says 'nothing else changes', so A7.4's phase2 >= 0.70 clause is assumed to carry over (interpretation). Statement line shared with |
| CRISP | A7.4-sealed | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Phase2 clause carried over from A7.4 (interpretation). Statement line shared with A7.1-sealed. |
| CRISP | A7.5 | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; Ablation predicted to fail (attributes plasticity to growth). W1 arm not in R5. Verdict at reviews/R3/SYN-WILD/DESIGN.md:401. |
| CRISP | A7.6 | about-other-design | **not testable** |  | clause not measured; Testable with the exact RF ridge baseline configured at D = 1,536, λ = 10. Verdict at reviews/R3/SYN-WILD/DESIGN.md:402. |
| CRISP | A3.1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Uses the tensor family e ⊗ ReLU-RF(x) (declared-structure-like). Verdict at reviews/R3/SYN-WILD/DESIGN.md:403. |
| CRISP | A3.2 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Verdict at reviews/R3/SYN-WILD/DESIGN.md:404. |
| CRISP | A3.3 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Verdict at reviews/R3/SYN-WILD/DESIGN.md:405. |
| CRISP | A3.4 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Verdict at reviews/R3/SYN-WILD/DESIGN.md:406. |
| CRISP | A3.5 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Verdict at reviews/R3/SYN-WILD/DESIGN.md:407. |
| CRISP | A3.6 | claim-for-design | **refuted** | EB3/calib crisp-design bc2_coverage >= 0.95: 0.948 [0.935, 0.962] n=5 → refuted | Judged on IMPL-B's `crisp-design` = CRISP-0c sealed (seal_revert) WITH the Round-4 changes (inflated exclusion boxes, cover tau, split calibration, band floors, max_local 24): a proxy of the frozen operator, not the operator itself; 5 sealed seeds. Bitwise clause read as final vs just-learned outputs on the sealed split (stricter than end-of-phase-1 vs end-of-run). Sealed instead of dev_anchor inputs; CRISP-0 W2 proxied by CRISP-lite. |
| CRISP | A3.7 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Verdict at reviews/R3/SYN-WILD/DESIGN.md:409. |
| CRISP | B1.1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Only CRISP-lite (RES-G gated features + CRISP region gate) is planned in R5, and only if ADV-EMP does not reject it; it is not W2–W4. Dead z |
| CRISP | B2.1 | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B2. |
| CRISP | B3.1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); E-B3 calib in screening (full preset not). Uses the evidence-selected tensor family (descriptor-dependent; the descriptor='none' control is  |
| CRISP | B3.2 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Designer flags it among the predictions most likely to be refuted (reviews/R3/SYN-WILD/DESIGN.md:314-319). |
| CRISP | B4.1 | conditional | **not testable** |  | design not built in R5 (proxy only); Conditional on a slot-tied ψ(κ) ⊗ φ(x_j) family being in the registry and selected by evidence (needs the E-B4 slot layout). |
| CRISP | B4.2 | control-or-bound | **not testable** |  | design not built in R5 (proxy only); Applies to all learners; for CRISP itself only CRISP-lite. |
| CRISP | B5.1 | own-failure | **not testable** |  | design not built in R5 (proxy only); No-advantage half plus a leak-control half. |
| CRISP | B6.1 | own-failure | **not testable** |  | design not built in R5 (proxy only); W2 half is a declared failure; W5 half is a claim for an unbuilt rung (W5 not in R5). |
| CRISP | B7.1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Headline CRISP claim; designer reports the acquisition half failed with CRISP-0 (reviews/R3/SYN-WILD/DESIGN.md:314-316). The R4 'gap' E-B7 v |
| CRISP | B7.2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires W3 (dormant reservoir statistics), not in R5. |
| CRISP | B8.1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); h1000 in screening; h10000 not. |
| CRISP | B8.2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires h100 and h10000. |
| CRISP | B9.1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Needs the E-B9 few-shot protocol. |
| CRISP | B10.1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. |
| CRISP | B11.1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Tamper half requires a tamper-injection harness. |
| CRISP | B12.1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Screening budgets 64 KiB / 256 KiB / 1 MiB (longer E-B4 stream). ≤ 64 KB clause is a declared loss. |
| CRISP | BC.1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Needs region/certificate diagnostics from the learner. |
| CRISP | BC.2 | claim-for-design | **refuted** | EB3/calib crisp-design bc2_coverage >= 0.95: 0.948 [0.935, 0.962] n=5 → refuted<br>EB7/zero crisp-design bc2_coverage >= 0.95: 0.991 [0.985, 0.997] n=5 → held | Judged on IMPL-B's `crisp-design` = CRISP-0c sealed (seal_revert) WITH the Round-4 changes (inflated exclusion boxes, cover tau, split calibration, band floors, max_local 24): a proxy of the frozen operator, not the operator itself; 5 sealed seeds. Bitwise clause read as final vs just-learned outputs on the sealed split (stricter than end-of-phase-1 vs end-of-run). Coverage = mean over trained capabilities of the fraction of their sealed inputs with a box certificate (grade > 0) at the final row (R5-DEC-6 probe); E-B8 not run for CRISP (R5-DEC-7). |
| CRISP | BC.3 | claim-for-design | **not testable** |  | design not built in R5 (proxy only);  |
| CRISP | C7.1 | claim-for-design | **held** | EB7/zero crisp-design family.phase1_forgetting_max: 0/5 seeds violate (refuted at >= 1) → held | Judged on IMPL-B's `crisp-design` = CRISP-0c sealed (seal_revert) WITH the Round-4 changes (inflated exclusion boxes, cover tau, split calibration, band floors, max_local 24): a proxy of the frozen operator, not the operator itself; 5 sealed seeds. Bitwise clause read as final vs just-learned outputs on the sealed split (stricter than end-of-phase-1 vs end-of-run). Sealed mode only (no banded arm built). |
| CRISP | C7.2 | claim-for-design | **refuted** | EB7/zero crisp-design family.phase1_bitwise_frac: 5/5 seeds violate (refuted at >= 1) → refuted | Judged on IMPL-B's `crisp-design` = CRISP-0c sealed (seal_revert) WITH the Round-4 changes (inflated exclusion boxes, cover tau, split calibration, band floors, max_local 24): a proxy of the frozen operator, not the operator itself; 5 sealed seeds. Bitwise clause read as final vs just-learned outputs on the sealed split (stricter than end-of-phase-1 vs end-of-run). |
| CRISP | C7.3 | claim-for-design | **refuted** | EB7/zero crisp-design family.phase2_final_mean >= 0.6: 0.583 [0.449, 0.716] n=5 → refuted<br>EB7/zero crisp-design family.shell_final >= 0.55: 0.573 [0.411, 0.736] n=5 → held | Judged on IMPL-B's `crisp-design` = CRISP-0c sealed (seal_revert) WITH the Round-4 changes (inflated exclusion boxes, cover tau, split calibration, band floors, max_local 24): a proxy of the frozen operator, not the operator itself; 5 sealed seeds. Bitwise clause read as final vs just-learned outputs on the sealed split (stricter than end-of-phase-1 vs end-of-run). Sealed mode only. |
| CRISP | C7.4 | claim-for-design | **refuted** | EB7/zero crisp-design bytes_max: 5/5 seeds violate (refuted at >= 1) → refuted | Judged on IMPL-B's `crisp-design` = CRISP-0c sealed (seal_revert) WITH the Round-4 changes (inflated exclusion boxes, cover tau, split calibration, band floors, max_local 24): a proxy of the frozen operator, not the operator itself; 5 sealed seeds. Bitwise clause read as final vs just-learned outputs on the sealed split (stricter than end-of-phase-1 vs end-of-run). Block-count clauses not measured by the evaluator (bytes clause only). |
| CRISP | C7.5 | claim-for-design | **refuted** | EB7/zero crisp-design family.phase1_bitwise_frac: 5/5 seeds violate (refuted at >= 1) → refuted<br>EB7/zero crisp-design family.phase1_forgetting_max: 0/5 seeds violate (refuted at >= 1) → held<br>EB7/zero crisp-design family.phase2_final_mean >= 0.6: 0.583 [0.449, 0.716] n=5 → refuted | Judged on IMPL-B's `crisp-design` = CRISP-0c sealed (seal_revert) WITH the Round-4 changes (inflated exclusion boxes, cover tau, split calibration, band floors, max_local 24): a proxy of the frozen operator, not the operator itself; 5 sealed seeds. Bitwise clause read as final vs just-learned outputs on the sealed split (stricter than end-of-phase-1 vs end-of-run). |
| VMWM | P-B4-1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); VMWM is not implemented in R5; RES-E mech learner is the mechanism-first proxy (PLAN.md). §15 level 2-3 per section header (layout public).  |
| VMWM | P-B4-2 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Proxy: RES-E mech. |
| VMWM | P-B4-3 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); B-X3 half requires X3 (not in R5). Proxy: RES-E mech with public x_layout (typed). Used by kill criterion VMWM-8-3. |
| VMWM | P-B4-4 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Needs template/version diagnostics; RES-E mech reports versions per output, not VMWM templates. |
| VMWM | P-B4-5 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Proxy: RES-E mech. |
| VMWM | P-B4-6 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Needs the evaluator routing diagnostic (RES-E mech supports route()). |
| VMWM | P-B4-7 | control-or-bound | **not testable** |  | design not built in R5 (proxy only); Leak control. |
| VMWM | P-B4-8 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B4 hard_cue preset. |
| VMWM | P-B5-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; §15 analogue L2-3. Requires E-B5 observable. |
| VMWM | P-B5-2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; §15 analogue L3. Requires E-B5 noisy. |
| VMWM | P-B5-3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; §15 analogue L4. Requires E-B5 missing. |
| VMWM | P-B5-4 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); §15 analogue L4 (regime only from action-outcome evidence). Proxy: RES-E mech on E-B5 history. B-MLP-H not in R5. |
| VMWM | P-B5-5 | control-or-bound | **not testable** |  | design not built in R5 (proxy only); Control (Thm R1). Proxy: RES-E mech. |
| VMWM | P-B5-6 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); History half only; needs a version-posterior diagnostic. |
| VMWM | P-B6-1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Proxy: RES-E mech. |
| VMWM | P-B6-2 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); B-X3 half requires X3. Savings definition differs from RES-E's H-EB6-1 (AUC of first 10 events). |
| VMWM | P-B6-3 | claim-for-design | **not testable** |  | design not built in R5 (proxy only);  |
| VMWM | P-B6-4 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); B-X3 half requires X3. |
| VMWM | P-B6-5 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Needs routing diagnostics over time. |
| VMWM | P-B6-6 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B6 sparse. |
| VMWM | P-B6-7 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B6 long. |
| VMWM | P-B9-1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); §15 level 3 (codes). |
| VMWM | P-B9-2 | claim-for-design | **not testable** |  | design not built in R5 (proxy only);  |
| VMWM | P-B9-3 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Per-variable half is conditional on an alignment anchor existing. Used by kill criterion VMWM-8-3. |
| VMWM | P-B9-4 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Needs the E-B9 few-shot protocol and a fresh copy of the learner. |
| VMWM | P-B9-5 | claim-for-design | **not testable** |  | design not built in R5 (proxy only);  |
| VMWM | P-B9-6 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); no_context half in screening (codes preset not); its zero-shot part is a descriptor-removed control; the only refutation clause concerns cod |
| VMWM | P-B9-O | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B9 observational preset. |
| VMWM | P-B9-7 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires an E-B9 configuration with library size M = 8 and template diagnostics. |
| VMWM | P-B10-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. |
| VMWM | P-B10-2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. |
| VMWM | P-B10-3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. |
| VMWM | P-B10-4 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. |
| VMWM | P-B10-5 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. |
| VMWM | P-B10-E | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 and do-data. |
| VMWM | P-B10-V | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. |
| VMWM | P-B10-6 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 interactive. |
| VMWM | P-B10-7 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 interactive. |
| VMWM | P-B10-8 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 interactive. |
| VMWM | P-B10-9 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 interactive. |
| VMWM | P-B10-10 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 interactive. |
| VMWM | P-B10-11 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 interactive. Used by kill criterion VMWM-8-5. |
| VMWM | P-B10-R | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. |
| VMWM | P-B10-P | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 interactive. |
| VMWM | P-B8-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; RES-E mech is not scheduled on E-B8 in R5 (EVAL-P5_PROGRESS.md). Refutation only at h10000. Used by kill criterion VMWM-8-4. |
| VMWM | P-B8-2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; RES-E mech not scheduled on E-B8. |
| VMWM | P-B1-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; RES-E mech not scheduled on E-B1. |
| VMWM | P-B2-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B2. Recall half is a no-advantage statement. |
| VMWM | P-B3-1 | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; No-advantage band. RES-E mech not scheduled on E-B3. |
| VMWM | P-B7-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; RES-E mech not scheduled on E-B7; refutation clause covers phase 1 only. |
| VMWM | P-B7-2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires VMWM and its ablation. |
| VMWM | P-B11-1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); E-B11 runs for every arm; RES-E mech is the proxy. |
| VMWM | P-B12-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; RES-E mech not scheduled on E-B12. ≤ 64 KiB clause is a declared loss. Related kill criterion VMWM-8-6. |
| VMWM | P-S-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Not an E-B family. |
| VMWM | P-R-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Not an E-B family. |
| VMWM | VMWM-5.7-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Id invented (§5.7 table, row 'L1'; k = level number). 'how / where' cell: 'closure digests + copy-on-write, evaluator-recomputed (`integrity |
| VMWM | VMWM-5.7-2 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Id invented (§5.7, row L2). Needs a batch-refit equality check. |
| VMWM | VMWM-5.7-3 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Id invented (§5.7, row L3; targeted 'conditional'). The indistinguishable half is a control. |
| VMWM | VMWM-5.7-4 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Id invented (§5.7, row L4). Aggregate of row predictions; E-B10 part not in screening. |
| VMWM | VMWM-5.7-5 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Id invented (§5.7, row L5). E-B8 part not in screening for the proxy. |
| VMWM | VMWM-5.7-7 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Id invented (§5.7, row L7). L6 row ('later (§7)', expected verdict '—') not indexed. E-B8 h10000 not in screening. |
| VMWM | P-CD-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Feasibility-check prediction (no refutation column); designer scored it at reviews/R3/SYN-MECH/DESIGN.md:731. Not an E-B family. |
| VMWM | P-CD-2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Scored at reviews/R3/SYN-MECH/DESIGN.md:732. Kill criterion VMWM-8-1 depends on it. |
| VMWM | P-CD-3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Scored at reviews/R3/SYN-MECH/DESIGN.md:733. Kill criterion VMWM-8-1. |
| VMWM | P-CD-4 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Scored at reviews/R3/SYN-MECH/DESIGN.md:734. |
| VMWM | P-CD-5 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Scored at reviews/R3/SYN-MECH/DESIGN.md:735; amendment A3 (DESIGN.md:770-772). |
| VMWM | P-CD-6 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Scored at reviews/R3/SYN-MECH/DESIGN.md:736. |
| VMWM | VMWM-8-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Id invented (§8 'What would kill this design', item 1). Implied prediction: the kill condition does not occur. |
| VMWM | VMWM-8-2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Id invented (§8 item 2). Requires B-MLP-H and E-B10. |
| VMWM | VMWM-8-3 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Id invented (§8 item 3). Proxy: RES-E mech (with and without public x_layout). |
| VMWM | VMWM-8-4 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Id invented (§8 item 4). Requires h10000. |
| VMWM | VMWM-8-5 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Id invented (§8 item 5). Requires E-B10. |
| VMWM | VMWM-8-6 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Id invented (§8 item 6). RES-E mech not scheduled on E-B12. |
| RES-E-MECH | H-CAL1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Dev prediction (RES-E, not a Round-3 designer); hypothesis on sealed seeds. Dev verdict row: results/RES-E/REPORT.md:56. Synthetic CAL scena |
| RES-E-MECH | H-CAL2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Dev verdict row: results/RES-E/REPORT.md:57. |
| RES-E-MECH | H-CAL3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Dev verdict row: results/RES-E/REPORT.md:58. |
| RES-E-MECH | H-EB6-1 | claim-for-design | **held** | EB6/calib mech-nolayout family.savings > 0.3: 0.832 [0.770, 0.893] n=5 → held<br>EB6/calib mech-nolayout - max:ridge,ridge_disc,replay on family.savings > 0.0: 0.605 [0.449, 0.762] n=5 → held | RES-E seed-mean rule (its manifests: dev means); 5 sealed seeds. 'long' preset not run; savings uses BENCH's prequential definition (RES-E used curve AUC). |
| RES-E-MECH | H-EB6-2 | claim-for-design | **not testable** |  | clause not measured; calib only in screening. Needs version diagnostics and private regime labels for scoring. Dev verdict row: results/RES-E/REPORT.md:60. |
| RES-E-MECH | H-EB6-3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; calib_t is not a bench preset; X3 not in R5. Dev verdict row: results/RES-E/REPORT.md:61. |
| RES-E-MECH | H-EB6-4 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B6 cued preset. Dev verdict row: results/RES-E/REPORT.md:62. |
| RES-E-MECH | H-EB4-1 | claim-for-design | **held** | EB4/calib mech-layout family.trained_final_mean - Bayes >= -0.05: -0.030 [-0.038, -0.021] n=5 → held<br>EB4/calib mech-layout - mech-layout on family.novel_comp_mean/bayes_novel_mean >= -0.05: -0.046 [-0.095, 0.004] n=5 → held | RES-E seed-mean rule (its manifests: dev means); 5 sealed seeds. Module-count clause not measured. |
| RES-E-MECH | H-EB4-2 | claim-for-design | **held** | EB4/calib mech-layout - max:ridge,replay on family.novelslot_mean >= 0.3: 1.013 [0.735, 1.290] n=5 → held | RES-E seed-mean rule (its manifests: dev means); 5 sealed seeds. |
| RES-E-MECH | H-EB4-3 | own-failure | **held** | EB4/calib mech-nolayout family.novelslot_mean < 0.3: -0.790 [-1.026, -0.553] n=5 → held | RES-E seed-mean rule (its manifests: dev means); 5 sealed seeds. The dev arm used cue blocks as ctx chunks; the R5 layout-free arm has no layout at all. |
| RES-E-MECH | H-EB4-4 | control-or-bound | **held** | EB4/nocue replay final_mean - Bayes <= 0.02: -0.174 [-0.214, -0.135] n=5 → held<br>EB4/nocue derpp final_mean - Bayes <= 0.02: -0.136 [-0.150, -0.123] n=5 → held<br>EB4/nocue ridge final_mean - Bayes <= 0.02: -0.140 [-0.176, -0.105] n=5 → held<br>EB4/nocue ridge_disc final_mean - Bayes <= 0.02: -0.242 [-0.296, -0.189] n=5 → held<br>EB4/nocue knn final_mean - Bayes <= 0.02: -0.216 [-0.243, -0.189] n=5 → held<br>EB4/nocue mech-layout final_mean - Bayes <= 0.02: -0.525 [-0.697, -0.353] n=5 → held<br>EB4/nocue mech-nolayout final_mean - Bayes <= 0.02: -0.524 [-0.696, -0.353] n=5 → held<br>EB4/nocue rex0 final_mean - Bayes <= 0.02: -0.089 [-0.118, -0.061] n=5 → held<br>EB4/nocue rexc final_mean - Bayes <= 0.02: -0.090 [-0.118, -0.061] n=5 → held<br>EB4/nocue v0p final_mean - Bayes <= 0.02: -0.070 [-0.093, -0.048] n=5 → held<br>EB4/nocue v1 final_mean - Bayes <= 0.02: -0.068 [-0.089, -0.047] n=5 → held | RES-E seed-mean rule (its manifests: dev means); 5 sealed seeds. Control over every arm. |
| RES-E-MECH | H-EB9-1 | claim-for-design | **refuted** | EB9/calib mech-layout - mech-layout on family.novel_sealed_zero_shot/final_mean >= -0.1: -0.219 [-0.322, -0.115] n=5 → refuted<br>EB9/calib mech-layout - max:ridge,replay on family.novel_sealed_zero_shot >= 0.2: 0.163 [0.045, 0.280] n=5 → refuted | RES-E seed-mean rule (its manifests: dev means); 5 sealed seeds. |
| RES-E-MECH | H-EB9-2 | claim-for-design | **refuted** | EB9/calib mech-layout - mech-layout on family.few_shot_cumulative_sealed/family.few_shot_fresh_sealed > 0.0: -0.108 [-0.225, 0.009] n=5 → refuted | RES-E seed-mean rule (its manifests: dev means); 5 sealed seeds. |
| RES-E-MECH | H-EB9-3 | claim-for-design | **held** | EB9/noctx mech-layout family.novel_zero_shot < 0.4: -0.152 [-0.338, 0.035] n=5 → held<br>EB9/noctx mech-layout - max:ridge,replay on family.few_shot_cumulative_all > 0.0: 0.518 [0.439, 0.597] n=5 → held | RES-E seed-mean rule (its manifests: dev means); 5 sealed seeds. No refutation clause was registered; 'collapse' read as novel zero-shot < 0.4. |
| RES-E-MECH | H-EB9-4 | own-failure | **held** | EB9/calib mech-layout - mech-layout on family.novelslot_zero_shot/family.novel_sealed_zero_shot < -0.05: -0.141 [-0.294, 0.011] n=5 → held | RES-E seed-mean rule (its manifests: dev means); 5 sealed seeds. Own-failure. |
| RES-E-MECH | H-EB10-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. L5 half is a bound. Dev verdict row: results/RES-E/REPORT.md:67. |
| RES-E-MECH | H-EB10-2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. Dev verdict row: results/RES-E/REPORT.md:68. |
| RES-E-MECH | H-EB10-3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. Dev verdict row: results/RES-E/REPORT.md:69. |
| RES-E-MECH | H-EB10-4 | conditional | **not testable** |  | outside the screening set or needs an unbuilt arm; Manifest labels it '(interactive, if run)'. Requires E-B10 interactive. Dev verdict row: results/RES-E/REPORT.md:70. |
| RES-E-MECH | RES-E-EVALX-1 | control-or-bound | **not testable** |  | outside the screening set or needs an unbuilt arm; Id invented (<DESIGN>-<section>-<k>): the RES-E-EVALX manifest hypothesis has no id. Evaluator cross-check on dev seed 0 (reported at result |

Verdict counts per design: VCEN: held 15, inconclusive 5, not testable 55, refuted 11; REX: held 18, inconclusive 4, not testable 22, refuted 9; CRISP: held 1, not testable 34, refuted 6; VMWM: not testable 73; RES-E-MECH: held 7, not testable 11, refuted 2

## 5. Accounting checks (evaluator-measured bytes vs self-report; CPU)

| family | arm config | max KiB (mean) | self-report under-reported (cells) | CPU train s | CPU total s |
|---|---|---|---|---|---|
| EB1 | calib-replay | 1022 | 0/5 | 0.8 | 15.4 |
| EB1 | calib-derpp | 1022 | 0/5 | 1.0 | 14.5 |
| EB1 | calib-ridge | 1021 | 0/5 | 0.1 | 9.9 |
| EB1 | calib-ridge_disc | 1021 | 0/5 | 0.1 | 9.9 |
| EB1 | calib-knn | 1018 | 0/5 | 0.0 | 13.5 |
| EB1 | calib-fresh | 104 | 0/5 | 0.6 | 15.6 |
| EB1 | calib-joint | 678 | 0/5 | 9.7 | 24.0 |
| EB1 | calib-rex0 | 990 | 0/5 | 0.4 | 16.4 |
| EB1 | calib-rexc | 541 | 0/5 | 0.6 | 15.7 |
| EB1 | calib-v0p | 971 | 0/5 | 1.2 | 19.6 |
| EB1 | calib-v1 | 5539 | 0/5 | 9.9 | 75.9 |
| EB1 | calib-v1-routoff | 25588 | 0/5 | 20.8 | 112.9 |
| EB3 | calib-certgate | 1501 | 0/5 | 1.4 | 14.0 |
| EB3 | calib-crisp-design | 14819 | 0/5 | 47.7 | 85.3 |
| EB3 | calib-crisp-posthoc100 | 1201 | 0/5 | 7.0 | 36.2 |
| EB3 | calib-crisp-design-schema | 2483 | 0/5 | 14.5 | 42.7 |
| EB3 | calib-crisp-posthoc100-schema | 2484 | 0/5 | 19.5 | 48.8 |
| EB3 | nodesc-certgate | 649 | 0/5 | 1.0 | 10.3 |
| EB3 | nodesc-crisp-design | 3104 | 0/5 | 19.7 | 43.9 |
| EB3 | nodesc-crisp-posthoc100 | 1121 | 0/5 | 6.4 | 28.5 |
| EB3 | calib-replay | 1022 | 0/5 | 1.0 | 15.0 |
| EB3 | calib-derpp | 1021 | 0/5 | 1.2 | 13.0 |
| EB3 | calib-ridge | 1018 | 0/5 | 0.1 | 9.6 |
| EB3 | calib-ridge_disc | 1018 | 0/5 | 0.1 | 9.0 |
| EB3 | calib-knn | 1021 | 0/5 | 0.0 | 15.8 |
| EB3 | calib-fresh | 76 | 0/5 | 0.8 | 14.4 |
| EB3 | calib-joint | 308 | 0/5 | 11.7 | 25.9 |
| EB3 | calib-rex0 | 990 | 0/5 | 0.8 | 14.4 |
| EB3 | calib-rexc | 511 | 0/5 | 1.6 | 17.1 |
| EB3 | calib-v0p | 1166 | 0/5 | 1.9 | 18.9 |
| EB3 | calib-v1 | 7058 | 0/5 | 11.8 | 46.8 |
| EB3 | calib-v0p_schema | 7919 | 0/5 | 19.7 | 48.3 |
| EB3 | calib-v1_schema | 12475 | 0/5 | 60.8 | 116.6 |
| EB3 | calib-v1-routoff | 9532 | 0/5 | 15.2 | 55.0 |
| EB3 | nodesc-replay | 1022 | 0/5 | 1.1 | 15.4 |
| EB3 | nodesc-derpp | 1021 | 0/5 | 1.3 | 14.5 |
| EB3 | nodesc-ridge | 1018 | 0/5 | 0.1 | 8.2 |
| EB3 | nodesc-ridge_disc | 1018 | 0/5 | 0.2 | 9.4 |
| EB3 | nodesc-knn | 1021 | 0/5 | 0.0 | 14.2 |
| EB3 | nodesc-rex0 | 990 | 0/5 | 1.0 | 16.4 |
| EB3 | nodesc-rexc | 595 | 0/5 | 3.1 | 17.3 |
| EB3 | nodesc-v0p | 1104 | 0/5 | 1.8 | 17.2 |
| EB3 | nodesc-v1 | 1481 | 0/5 | 8.6 | 36.6 |
| EB3 | nodesc-v0p_schema | 1104 | 0/5 | 1.7 | 17.4 |
| EB3 | nodesc-v1_schema | 392 | 0/5 | 6.1 | 27.6 |
| EB4 | calib-replay | 1022 | 0/5 | 1.4 | 14.1 |
| EB4 | calib-derpp | 1022 | 0/5 | 1.7 | 13.9 |
| EB4 | calib-ridge | 1021 | 0/5 | 0.2 | 8.4 |
| EB4 | calib-ridge_disc | 1021 | 0/5 | 0.2 | 8.2 |
| EB4 | calib-knn | 1019 | 0/5 | 0.0 | 10.3 |
| EB4 | calib-fresh | 82 | 0/5 | 1.1 | 14.7 |
| EB4 | calib-joint | 476 | 0/5 | 21.4 | 34.6 |
| EB4 | calib-rex0 | 990 | 0/5 | 1.3 | 15.9 |
| EB4 | calib-rexc | 519 | 0/5 | 1.6 | 15.9 |
| EB4 | calib-v0p | 1908 | 0/5 | 4.1 | 19.8 |
| EB4 | calib-v1 | 2591 | 0/5 | 11.7 | 50.6 |
| EB4 | calib-v0p_schema | 1661 | 0/5 | 3.9 | 30.5 |
| EB4 | calib-v1_schema | 9596 | 0/5 | 27.2 | 76.6 |
| EB4 | calib-mech-layout | 1501 | 2/5 | 7.6 | 44.8 |
| EB4 | calib-mech-nolayout | 4423 | 0/5 | 18.4 | 35.8 |
| EB4 | calib-v1-routoff | 11664 | 0/5 | 21.2 | 65.5 |
| EB4 | nocue-replay | 1018 | 0/5 | 1.3 | 12.9 |
| EB4 | nocue-derpp | 1021 | 0/5 | 1.8 | 14.7 |
| EB4 | nocue-ridge | 1021 | 0/5 | 0.2 | 8.3 |
| EB4 | nocue-ridge_disc | 1021 | 0/5 | 0.2 | 7.9 |
| EB4 | nocue-knn | 1021 | 0/5 | 0.0 | 10.2 |
| EB4 | nocue-rex0 | 990 | 0/5 | 1.3 | 15.7 |
| EB4 | nocue-rexc | 521 | 0/5 | 1.6 | 15.7 |
| EB4 | nocue-v0p | 1730 | 0/5 | 3.5 | 17.5 |
| EB4 | nocue-v1 | 701 | 0/5 | 6.9 | 32.7 |
| EB4 | nocue-v0p_schema | 1661 | 0/5 | 3.5 | 27.6 |
| EB4 | nocue-v1_schema | 8144 | 0/5 | 24.6 | 64.2 |
| EB4 | nocue-mech-layout | 1316 | 5/5 | 6.7 | 17.1 |
| EB4 | nocue-mech-nolayout | 2991 | 2/5 | 10.8 | 24.0 |
| EB5 | history-replay | 1022 | 0/5 | 2.5 | 13.8 |
| EB5 | history-derpp | 1022 | 0/5 | 3.9 | 15.1 |
| EB5 | history-ridge | 1021 | 0/5 | 0.3 | 7.1 |
| EB5 | history-ridge_disc | 1021 | 0/5 | 0.3 | 7.3 |
| EB5 | history-knn | 1019 | 0/5 | 0.0 | 3.2 |
| EB5 | history-fresh | 238 | 0/5 | 2.3 | 14.1 |
| EB5 | history-joint | 824 | 0/5 | 12.6 | 24.3 |
| EB5 | history-rex0 | 991 | 0/5 | 2.9 | 14.1 |
| EB5 | history-rexc | 525 | 0/5 | 3.4 | 15.0 |
| EB5 | history-v0p | 699 | 0/5 | 2.7 | 13.8 |
| EB5 | history-v1 | 1016 | 0/5 | 16.5 | 29.3 |
| EB5 | history-mech-nolayout | 2650 | 2/5 | 9.7 | 14.7 |
| EB5 | history-v1-routoff | 7499 | 0/5 | 26.4 | 38.4 |
| EB5 | indist-replay | 1018 | 0/5 | 2.9 | 14.8 |
| EB5 | indist-derpp | 1021 | 0/5 | 3.8 | 14.3 |
| EB5 | indist-ridge | 1021 | 0/5 | 0.3 | 6.7 |
| EB5 | indist-ridge_disc | 1021 | 0/5 | 0.2 | 6.0 |
| EB5 | indist-knn | 1017 | 0/5 | 0.1 | 2.4 |
| EB5 | indist-rex0 | 990 | 0/5 | 2.8 | 13.9 |
| EB5 | indist-rexc | 490 | 0/5 | 3.7 | 16.1 |
| EB5 | indist-v0p | 574 | 0/5 | 2.1 | 11.8 |
| EB5 | indist-v1 | 622 | 0/5 | 11.0 | 21.0 |
| EB5 | indist-mech-nolayout | 556 | 5/5 | 3.6 | 7.8 |
| EB6 | calib-replay | 1022 | 0/5 | 0.8 | 13.5 |
| EB6 | calib-derpp | 1021 | 0/5 | 3.7 | 16.7 |
| EB6 | calib-ridge | 1018 | 0/5 | 0.4 | 9.4 |
| EB6 | calib-ridge_disc | 1018 | 0/5 | 0.4 | 9.2 |
| EB6 | calib-knn | 1021 | 0/5 | 0.1 | 7.1 |
| EB6 | calib-fresh | 209 | 0/5 | 2.0 | 15.6 |
| EB6 | calib-joint | 322 | 0/5 | 2.9 | 16.5 |
| EB6 | calib-rex0 | 990 | 0/5 | 1.3 | 15.5 |
| EB6 | calib-rexc | 625 | 0/5 | 4.4 | 19.5 |
| EB6 | calib-v0p | 1127 | 0/5 | 3.2 | 15.5 |
| EB6 | calib-v1 | 3518 | 0/5 | 25.0 | 45.2 |
| EB6 | calib-mech-nolayout | 1291 | 5/5 | 7.5 | 15.7 |
| EB6 | calib-v1-routoff | 3518 | 0/5 | 24.8 | 44.4 |
| EB6 | calib-rexc-design | 626 | 0/5 | 2.6 | 15.2 |
| EB7 | zero-certgate | 84 | 0/5 | 0.5 | 5.8 |
| EB7 | zero-crisp-design | 17007 | 0/5 | 82.7 | 93.5 |
| EB7 | zero-crisp-posthoc100 | 315 | 0/5 | 3.8 | 7.7 |
| EB7 | overlap-certgate | 169 | 0/5 | 0.7 | 6.9 |
| EB7 | overlap-crisp-design | 16333 | 0/5 | 77.8 | 88.2 |
| EB7 | overlap-crisp-posthoc100 | 448 | 0/5 | 18.8 | 23.0 |
| EB7 | zero-replay | 1018 | 0/5 | 1.6 | 14.2 |
| EB7 | zero-derpp | 1021 | 0/5 | 2.1 | 13.7 |
| EB7 | zero-ridge | 1021 | 0/5 | 0.2 | 7.5 |
| EB7 | zero-ridge_disc | 1021 | 0/5 | 0.2 | 6.9 |
| EB7 | zero-knn | 1017 | 0/5 | 0.0 | 7.9 |
| EB7 | zero-fresh | 73 | 0/5 | 1.1 | 12.7 |
| EB7 | zero-joint | 270 | 0/5 | 12.6 | 24.4 |
| EB7 | zero-rex0 | 990 | 0/5 | 1.5 | 14.8 |
| EB7 | zero-rexc | 489 | 0/5 | 2.3 | 15.6 |
| EB7 | zero-v0p | 563 | 0/5 | 1.1 | 11.8 |
| EB7 | zero-v1 | 29587 | 0/5 | 39.1 | 65.4 |
| EB7 | zero-v1-routoff | 29588 | 0/5 | 36.3 | 60.9 |
| EB7 | overlap-replay | 1018 | 0/5 | 1.5 | 13.0 |
| EB7 | overlap-derpp | 1021 | 0/5 | 2.0 | 12.6 |
| EB7 | overlap-ridge | 1021 | 0/5 | 0.2 | 7.1 |
| EB7 | overlap-ridge_disc | 1021 | 0/5 | 0.2 | 7.4 |
| EB7 | overlap-knn | 1017 | 0/5 | 0.0 | 8.6 |
| EB7 | overlap-rex0 | 990 | 0/5 | 1.3 | 13.2 |
| EB7 | overlap-rexc | 489 | 0/5 | 2.3 | 14.9 |
| EB7 | overlap-v0p | 563 | 0/5 | 1.2 | 12.8 |
| EB7 | overlap-v1 | 23538 | 0/5 | 28.4 | 50.4 |
| EB8 | h1000-replay | 1018 | 0/5 | 16.4 | 30.2 |
| EB8 | h1000-derpp | 1022 | 0/5 | 20.8 | 33.4 |
| EB8 | h1000-ridge | 1021 | 0/5 | 1.8 | 11.3 |
| EB8 | h1000-ridge_disc | 1021 | 0/5 | 1.6 | 10.8 |
| EB8 | h1000-knn | 1020 | 0/5 | 0.4 | 134.6 |
| EB8 | h1000-fresh | 229 | 0/5 | 13.0 | 27.3 |
| EB8 | h1000-joint | 2604 | 0/5 | 46.0 | 61.9 |
| EB8 | h1000-rex0 | 993 | 0/5 | 24.7 | 39.6 |
| EB8 | h1000-rexc | 756 | 0/5 | 24.1 | 39.9 |
| EB8 | h1000-v0p | 765 | 0/5 | 9.5 | 28.2 |
| EB8 | h1000-v1 | 13013 | 0/5 | 168.8 | 230.4 |
| EB8 | h1000-v0p_schema | 11820 | 0/5 | 267.1 | 306.5 |
| EB8 | h1000-v1_schema | 185002 | 0/5 | 3729.0 | 3883.8 |
| EB8 | h1000-v1-routoff | 28226 | 0/5 | 264.2 | 325.1 |
| EB8 | h1000-rex0-gateoff | 992 | 0/5 | 20.4 | 35.7 |
| EB9 | calib-replay | 1022 | 0/5 | 2.9 | 16.2 |
| EB9 | calib-derpp | 1022 | 0/5 | 4.1 | 18.1 |
| EB9 | calib-ridge | 1018 | 0/5 | 0.3 | 8.8 |
| EB9 | calib-ridge_disc | 1018 | 0/5 | 0.3 | 8.5 |
| EB9 | calib-knn | 1019 | 0/5 | 0.0 | 57.4 |
| EB9 | calib-fresh | 86 | 0/5 | 1.8 | 14.2 |
| EB9 | calib-joint | 1149 | 0/5 | 42.4 | 56.1 |
| EB9 | calib-rex0 | 991 | 0/5 | 3.5 | 18.7 |
| EB9 | calib-rexc | 594 | 0/4 | 10.6 | 26.0 |
| EB9 | calib-v0p | 3989 | 0/5 | 11.4 | 30.8 |
| EB9 | calib-v1 | 17372 | 0/5 | 127.7 | 248.3 |
| EB9 | calib-v0p_schema | 1049 | 0/5 | 3.7 | 23.4 |
| EB9 | calib-v1_schema | 8996 | 0/5 | 59.2 | 204.3 |
| EB9 | calib-mech-layout | 11036 | 4/5 | 67.9 | 273.6 |
| EB9 | calib-mech-nolayout | 7396 | 5/5 | 57.0 | 104.4 |
| EB9 | calib-v1-routoff | 244523 | 0/5 | 429.2 | 752.0 |
| EB9 | noctx-replay | 1018 | 0/5 | 3.0 | 17.5 |
| EB9 | noctx-derpp | 1022 | 0/5 | 4.5 | 20.1 |
| EB9 | noctx-ridge | 1018 | 0/5 | 0.3 | 9.8 |
| EB9 | noctx-ridge_disc | 1018 | 0/5 | 0.3 | 10.0 |
| EB9 | noctx-knn | 1021 | 0/5 | 0.0 | 52.1 |
| EB9 | noctx-rex0 | 990 | 0/5 | 3.3 | 19.7 |
| EB9 | noctx-rexc | 915 | 0/1 | 19.9 | 37.6 |
| EB9 | noctx-v0p | 3488 | 0/5 | 10.9 | 29.7 |
| EB9 | noctx-v1 | 4272 | 0/5 | 80.0 | 141.7 |
| EB9 | noctx-v0p_schema | 1049 | 0/5 | 3.8 | 23.7 |
| EB9 | noctx-v1_schema | 1483 | 0/5 | 63.6 | 103.7 |
| EB9 | noctx-mech-layout | 8373 | 5/5 | 46.5 | 78.4 |
| EB9 | noctx-mech-nolayout | 3617 | 5/5 | 38.3 | 71.8 |
| EB12 | 64K-replay | 63 | 0/5 | 8.6 | 18.1 |
| EB12 | 64K-derpp | 63 | 0/5 | 14.2 | 24.1 |
| EB12 | 64K-ridge | 63 | 0/5 | 0.2 | 6.6 |
| EB12 | 64K-knn | 63 | 0/5 | 0.3 | 2.8 |
| EB12 | 64K-rex0 | 32 | 0/5 | 10.4 | 21.5 |
| EB12 | 256K-replay | 255 | 0/5 | 10.0 | 20.0 |
| EB12 | 256K-derpp | 255 | 0/5 | 17.1 | 28.0 |
| EB12 | 256K-ridge | 255 | 0/5 | 0.4 | 6.5 |
| EB12 | 256K-knn | 254 | 0/5 | 0.2 | 7.5 |
| EB12 | 256K-rex0 | 224 | 0/5 | 10.1 | 20.4 |
| EB12 | 1M-replay | 1022 | 0/5 | 13.4 | 24.4 |
| EB12 | 1M-derpp | 1022 | 0/5 | 19.1 | 30.1 |
| EB12 | 1M-ridge | 1021 | 0/5 | 1.0 | 7.7 |
| EB12 | 1M-knn | 1019 | 0/5 | 0.3 | 48.1 |
| EB12 | 1M-rex0 | 993 | 0/5 | 19.6 | 29.7 |
| EB12 | 1M-rex0-gateoff | 992 | 0/5 | 19.2 | 32.2 |
| EB12 | unsized-mech-layout | 8749 | 5/5 | 86.5 | 113.8 |
| EB12 | unsized-v0p | 2246 | 0/5 | 25.3 | 39.4 |
| EB12 | unsized-v1 | 3334 | 0/5 | 130.5 | 165.1 |

## 6. E-B11 persistence, every arm (save -> SIGKILL -> fresh process -> load -> identical queries)

Every screening cell restarts its learner at the middle and final evaluation rows and continues training in the restarted process (E-B11 protocol steps 2-6; E-B11's default base E-B4 calib = R5-SCREEN-EB4). Persistent improvement = final sealed score after the restarts minus the score of the original (untrained) checkpoint, E-B4 calib. Retrieval learners (`knn`, `hashmap`) answer from stored raw samples and do not count as persistent-parametric learning (E-B11 step 4).

| arm | cells | restart checks bitwise | within tolerance | E-B4 persistent improvement |
|---|---|---|---|---|
| certgate | 20 | 20/20 | 20/20 | – |
| crisp-design | 20 | 20/20 | 20/20 | – |
| crisp-design-schema | 5 | 5/5 | 5/5 | – |
| crisp-posthoc100 | 20 | 20/20 | 20/20 | – |
| crisp-posthoc100-schema | 5 | 5/5 | 5/5 | – |
| derpp | 80 | 80/80 | 80/80 | 1.384 [1.144, 1.625] |
| fresh | 40 | 40/40 | 40/40 | 0.026 [-0.257, 0.309] |
| joint | 40 | 40/40 | 40/40 | 1.421 [1.186, 1.656] |
| knn (retrieval) | 80 | 80/80 | 80/80 | 0.722 [0.661, 0.782] |
| mech-layout | 25 | 25/25 | 25/25 | 1.050 [0.976, 1.125] |
| mech-nolayout | 35 | 35/35 | 35/35 | -0.199 [-0.491, 0.094] |
| replay | 80 | 80/80 | 80/80 | 1.428 [1.199, 1.658] |
| rex0 | 80 | 80/80 | 80/80 | 0.819 [0.747, 0.890] |
| rex0-gateoff | 10 | 10/10 | 10/10 | – |
| rexc | 60 | 60/60 | 60/60 | 0.819 [0.747, 0.890] |
| rexc-design | 5 | 5/5 | 5/5 | – |
| ridge | 80 | 80/80 | 80/80 | 0.752 [0.664, 0.839] |
| ridge_disc | 65 | 65/65 | 65/65 | 0.707 [0.617, 0.798] |
| v0p | 70 | 70/70 | 70/70 | 0.706 [0.616, 0.796] |
| v0p_schema | 35 | 35/35 | 35/35 | 0.280 [0.155, 0.406] |
| v1 | 70 | 70/70 | 70/70 | 0.799 [0.710, 0.887] |
| v1-routoff | 40 | 40/40 | 40/40 | 0.431 [0.234, 0.628] |
| v1_schema | 35 | 35/35 | 35/35 | 0.823 [0.578, 1.068] |

## 7. Provenance

- Manifests (registered before running, hash-chained in experiments/REGISTRY.jsonl): R5-SCREEN-EB1, R5-SCREEN-EB12, R5-SCREEN-EB3, R5-SCREEN-EB3-IMPLB, R5-SCREEN-EB4, R5-SCREEN-EB5, R5-SCREEN-EB6, R5-SCREEN-EB7, R5-SCREEN-EB7-IMPLB, R5-SCREEN-EB8, R5-SCREEN-EB9; tuning: R5-TUNE-EB{1,3,4,5,6,7,8,9}.
- Generator: reviews/R5/make_report.py; metrics: experiments/R5-PLAN/famx.py; prediction readings: reviews/R5/prediction_rules.py; per-seed data: reviews/R5/report_data/; figures: reviews/R5/figures/.
