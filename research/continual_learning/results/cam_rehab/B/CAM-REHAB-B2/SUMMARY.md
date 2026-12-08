# CAM-REHAB-B2 summary (evidence-aware updates)

KL = mean KL(p_true || p_hat) of the world head on the evaluator panel (nats; lower is better). d_kl = change of KL caused by one update (negative = the update improved held-out verified predictions). Intervals: 95% t across seeds; 'paired' = per-seed difference to `cam`.

SGD learning rate from the pre-registered pilot (seed 99): 0.1 (final KL by lr: {'0.01': 0.2994, '0.03': 0.2977, '0.1': 0.2968, '0.3': 0.3683})

## Regime `sparse`

| strategy | final KL | paired KL - cam | regret | value top-1 agree | skip fraction | updates (V / B / Z) | step-length share V / B / Z | core stable rank init -> final |
|---|---|---|---|---|---|---|---|---|
| cam | 0.2280 [0.2088, 0.2472] (n=5) | - | 0.342 [0.320, 0.364] (n=5) | 0.212 [0.134, 0.291] (n=5) | 0.00 [0.00, 0.00] (n=5) | 925 / 3190 / 0 | 0.32 / 0.68 / 0.00 | 15.5 -> 11.7 |
| gate_info | 0.2286 [0.2122, 0.2450] (n=5) | 0.0006 [-0.0024, 0.0036] (n=5) | 0.359 [0.308, 0.409] (n=5) | 0.179 [0.126, 0.233] (n=5) | 0.73 [0.56, 0.91] (n=5) | 1093 / 3022 / 0 | 1.00 / 0.00 / 0.00 | 15.5 -> 14.0 |
| gate_gradnorm | 0.2314 [0.2161, 0.2466] (n=5) | 0.0034 [-0.0011, 0.0079] (n=5) | 0.359 [0.304, 0.415] (n=5) | 0.221 [0.191, 0.250] (n=5) | 0.72 [0.48, 0.96] (n=5) | 2111 / 2004 / 0 | 0.79 / 0.21 / 0.00 | 15.5 -> 14.5 |
| scale_lr_info | 0.2288 [0.2126, 0.2451] (n=5) | 0.0008 [-0.0029, 0.0046] (n=5) | 0.366 [0.320, 0.411] (n=5) | 0.204 [0.193, 0.216] (n=5) | 0.00 [0.00, 0.00] (n=5) | 1127 / 2988 / 0 | 0.84 / 0.16 / 0.00 | 15.5 -> 14.4 |
| weight_targets | 0.2417 [0.2207, 0.2627] (n=5) | 0.0137 [0.0024, 0.0251] (n=5) | 0.358 [0.320, 0.396] (n=5) | 0.233 [0.155, 0.312] (n=5) | 0.00 [0.00, 0.00] (n=5) | 758 / 3357 / 0 | 0.29 / 0.71 / 0.00 | 15.5 -> 11.0 |
| sgd | 0.2413 [0.2041, 0.2785] (n=5) | 0.0133 [-0.0129, 0.0395] (n=5) | 0.368 [0.330, 0.406] (n=5) | 0.208 [0.110, 0.307] (n=5) | 0.00 [0.00, 0.00] (n=5) | 908 / 3207 / 0 | 0.78 / 0.22 / 0.00 | 15.5 -> 15.6 |
| verified_only | 0.2317 [0.2133, 0.2501] (n=5) | 0.0037 [-0.0006, 0.0080] (n=5) | 0.369 [0.320, 0.417] (n=5) | 0.212 [0.138, 0.287] (n=5) | 0.00 [0.00, 0.00] (n=5) | 275 / 0 / 0 | 1.00 / 0.00 / 0.00 | 15.5 -> 15.6 |

### Per-update held-out effect by target class (applied updates of each strategy)

| strategy | class | n applied | mean d_kl x1e4 (per-seed means, 95% CI) | fraction improving | sum d_kl |
|---|---|---|---|---|---|
| cam | verified | 925 | -2.312 [-4.076, -0.548] (n=5) | 0.67 | -0.0406 [-0.0650, -0.0161] (n=5) |
| cam | bootstrapped | 3190 | -0.228 [-0.376, -0.079] (n=5) | 0.61 | -0.0149 [-0.0249, -0.0049] (n=5) |
| gate_gradnorm | verified | 808 | -3.652 [-6.248, -1.056] (n=5) | 0.79 | -0.0503 [-0.0742, -0.0264] (n=5) |
| gate_gradnorm | bootstrapped | 351 | -0.287 [-0.621, 0.046] (n=5) | 0.71 | -0.0018 [-0.0042, 0.0007] (n=5) |
| gate_info | verified | 1093 | -2.900 [-4.937, -0.863] (n=5) | 0.75 | -0.0549 [-0.0809, -0.0289] (n=5) |
| scale_lr_info | verified | 1127 | -2.506 [-4.203, -0.808] (n=5) | 0.78 | -0.0508 [-0.0763, -0.0253] (n=5) |
| scale_lr_info | bootstrapped | 2988 | -0.062 [-0.085, -0.040] (n=5) | 0.84 | -0.0038 [-0.0058, -0.0019] (n=5) |
| sgd | verified | 908 | -1.990 [-4.482, 0.502] (n=5) | 0.52 | -0.0359 [-0.0710, -0.0007] (n=5) |
| sgd | bootstrapped | 3207 | -0.096 [-0.339, 0.146] (n=5) | 0.58 | -0.0061 [-0.0231, 0.0108] (n=5) |
| verified_only | verified | 275 | -9.411 [-14.010, -4.811] (n=5) | 0.99 | -0.0518 [-0.0771, -0.0265] (n=5) |
| weight_targets | verified | 758 | -1.792 [-3.261, -0.323] (n=5) | 0.59 | -0.0281 [-0.0494, -0.0068] (n=5) |
| weight_targets | bootstrapped | 3357 | -0.202 [-0.313, -0.092] (n=5) | 0.58 | -0.0136 [-0.0212, -0.0061] (n=5) |

### Target-level classes (all learning updates, summed over seeds) and paired comparisons

| strategy | targets V / B / Z | paired final core stable rank - cam |
|---|---|---|
| cam | 7474 / 21886 / 7840 | - |
| gate_gradnorm | 12581 / 22002 / 2617 | 2.81 [1.71, 3.91] (n=5) |
| gate_info | 10258 / 21893 / 5049 | 2.29 [1.17, 3.40] (n=5) |
| scale_lr_info | 9115 / 21985 / 6100 | 2.77 [1.73, 3.81] (n=5) |
| sgd | 8039 / 21998 / 7163 | 3.87 [2.59, 5.15] (n=5) |
| verified_only | 4976 / 1504 / 0 | 3.96 [2.47, 5.44] (n=5) |
| weight_targets | 6398 / 22081 / 8721 | -0.72 [-1.45, 0.00] (n=5) |

Paired final KL gate_gradnorm - gate_info: 0.0028 [0.0006, 0.0049] (n=5)

### On the ungated `cam` trajectory: updates each gating rule would discard

Information rule: mean verified information < tau = 1e-3 nats. Gradient rule: gradient norm below the quantile that discards the same number of updates. Spearman rho: information vs d_kl.

| seed | n updates | discarded | Jaccard(info, grad) | mean d_kl x1e4 of info-discarded | of grad-discarded | of kept-by-info | rho(info, d_kl) | rho(grad norm, d_kl) |
|---|---|---|---|---|---|---|---|---|
| 0 | 823 | 691 | 0.95 | -0.210 | -0.242 | -4.287 | -0.424 | -0.403 |
| 1 | 823 | 710 | 0.97 | -0.173 | -0.169 | -0.561 | -0.345 | -0.318 |
| 2 | 823 | 679 | 0.94 | -0.369 | -0.362 | -3.028 | -0.219 | -0.168 |
| 3 | 823 | 600 | 0.82 | -0.318 | -0.398 | -2.116 | -0.086 | -0.064 |
| 4 | 823 | 510 | 0.65 | -0.068 | -0.136 | -1.567 | -0.162 | -0.099 |

## Regime `dense`

| strategy | final KL | paired KL - cam | regret | value top-1 agree | skip fraction | updates (V / B / Z) | step-length share V / B / Z | core stable rank init -> final |
|---|---|---|---|---|---|---|---|---|
| cam | 0.2352 [0.2212, 0.2493] (n=5) | - | 0.342 [0.270, 0.415] (n=5) | 0.225 [0.147, 0.303] (n=5) | 0.00 [0.00, 0.00] (n=5) | 3990 / 125 / 0 | 0.98 / 0.02 / 0.00 | 15.5 -> 10.0 |
| gate_info | 0.2353 [0.2212, 0.2495] (n=5) | 0.0001 [-0.0001, 0.0002] (n=5) | 0.338 [0.270, 0.405] (n=5) | 0.221 [0.134, 0.308] (n=5) | 0.03 [0.00, 0.05] (n=5) | 3997 / 118 / 0 | 1.00 / 0.00 / 0.00 | 15.5 -> 10.1 |
| scale_lr_info | 0.2385 [0.2281, 0.2490] (n=5) | 0.0033 [-0.0012, 0.0077] (n=5) | 0.376 [0.281, 0.470] (n=5) | 0.196 [0.136, 0.255] (n=5) | 0.00 [0.00, 0.00] (n=5) | 4083 / 32 / 0 | 1.00 / 0.00 / 0.00 | 15.5 -> 10.5 |
| sgd | 0.2494 [0.2244, 0.2743] (n=5) | 0.0141 [-0.0014, 0.0297] (n=5) | 0.384 [0.334, 0.433] (n=5) | 0.187 [0.156, 0.219] (n=5) | 0.00 [0.00, 0.00] (n=5) | 3969 / 146 / 0 | 0.97 / 0.03 / 0.00 | 15.5 -> 14.2 |

### Per-update held-out effect by target class (applied updates of each strategy)

| strategy | class | n applied | mean d_kl x1e4 (per-seed means, 95% CI) | fraction improving | sum d_kl |
|---|---|---|---|---|---|
| cam | verified | 3990 | -0.602 [-0.896, -0.308] (n=5) | 0.57 | -0.0478 [-0.0705, -0.0251] (n=5) |
| cam | bootstrapped | 125 | -0.150 [-0.347, 0.047] (n=5) | 0.58 | -0.0004 [-0.0011, 0.0003] (n=5) |
| gate_info | verified | 3997 | -0.604 [-0.900, -0.309] (n=5) | 0.57 | -0.0481 [-0.0709, -0.0252] (n=5) |
| scale_lr_info | verified | 4083 | -0.551 [-0.808, -0.293] (n=5) | 0.56 | -0.0449 [-0.0657, -0.0241] (n=5) |
| scale_lr_info | bootstrapped | 32 | -0.008 [-0.019, 0.002] (n=5) | 0.81 | -0.0000 [-0.0000, 0.0000] (n=5) |
| sgd | verified | 3969 | -0.514 [-0.993, -0.034] (n=5) | 0.50 | -0.0405 [-0.0782, -0.0027] (n=5) |
| sgd | bootstrapped | 146 | 1.695 [-2.151, 5.541] (n=5) | 0.45 | 0.0064 [-0.0014, 0.0143] (n=5) |

### Target-level classes (all learning updates, summed over seeds) and paired comparisons

| strategy | targets V / B / Z | paired final core stable rank - cam |
|---|---|---|
| cam | 22532 / 12382 / 2286 | - |
| gate_info | 22654 / 12366 / 2180 | 0.01 [-0.02, 0.04] (n=5) |
| scale_lr_info | 24727 / 11644 / 829 | 0.50 [0.32, 0.69] (n=5) |
| sgd | 22570 / 12251 / 2379 | 4.17 [3.79, 4.54] (n=5) |

### On the ungated `cam` trajectory: updates each gating rule would discard

Information rule: mean verified information < tau = 1e-3 nats. Gradient rule: gradient norm below the quantile that discards the same number of updates. Spearman rho: information vs d_kl.

| seed | n updates | discarded | Jaccard(info, grad) | mean d_kl x1e4 of info-discarded | of grad-discarded | of kept-by-info | rho(info, d_kl) | rho(grad norm, d_kl) |
|---|---|---|---|---|---|---|---|---|
| 0 | 823 | 47 | 0.02 | -0.284 | -1.002 | -0.795 | -0.192 | -0.054 |
| 1 | 823 | 10 | 0.00 | -0.318 | -0.188 | -0.202 | -0.250 | -0.132 |
| 2 | 823 | 38 | 0.03 | -0.007 | -0.782 | -0.755 | -0.297 | 0.015 |
| 3 | 823 | 18 | 0.00 | 0.033 | -0.979 | -0.657 | -0.109 | -0.063 |
| 4 | 823 | 12 | 0.09 | -0.174 | -0.574 | -0.599 | -0.189 | -0.077 |

