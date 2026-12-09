# CAM-REHAB-B2 summary (evidence-aware updates)

KL = mean KL(p_true || p_hat) of the world head on the evaluator panel (nats; lower is better). d_kl = change of KL caused by one update (negative = the update improved held-out verified predictions). Intervals: 95% t across seeds; 'paired' = per-seed difference to `cam`.

## Regime `sparse`

| strategy | final KL | paired KL - cam | regret | value top-1 agree | skip fraction | updates (V / B / Z) | step-length share V / B / Z | core stable rank init -> final |
|---|---|---|---|---|---|---|---|---|
| cam | 0.2572 [0.2426, 0.2718] (n=3) | - | 0.339 [0.243, 0.435] (n=3) | 0.222 [0.056, 0.389] (n=3) | 0.00 [0.00, 0.00] (n=3) | 469 / 2000 / 0 | 0.29 / 0.71 / 0.00 | 15.4 -> 12.0 |
| gate_info | 0.2613 [0.2554, 0.2672] (n=3) | 0.0041 [-0.0049, 0.0131] (n=3) | 0.384 [0.342, 0.427] (n=3) | 0.208 [0.157, 0.260] (n=3) | 0.77 [0.45, 1.09] (n=3) | 574 / 1895 / 0 | 1.00 / 0.00 / 0.00 | 15.4 -> 13.8 |
| gate_gradnorm | 0.2635 [0.2572, 0.2697] (n=3) | 0.0063 [-0.0093, 0.0219] (n=3) | 0.377 [0.330, 0.425] (n=3) | 0.222 [0.143, 0.301] (n=3) | 0.73 [0.14, 1.32] (n=3) | 1267 / 1202 / 0 | 0.77 / 0.23 / 0.00 | 15.4 -> 14.3 |

### Per-update held-out effect by target class (applied updates of each strategy)

| strategy | class | n applied | mean d_kl x1e4 (per-seed means, 95% CI) | fraction improving | sum d_kl |
|---|---|---|---|---|---|
| cam | verified | 469 | -2.493 [-4.187, -0.799] (n=3) | 0.68 | -0.0355 [-0.0525, -0.0185] (n=3) |
| cam | bootstrapped | 2000 | -0.241 [-0.433, -0.050] (n=3) | 0.67 | -0.0164 [-0.0329, 0.0001] (n=3) |
| gate_gradnorm | verified | 423 | -3.910 [-8.479, 0.659] (n=3) | 0.77 | -0.0440 [-0.0476, -0.0403] (n=3) |
| gate_gradnorm | bootstrapped | 245 | -0.433 [-1.102, 0.235] (n=3) | 0.84 | -0.0017 [-0.0033, -0.0001] (n=3) |
| gate_info | verified | 574 | -2.955 [-6.012, 0.102] (n=3) | 0.76 | -0.0479 [-0.0513, -0.0444] (n=3) |

### Target-level classes (all learning updates, summed over seeds) and paired comparisons

| strategy | targets V / B / Z | paired final core stable rank - cam |
|---|---|---|
| cam | 4004 / 13176 / 5140 | - |
| gate_gradnorm | 7705 / 13155 / 1460 | 2.27 [0.72, 3.81] (n=3) |
| gate_info | 6019 / 13082 / 3219 | 1.77 [0.80, 2.74] (n=3) |

Paired final KL gate_gradnorm - gate_info: 0.0022 [-0.0051, 0.0095] (n=3)

### On the ungated `cam` trajectory: updates each gating rule would discard

Information rule: mean verified information < tau = 1e-3 nats. Gradient rule: gradient norm below the quantile that discards the same number of updates. Spearman rho: information vs d_kl.

| seed | n updates | discarded | Jaccard(info, grad) | mean d_kl x1e4 of info-discarded | of grad-discarded | of kept-by-info | rho(info, d_kl) | rho(grad norm, d_kl) |
|---|---|---|---|---|---|---|---|---|
| 5 | 823 | 714 | 0.97 | -0.242 | -0.241 | -2.705 | -0.407 | -0.399 |
| 6 | 823 | 575 | 0.76 | -0.164 | -0.103 | -1.731 | -0.003 | -0.028 |
| 7 | 823 | 711 | 0.97 | -0.318 | -0.311 | -3.044 | -0.291 | -0.290 |

