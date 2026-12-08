# CAM-REHAB-B3 summary (persistent analytic head across warm starts)

MSE of the predicted mean vs the true noise-free real outcome on the evaluator panel (lower is better); 'loss at warm start' = MSE right after warm start r minus MSE at the end of run r-1 (mean over the 4 warm starts of each seed). Intervals: 95% t across seeds.

| head | final MSE | final NLL | loss at warm start (MSE) | paired final MSE - cam_fast |
|---|---|---|---|---|
| cam_fast | 1.4603 [1.1300, 1.7907] (n=5) | 1.6990 [1.4901, 1.9079] (n=5) | 0.3912 [0.1329, 0.6495] (n=5) | - |
| cam_fast_persist | 1.2187 [1.0474, 1.3899] (n=5) | 1.5564 [1.4964, 1.6165] (n=5) | 0.0000 [0.0000, 0.0000] (n=5) | -0.2417 [-0.5769, 0.0935] (n=5) |
| suffstat_online | 1.2233 [1.0541, 1.3924] (n=5) | 1.5583 [1.4993, 1.6172] (n=5) | 0.0000 [0.0000, 0.0000] (n=5) | -0.2371 [-0.5791, 0.1050] (n=5) |
| analytic_v0_reset | 1.8823 [1.6120, 2.1527] (n=5) | 1.8298 [1.6831, 1.9765] (n=5) | 0.1639 [-0.0205, 0.3482] (n=5) | 0.4220 [0.3504, 0.4936] (n=5) |
| analytic_v0 | 1.4605 [1.2182, 1.7027] (n=5) | 1.6424 [1.5589, 1.7260] (n=5) | 0.0000 [0.0000, 0.0000] (n=5) | 0.0001 [-0.1271, 0.1274] (n=5) |
| analytic_reversion | 1.1487 [0.9943, 1.3032] (n=5) | 1.5546 [1.4809, 1.6284] (n=5) | -0.0620 [-0.1160, -0.0080] (n=5) | -0.3116 [-0.5644, -0.0588] (n=5) |

| paired comparison (final MSE, A - B) | 95% CI |
|---|---|
| analytic_reversion - suffstat_online | -0.0745 [-0.2551, 0.1061] (n=5) |
| analytic_reversion - analytic_v0 | -0.3117 [-0.4770, -0.1465] (n=5) |
| analytic_v0 - analytic_v0_reset | -0.4219 [-0.5053, -0.3384] (n=5) |
| cam_fast_persist - cam_fast | -0.2417 [-0.5769, 0.0935] (n=5) |

## Learning curves (per seed, end of each run)

- seed 0: cam_fast: 1.315 1.317 1.423 1.644 1.354; cam_fast_persist: 1.316 1.166 1.143 1.253 1.175; suffstat_online: 1.322 1.169 1.148 1.249 1.182; analytic_v0_reset: 1.528 1.698 2.222 1.798 1.820; analytic_v0: 1.528 1.389 1.384 1.403 1.389; analytic_reversion: 1.528 1.154 1.137 1.066 1.031
- seed 1: cam_fast: 1.676 1.607 1.728 1.348 1.374; cam_fast_persist: 1.668 1.550 1.491 1.267 1.432; suffstat_online: 1.670 1.551 1.485 1.270 1.439; analytic_v0_reset: 1.698 1.749 1.822 1.691 1.816; analytic_v0: 1.698 1.573 1.505 1.461 1.504; analytic_reversion: 1.698 1.525 1.402 1.295 1.222
- seed 2: cam_fast: 1.402 1.196 1.284 1.256 1.117; cam_fast_persist: 1.408 1.317 1.329 1.106 1.074; suffstat_online: 1.414 1.329 1.343 1.114 1.087; analytic_v0_reset: 1.507 1.322 1.346 1.400 1.591; analytic_v0: 1.507 1.362 1.296 1.231 1.162; analytic_reversion: 1.507 1.305 1.226 1.171 1.022
- seed 3: cam_fast: 1.609 1.997 1.651 1.448 1.690; cam_fast_persist: 1.608 1.771 1.452 1.338 1.146; suffstat_online: 1.496 1.718 1.385 1.354 1.146; analytic_v0_reset: 1.820 2.186 1.945 1.964 2.027; analytic_v0: 1.820 1.771 1.646 1.668 1.586; analytic_reversion: 1.820 1.563 1.366 1.419 1.311
- seed 4: cam_fast: 1.686 1.861 1.809 1.428 1.767; cam_fast_persist: 1.698 1.414 1.497 1.241 1.267; suffstat_online: 1.701 1.413 1.492 1.239 1.263; analytic_v0_reset: 1.959 2.124 1.737 1.811 2.158; analytic_v0: 1.959 1.776 1.654 1.631 1.661; analytic_reversion: 1.959 1.429 1.258 1.254 1.157

## Exactness of analytic_v0 (float64, forgetting 1.0, frozen snapshot v0)

- seed 0: n = 305 records over the lineage; max |mu - mu_joint(QR)| = 1.18e-13; vs permuted-order accumulation 1.08e-13 (bitwise equal: False); reversion versions: 5
- seed 1: n = 305 records over the lineage; max |mu - mu_joint(QR)| = 4.04e-14; vs permuted-order accumulation 3.80e-14 (bitwise equal: False); reversion versions: 5
- seed 2: n = 305 records over the lineage; max |mu - mu_joint(QR)| = 1.39e-13; vs permuted-order accumulation 1.38e-13 (bitwise equal: False); reversion versions: 5
- seed 3: n = 305 records over the lineage; max |mu - mu_joint(QR)| = 7.48e-14; vs permuted-order accumulation 6.05e-14 (bitwise equal: False); reversion versions: 5
- seed 4: n = 305 records over the lineage; max |mu - mu_joint(QR)| = 4.60e-14; vs permuted-order accumulation 5.13e-14 (bitwise equal: False); reversion versions: 5
