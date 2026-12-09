# CAM-REHAB-B3 summary (persistent analytic head across warm starts)

MSE of the predicted mean vs the true noise-free real outcome on the evaluator panel (lower is better); 'loss at warm start' = MSE right after warm start r minus MSE at the end of run r-1 (mean over the 4 warm starts of each seed). Intervals: 95% t across seeds.

| head | final MSE | final NLL | loss at warm start (MSE) | paired final MSE - cam_fast |
|---|---|---|---|---|
| cam_fast | n/a | n/a | n/a | - |
| cam_fast_persist | n/a | n/a | n/a | n/a |
| suffstat_online | n/a | n/a | n/a | n/a |
| analytic_v0_reset | n/a | n/a | n/a | n/a |
| analytic_v0 | n/a | n/a | n/a | n/a |
| analytic_reversion | n/a | n/a | n/a | n/a |

| paired comparison (final MSE, A - B) | 95% CI |
|---|---|
| analytic_reversion - suffstat_online | n/a |
| analytic_reversion - analytic_v0 | n/a |
| analytic_v0 - analytic_v0_reset | n/a |
| cam_fast_persist - cam_fast | n/a |

## Learning curves (per seed, end of each run)


## Exactness of analytic_v0 (float64, forgetting 1.0, frozen snapshot v0)

