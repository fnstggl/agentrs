# CAM-REHAB-B5 summary (fresh-process persistence, retrieval disabled)

Process 1 trained, saved and was SIGKILLed; process 2 (fresh interpreter, different initial values, empty experience store) loaded the state through the audited restore pathway.

| seed | train rc | all predictions bitwise | full state digest equal | restore logged | store records in eval process |
|---|---|---|---|---|---|
| 0 | -9 | True | True | True | 0 |
| 1 | -9 | True | True | True | 0 |
| 2 | -9 | True | True | True | 0 |

| condition (fresh process) | world KL | world regret | fast-layer MSE | analytic-head MSE |
|---|---|---|---|---|
| restored | 0.2571 [0.2362, 0.2779] (n=3) | 0.363 [0.340, 0.386] (n=3) | 1.738 [-0.093, 3.570] (n=3) | 1.471 [0.538, 2.404] (n=3) |
| initial_parameters | 0.2897 [0.2489, 0.3305] (n=3) | 0.394 [0.345, 0.444] (n=3) | 1.892 [0.986, 2.798] (n=3) | 1.892 [0.986, 2.798] (n=3) |
| world_head_reset | 0.2676 [0.2347, 0.3004] (n=3) | 0.360 [0.339, 0.380] (n=3) | 1.738 [-0.093, 3.570] (n=3) | 1.471 [0.538, 2.404] (n=3) |
| experiential_reset | 0.2676 [0.2441, 0.2910] (n=3) | 0.372 [0.358, 0.385] (n=3) | 1.891 [0.435, 3.348] (n=3) | 1.471 [0.538, 2.404] (n=3) |
| analytic_stats_reset | 0.2571 [0.2362, 0.2779] (n=3) | 0.363 [0.340, 0.386] (n=3) | 1.738 [-0.093, 3.570] (n=3) | 1.892 [0.986, 2.798] (n=3) |
| cam_warm_start_fast_reset | 0.2571 [0.2362, 0.2779] (n=3) | 0.363 [0.340, 0.386] (n=3) | 1.886 [0.984, 2.789] (n=3) | 1.471 [0.538, 2.404] (n=3) |

| paired difference (ablation - restored) | world KL | fast MSE | analytic MSE |
|---|---|---|---|
| initial_parameters | 0.0326 [0.0040, 0.0612] (n=3) | 0.154 [-1.463, 1.770] (n=3) | 0.421 [-0.505, 1.347] (n=3) |
| world_head_reset | 0.0105 [-0.0016, 0.0226] (n=3) | 0.000 [0.000, 0.000] (n=3) | 0.000 [0.000, 0.000] (n=3) |
| experiential_reset | 0.0105 [0.0025, 0.0185] (n=3) | 0.153 [-0.270, 0.576] (n=3) | 0.000 [0.000, 0.000] (n=3) |
| analytic_stats_reset | 0.0000 [0.0000, 0.0000] (n=3) | 0.000 [0.000, 0.000] (n=3) | 0.421 [-0.505, 1.347] (n=3) |
| cam_warm_start_fast_reset | 0.0000 [0.0000, 0.0000] (n=3) | 0.148 [-1.464, 1.760] (n=3) | 0.000 [0.000, 0.000] (n=3) |

## Negative control and continuation after the restart (amendment 1)

| seed | one-ulp corrupted state refused | restart vs never-restarted twin: differing entries | CAM-semantics restart vs twin: differing entries | CAM-semantics world KL - twin | fast MSE - twin |
|---|---|---|---|---|---|
| 0 | True | 1 (rng:torch) | 209 (aux:anchors, aux:fast, buffer:model.normaliser.scale, opt:experiential) | -0.00058 | +0.2184 |
| 1 | True | 1 (rng:torch) | 209 (aux:anchors, aux:fast, buffer:model.normaliser.scale, opt:experiential) | -0.00066 | -0.1315 |
| 2 | True | 1 (rng:torch) | 209 (aux:anchors, aux:fast, buffer:model.normaliser.scale, opt:experiential) | +0.00367 | +0.1418 |
