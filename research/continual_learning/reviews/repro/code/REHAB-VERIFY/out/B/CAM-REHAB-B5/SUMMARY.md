# CAM-REHAB-B5 summary (fresh-process persistence, retrieval disabled)

Process 1 trained, saved and was SIGKILLed; process 2 (fresh interpreter, different initial values, empty experience store) loaded the state through the audited restore pathway.

| seed | train rc | all predictions bitwise | full state digest equal | restore logged | store records in eval process |
|---|---|---|---|---|---|
| 3 | -9 | True | True | True | 0 |
| 4 | -9 | True | True | True | 0 |
| 5 | -9 | True | True | True | 0 |

| condition (fresh process) | world KL | world regret | fast-layer MSE | analytic-head MSE |
|---|---|---|---|---|
| restored | 0.2548 [0.1464, 0.3633] (n=3) | 0.355 [0.231, 0.479] (n=3) | 1.469 [1.038, 1.901] (n=3) | 1.661 [1.360, 1.961] (n=3) |
| initial_parameters | 0.3001 [0.2154, 0.3848] (n=3) | 0.366 [0.128, 0.604] (n=3) | 2.051 [1.774, 2.329] (n=3) | 2.051 [1.774, 2.329] (n=3) |
| world_head_reset | 0.2790 [0.1935, 0.3645] (n=3) | 0.378 [0.168, 0.589] (n=3) | 1.469 [1.038, 1.901] (n=3) | 1.661 [1.360, 1.961] (n=3) |
| experiential_reset | 0.2698 [0.1827, 0.3568] (n=3) | 0.326 [0.203, 0.450] (n=3) | 1.761 [1.731, 1.791] (n=3) | 1.661 [1.360, 1.961] (n=3) |
| analytic_stats_reset | 0.2548 [0.1464, 0.3633] (n=3) | 0.355 [0.231, 0.479] (n=3) | 1.469 [1.038, 1.901] (n=3) | 2.051 [1.774, 2.329] (n=3) |
| cam_warm_start_fast_reset | 0.2548 [0.1464, 0.3633] (n=3) | 0.355 [0.231, 0.479] (n=3) | 2.046 [1.767, 2.324] (n=3) | 1.661 [1.360, 1.961] (n=3) |

| paired difference (ablation - restored) | world KL | fast MSE | analytic MSE |
|---|---|---|---|
| initial_parameters | 0.0453 [0.0213, 0.0693] (n=3) | 0.582 [0.415, 0.748] (n=3) | 0.391 [0.072, 0.710] (n=3) |
| world_head_reset | 0.0242 [0.0010, 0.0474] (n=3) | 0.000 [0.000, 0.000] (n=3) | 0.000 [0.000, 0.000] (n=3) |
| experiential_reset | 0.0149 [-0.0065, 0.0364] (n=3) | 0.292 [-0.116, 0.699] (n=3) | 0.000 [0.000, 0.000] (n=3) |
| analytic_stats_reset | 0.0000 [0.0000, 0.0000] (n=3) | 0.000 [0.000, 0.000] (n=3) | 0.391 [0.072, 0.710] (n=3) |
| cam_warm_start_fast_reset | 0.0000 [0.0000, 0.0000] (n=3) | 0.576 [0.411, 0.742] (n=3) | 0.000 [0.000, 0.000] (n=3) |

## Negative control and continuation after the restart (amendment 1)

| seed | one-ulp corrupted state refused | restart vs never-restarted twin: differing entries | CAM-semantics restart vs twin: differing entries | CAM-semantics world KL - twin | fast MSE - twin |
|---|---|---|---|---|---|
| 3 | True | 1 (rng:torch) | 210 (aux:anchors, aux:fast, buffer:model.normaliser.scale, opt:experiential) | +0.00141 | +0.3386 |
| 4 | True | 1 (rng:torch) | 209 (aux:anchors, aux:fast, buffer:model.normaliser.scale, opt:experiential) | -0.00004 | +0.3870 |
| 5 | True | 1 (rng:torch) | 209 (aux:anchors, aux:fast, buffer:model.normaliser.scale, opt:experiential) | -0.00046 | +0.8558 |
