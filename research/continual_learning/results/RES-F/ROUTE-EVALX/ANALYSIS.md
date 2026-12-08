# RES-F-ROUTE-EVALX: routers under the independent separate-process evaluator (task-free) [EMP-ours]

clr.evalx: learner in a separate process (uid-isolated), no end_task, randomised mixed-context batches plus single-sample re-queries, canaries, purity probe, kill-and-restart persistence at mid and final rows, fresh-learner reference. 'harness' = the in-process RES-F-ROUTE value for the same (episode, router, seed); on E6 both are means over revised cells and are not comparable across protocols.

| episode | router | seed | evalx final sealed R² | harness | C forgetting mean | F current / recurring-old | restart bitwise | single vs mixed max abs (rows bitwise) | flags |
|---|---|---|---|---|---|---|---|---|---|
| E5-history | bayes | 0 | 0.975 | 0.975 | 0.0013 | 0.902 / – | True | 1.6e-15 (0) | none |
| E5-history | bayes | 1 | 0.990 | 0.990 | 0.0005 | 0.984 / – | True | 6.7e-16 (0) | none |
| E5-history | global | 0 | 0.069 | 0.069 | 0.1006 | -0.170 / – | True | 2.7e-15 (0) | forgetting_above_L3, no_acquisition, routing_impure |
| E5-history | global | 1 | -0.067 | -0.067 | 0.1128 | -0.278 / – | True | 4.0e-15 (0) | forgetting_above_L3, no_acquisition, routing_impure |
| E5-history | prederr | 0 | 0.887 | 0.887 | 0.0044 | 0.728 / – | True | 6.7e-16 (0) | plasticity_below_fresh |
| E5-history | prederr | 1 | 0.981 | 0.981 | 0.0004 | 0.957 / – | True | 4.4e-16 (0) | none |
| E5-history | protected | 0 | 0.972 | 0.972 | 0.0 | 0.891 / – | True | 1.3e-15 (0) | none |
| E5-history | protected | 1 | 0.988 | 0.988 | 0.0 | 0.980 / – | True | 1.1e-15 (0) | none |
| E5-history | unc | 0 | 0.975 | 0.975 | 0.0013 | 0.902 / – | True | 1.1e-15 (0) | none |
| E5-history | unc | 1 | 0.990 | 0.990 | 0.0005 | 0.984 / – | True | 2.7e-15 (0) | none |
| E6-calib | bayes | 0 | -0.016 | -0.016 | None | 0.988 / -0.438 | True | 1.8e-15 (0) | no_acquisition, routing_impure |
| E6-calib | bayes | 1 | 0.035 | 0.035 | None | 0.988 / -0.380 | True | 1.6e-15 (0) | no_acquisition, routing_impure |
| E6-calib | global | 0 | 0.012 | 0.012 | None | 0.402 / 0.061 | True | 3.7e-15 (0) | plasticity_below_fresh, routing_impure |
| E6-calib | global | 1 | 0.321 | 0.321 | None | 0.423 / 0.300 | True | 4.3e-15 (0) | plasticity_below_fresh, routing_impure |
| E6-calib | prederr | 0 | -0.028 | -0.028 | None | 0.980 / -0.452 | True | 1.3e-15 (0) | no_acquisition, routing_impure |
| E6-calib | prederr | 1 | 0.023 | 0.023 | None | 0.988 / -0.405 | True | 1.4e-15 (0) | no_acquisition, routing_impure |
| E6-calib | protected | 0 | -0.020 | -0.020 | None | 0.987 / -0.442 | True | 1.3e-15 (0) | no_acquisition, routing_impure |
| E6-calib | protected | 1 | 0.029 | 0.029 | None | 0.988 / -0.387 | True | 1.8e-15 (0) | no_acquisition, routing_impure |
| E6-calib | unc | 0 | -0.016 | -0.016 | None | 0.988 / -0.438 | True | 1.4e-15 (0) | no_acquisition, routing_impure |
| E6-calib | unc | 1 | 0.035 | 0.035 | None | 0.988 / -0.380 | True | 1.8e-15 (0) | no_acquisition, routing_impure |
