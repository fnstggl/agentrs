# Eight probes pass the tolerance test. Uncertainty propagation fails its strongest control.

[Locked plan at bd4c5f2](propagate_plan.md) · [Caller](propagate_panel.cjs) · [Graph scoring](propagate.cjs) · [Contrasts](propagate_results.json) · [Checks](propagate_audit.json)

Across 96 new synthetic histories, we can cut **one component** from 128 random measurements to eight designed probes under the stated average error tolerance. Including the other component (128), the eight initial composition labels and four additional labels, that is **268 to 148** observations on a new problem. Each strategy shares eight preceding tasks costing another 2,144 observations. For the first target including this practice the count is 2,412 versus 2,292, a 5.0% reduction. This is an observation count, with no adjustment for difficulty or latency. The two variants of each new task are paired counterfactual worlds and do not share any target measurements.

## What replicated

At eight probes, the adaptive strategy passed all six required comparisons, as did the Gaussian method that only learned scales. The upper paired 95% bounds for excess mean deployment error, final error and common refit error were .00521, .00319 and .00265 on shared magnitudes, .00190, .00068 and .00171 on shifted ones for the adaptive method. The tolerance was .01 absolute MSE, substantial relative to these errors. The upper bound applies to population means under the experiment. On 6 original and 7 shifted recipients the adaptive method exceeded the full method's deployment error by more than .01. Worst excess was .149. Retain both the negative five-measurement result from [the earlier study](probe.md) and these exceptions.

### Original magnitudes

| Strategy | Mean MSE | Last MSE | Common refit | Last MSE ≤ .01 |
|---|---:|---:|---:|---:|
| 5 point | 0.02646 | 0.01552 | 0.01455 | 82/96 |
| 5 softened | 0.02475 | 0.01493 | 0.01359 | 84/96 |
| 5 misplaced uncertainty | 0.01906 | 0.00939 | 0.00884 | 88/96 |
| 5 integrated | 0.02255 | 0.01073 | 0.01016 | 85/96 |
| 5 integrated on point purchases | 0.02260 | 0.01144 | 0.01041 | 83/96 |
| 8 adaptive | 0.02259 | 0.01152 | 0.00994 | 87/96 |
| 8 learned scales | 0.01315 | 0.00847 | 0.00810 | 84/96 |
| 128 full | 0.02194 | 0.01116 | 0.00983 | 87/96 |

### Shifted magnitudes

| Strategy | Mean MSE | Last MSE | Common refit | Last MSE ≤ .01 |
|---|---:|---:|---:|---:|
| 5 point | 0.07065 | 0.04773 | 0.04501 | 64/96 |
| 5 softened | 0.06717 | 0.05037 | 0.04223 | 63/96 |
| 5 misplaced uncertainty | 0.05327 | 0.02525 | 0.02313 | 66/96 |
| 5 integrated | 0.04769 | 0.02349 | 0.02195 | 65/96 |
| 5 integrated on point purchases | 0.05729 | 0.04577 | 0.04175 | 65/96 |
| 8 adaptive | 0.04392 | 0.03002 | 0.02863 | 83/96 |
| 8 learned scales | 0.04515 | 0.03206 | 0.03077 | 79/96 |
| 128 full | 0.04807 | 0.04002 | 0.03341 | 84/96 |

Each cell averages over histories. The mean averages predictions at 8 through 12 composition observations. Last uses 12 and common refit retrains the exported graph's scalar readout at 32. The initial component fits are frozen. The five-probe marginal likelihood uses 24 samples on the 192 leading graph candidates. It retains point scores outside that shortlist.

## What failed

With five probes, averaging over plausible coefficients improved mean deployment error from .04855 to .03512, paired gain .01343 [.00494, .02456]. The gain remained .00861 [.00318, .01532] holding composition purchases fixed. Across both worlds, 128 of 960 deployed graphs and 303 of 768 purchase positions changed. But exchanging perturbation coordinates achieved .03616. The .00105 advantage over this equal-work control had interval [−.00386, .00703]. Smoothing the graph ranking by perturbation remains a plausible explanation. Four histories account for about 65% of summed gains over point estimates. Drop this approximation as a primary method. Do not credit precise uncertainty modeling.

Summed elapsed time across concurrent workers was 641 seconds preparing histories, 111 for priors and switch setup, 609 for both worlds with all arms. Within that last total, the five-probe deployment sections used 70 seconds point, 87 integrated and 89 rotated, excluding calibration, sampling and prior preparation. Pilots and verification are extra. These are uncontrolled timings. No all-in compute advantage is established.

## Stronger conventional alternatives, added after looking at the results

All use the same learned timing rules, graph search and switch estimate. Only the smooth component changes. Give ridge the correct six-term quadratic basis and compare four ways of getting eight inputs. The two designed searches use the same grid. Errors average all five deployments.

| Inputs to ridge | Original | Shifted |
|---|---:|---:|
| First eight random | .04502 | .06354 |
| Greedy integrated variance reduction | .03445 | .05966 |
| Eight points around the perimeter of a 3 by 3 grid | .01263 | .05072 |
| Points selected by learned scales | .01379 | .04897 |

The [first control](probe_ridge.json) loses to the adaptive learner with either random or greedy inputs. Yet a [fixed grid](probe_fixed.json) erased the reliable difference. Grid minus adaptive was −.00996 [−.02872, .00077] on original magnitudes and .00680 [−.00666, .02530] on shifted ones. The grid missed the .01 criterion on the shifted deployment curve because its uncertainty interval is wide. It remains a serious alternative. With the Gaussian buyer's probes held fixed, replacing learned coefficient scales with a generic ridge fit cost .00064 [−.00086, .00235] and .00382 [−.00051, .01065]. We cannot attribute the eight-measurement savings uniquely to learned inference.

Use the eight-probe learned-scale strategy as a cheap reference, and require the perimeter grid in future comparisons. Direct access to component responses is a strong assumption. The next decisive question is whether a learned procedure can identify the responsible subcomputation when measurements expose only the final output.

## Verification

Run node propagate_check.cjs with the 24 raw files in numerical order into propagate_check.jsonl, then python audit_propagate.py. The [checker](propagate_check.cjs) reproduced the baseline traces with the earlier compiler, checked the shortlist routine against sorting, verified paired perturbation lengths and fixed purchases, and rescored all exported graphs with a separate affine readout calculation. The [Python audit](audit_propagate.py) reproduced the paired comparisons. Across 50,688 numerical checks the largest difference was below 9e−16. These checks share the simulator and inference routines. The exploratory ridge runs are separate from this count.

Run node probe_ridge.cjs on the same raw files into probe_ridge.jsonl and again without arguments into probe_ridge.json. Repeat using probe_fixed in place of probe_ridge. In probe_fixed outputs, ridge means the fixed perimeter grid and scalePoints uses the Gaussian buyer's probes. Keep each JSONL in numeric block order.
