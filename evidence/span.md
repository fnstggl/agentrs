# The repair transfers to new devices, with a limit

[Locked design](span_plan.md) · [Host](span_host.cjs) · [Experiment](span_panel.cjs) · [Results](span_results.json) · [Second calculation](span_audit.json)

**The same-family replication passed. The smooth family failed.** We gave the same 96 new histories two versions of a device, one with a cornered switch and one with a smoothly varying switch. The calibration and later responses followed the corresponding law throughout. Each entry is mean squared error over new questions. Related changes average two cases per history. The final column uses all 32 observations including the earlier purchases.

| Switch and method | Initial 8 | +1 | +2 | +4 | +8 | 32 refit |
|---|---:|---:|---:|---:|---:|---:|
| Corner, original | .02058 | .01766 | .01309 | .00859 | .00798 | .00770 |
| Corner, revised | .01877 | .01591 | .01082 | .00580 | .00493 | .00467 |
| Corner, revised on original IDs | .01877 | .01582 | .01069 | .00570 | .00508 | .00456 |
| Smooth, original | .02081 | .01827 | .01453 | .00927 | .00863 | .00838 |
| Smooth, revised | .02070 | .01835 | .01431 | .00819 | .00828 | .00810 |
| Smooth, revised on original IDs | .02070 | .01821 | .01420 | .00864 | .00832 | .00806 |

## What replicated

* Corners. At 32 the gain was .00303 [.00073, .00591], 39.3% below the original error. Even after deleting the three largest gains without removing any losses, the mean gain was .00083. Median gain was only .000016. There were 54 wins and 16 ties out of 96. Individual cases under .01 error rose from 83.3% to 91.1%. Fixed purchases also passed, so the explanation does not require improved buying.
* Smooth. Gain .00028 [−.00130, .00227], median zero, 43 wins and 15 ties. Removing the three largest wins leaves a loss of .00080. Fixed purchases also failed. The .005 protection rule on stable and misleading conditions passed for both switch types. This rule permits some harm.
* Device 3153 shows the reversal clearly. Related 32-row error fell from .09980 to .00815 on corners and rose from .00155 to .02320 on the smooth twin. Fixing purchase IDs retained both effects. A blanket replacement of the old representation is unjustified. The revised search has a piecewise linear inductive bias. The experiment changed that match along with the generated observations. It does not isolate geometric mismatch from estimation errors.

## Did later evidence help more?

An [exploratory analysis](span_growth.py) subtracts the initial lead at eight from the lead at 32, resampling paired histories. On corners in this replication, .00181 of the .00303 gain was present before purchasing. The additional advantage was .00121 [.00018, .00247] and .00133 [.00037, .00254] on the original buyer's measurements. On smooth switches it was .00017 [−.00057, .00100]. In the [original study](hinge.md) the additional gain was .00148 [−.00207, .00668]. Most relative improvement was already present by 16. These are differences in error reduction under two policies. They do not separate extra fitting from the information value of fresh observations. [All paired calculations](span_growth.json).

## Limits and replay

Same source cost as before including 2,289 earlier measurements per device, eight historical tasks, component access and additional prior training. The smooth twin reuses the historical experience, smooth calibration and common exogenous draws. Each current task uses 8, 9, 10, 12, 16 or 32 observations. A cold refit keeps the final roster, source functions and prior. Summed concurrent worker time for both switch types and all variants was 886 seconds excluding generating earlier histories, pilots and verification. The full procedure used more estimation work. No total cost or human comparison is inferred.

Run the [plan](span_plan.md) then `node span_check.cjs $(printf 'span_%s.jsonl ' $(seq 0 23)) > span_check.jsonl` and `python audit_span.py > span_audit.json` in evidence. With the earlier hinge records also present, run `python span_growth.py > span_growth.json`. [Checks](span_check.cjs) reconstructed source and purchase decisions, verified calibration and source replies, compared smooth and corner inputs and independently recovered smooth stable outputs. The alternate predicate and path evaluation gave 6,912 score checks with maximum discrepancy below 2.1e−12 relative to one plus absolute reference. The [Python analysis](audit_span.py) verifies all means, intervals, medians, trimmed means and pass decisions. Both implementations share simulation primitives.
