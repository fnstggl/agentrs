# Learning how an internal correction behaves

[Lock at f8023ce](motif_plan.md) · [Inference and discovery](motif.cjs) · [Frozen rules](motif_rules.json) · [Active execution](motif_engine.cjs) · [Caller](motif_panel.cjs) · [Results](motif_results.json)

**Related transfer and the learned function passed. Early improvement over 12 histories and protection against misleading histories failed.** On 96 devices, averaging the two related disturbances, learning from 96 earlier trajectories reduced error after purchases one through eight from .01959 to .01402. The 28.4% reduction was positive in 81/96 histories with mean paired gain .00557 [.00403, .00721]. Holding purchases fixed preserved a .00349 [.00168, .00540] gain.

## What the learner derived

The prior over repairs is fit by explaining old responses without being told which operation changed. The algorithm sums over possible sites and amplitudes, and shares evidence about local expressions across sites. It allocated .318 probability to local sums and .345 to differences. A second search fits knot heights for an odd piecewise linear function inside each candidate. At inputs 0, .5, 1, 1.5, 2 and 2.5 the learned outputs were 0, .5, .8125, 1, .8125 and 1.0625. The researcher supplied the expression grammar, odd symmetry, knots and constant tails. The learner estimated the weights and values. The irregular dip near 2 is one reason to avoid interpreting the shape as a recovered law.

The following means combine a new instance of the original saturating disturbance and a signed logarithm on the same hidden argument. All methods start at .02154 on eight neutral observations. The last refit uses 32 observations, holding the chosen structure fixed.

| Method | 1 new | 2 new | Mean over 1–8 | 8 new | Common refit |
|---|---:|---:|---:|---:|---:|
| Original | 0.03013 | 0.03082 | 0.01959 | 0.01154 | 0.01100 |
| Clipping | 0.03000 | 0.03203 | 0.01858 | 0.01038 | 0.00986 |
| Learned syntax only | 0.04164 | 0.02642 | 0.01734 | 0.01063 | 0.01020 |
| Learned function only | 0.03113 | 0.02816 | 0.01741 | 0.00943 | 0.00917 |
| Clipping and learned syntax | 0.03486 | 0.02327 | 0.01523 | 0.00973 | 0.00913 |
| 12 histories | 0.03030 | 0.02388 | 0.01483 | 0.00947 | 0.00900 |
| Reassigned syntax | 0.02574 | 0.02583 | 0.01852 | 0.01002 | 0.00972 |
| 96 histories | 0.03252 | 0.02073 | 0.01402 | 0.00881 | 0.00828 |
| Same purchases as original | 0.03354 | 0.02464 | 0.01609 | 0.00945 | 0.00872 |
| Fixed grid with learning | 0.03013 | 0.01885 | 0.01436 | 0.00898 | 0.00748 |

Learning the curve beat clipping with the same learned syntax by .00122 [.00032, .00222]. The early gain over 12 histories was .00046 [−.00337, .00448]. Directly after one observation error rose to .03252. The procedure calculates probabilities over competing explanations but its exported computation commits to the single most probable structure, then chooses a scale by minimum training error. That decision may be premature.

On misleading multiplicative changes mean error rose from .01288 to .01426, an excess of .00138 [.00008, .00267]. On stable systems final error rose from .00638 to .00912 and the upper excess bound of .00864 breached the .005 margin. This is conditional transfer, not a reason to replace the existing learner universally.

## Scope and verification

One practice trajectory per device from internal_0 through internal_23, each using 16 responses following its own 2,292 prior observations. Evaluation used new conditions on the 96 previously measured challenge sources (2,289 prior, 16 new per case). Comparisons share source components, calibration and candidate tables. Elapsed worker sums were 234 seconds setup and 182 evaluation excluding training, prior work, pilots and verification. No equal all-in computation claim.

Run node motif_check.cjs on the 24 motif_j.jsonl files in numeric order into motif_check.jsonl, then python audit_motif.py. The [checker](motif_check.cjs) reproduced original trajectories, verified purchases, replayed the learner, and compared cold outputs against a separate path evaluation and scalar fit for edited programs. It shares the source generator, activation interpolation and no-edit fallback. All 15,360 checks agreed to within 8e−17 relative to one plus the absolute reference. The [Python audit](audit_motif.py) checked paired intervals and reports [individual threshold rates](motif_audit.json). In grouped results 'reached' thresholds the within-history mean first. The individual rates threshold each recipient first. The decision uses continuous errors and is unaffected by this difference.
