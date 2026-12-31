# Independent check of the Repeat sign bound

From the evidence root use one CPU thread and the same GNU C++ random integer implementation.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
dir=$(mktemp -d)
g++ -O3 -std=c++17 -Wall -Wextra backlog/review/bound_read.cpp -o "$dir/check"
"$dir/check" | python -B -m backlog.review.bound_read | cmp - backlog/review/bound_read.json
python -B -m backlog.review.read_rebind | cmp - backlog/review/read_rebind.json
```

## Scope of the inequality

A frozen predictor has two raw forecasts determined by its paid 16-order prefix and the two causal histories. Revealing more variables before these forecasts can only lower the best expected loss. Even if the sign subsequently fitted on 32 orders is correlated with all hidden variables, it cannot do better on this pair than a common sign chosen after the two true levels are disclosed. This pointwise comparison avoids an independence assumption on the fitted sign. Each uniformly chosen tick has the correct marginal expected loss. The two ticks share an installation, and only the installation is the sampling unit.

With true levels x,y and proposed magnitudes a,b, allowing a separate sign at each use costs the sum of the absolute magnitude errors. Fixing an incompatible relative sign adds twice the smallest of a,b,|x|,|y|. The executable verifies this identity for 44,217 signed configurations. The first prediction is nonnegative by simultaneous sign symmetry. It then minimizes directly over all 153 representatives in each conditional problem. The optimizing integer pair may itself depend on the granted information.

For each fresh history, extracting the indices of the active unknowns depends only on public responses, requests and the granted law. It contributes no new evidence about those unknowns after conditioning on the histories. The independent implementation retains at most six coordinates, sets their contributions to zero in the known part, then accumulates candidate contributions. Every prior response likelihood enters at the last active coordinate on which it depends. Fixed factors cancel. Zero gains still shift the queue. The current and later replies do not enter the weights.

## Numeric replay and costs

The new implementation uses the registered random draws, a queue occupancy counter for homogeneous orders, exact multiword product comparisons for the sign, and an independent joint distribution over 289 possible true level pairs. It reproduces all 157,300,454 conditional assignments over 524,288 installations. The ten means, sample variances, simultaneous intervals and balanced conclusions agree within 1e-12. The two cold sums agree exactly. The independent replay computes each fixed-key likelihood directly from its total agreements. The original accumulates the 32 order products. Floating tie breaks need not agree on every untested tape. The cold code picks a control if the highest control-class mass exceeds both structural masses, and then picks the highest individual signed control across the control set. That key need not be from the winning control class. The structural branch picks the stronger law, then its per-site posterior medians. The implemented cumulative-probability threshold uses floating arithmetic. Values within 1e-12 of one half occur in 1,567 Hold and 4,940 Undo median scans. The comparison concerns that implementation.

The fixed 32-order cold estimator has access to 384 replies for 448 primitive moves. Its 100 gain likelihoods require 2,736 single-type updates. It also uses 896 products for 28 signed controls, then a paid sign refit. The 16-order equivalents require 224 moves, 1,248 updates and 448 products. These are algorithmic counts. The simulation does not certify timing, RSS, selection or reach on any measured installation. The extra posterior information and paired signs are evaluator privileges, never a deployed acquisition.

With the stated independent simulation model and ten-estimate allocation, the lower confidence endpoints for cold minus the shared-sign upper bound are .01491 on Hold, .00578 on Undo and .01034 on the balanced population. These are lower bounds on expected separation for this fixed schedule. They do not demonstrate a .03125 advantage, rule out .95 for frozen prediction, establish panel-level rankings or apply to a different acquisition policy. The reported intervals account for simulation uncertainty only. The exploratory single-sign and superseded failed-index runs are excluded.

## Separate rebind readback

The deployment script uses the earlier D01 readers for the first binding revision, checking all learned and replay releases, retained routing, prices, signs, identical repeated execution, and every evaluator-only frontier candidate. It conditions on the logged binding scores and gains. Training, synthetic posterior fitting and historical process isolation are outside its scope.


All 3,200 releases, 4,800 grades, 7,200 alternative programs and 10,800 alternative grades passed. No release missed a recorded cap. Bytecode changed on 167 of 400 prefixes, including the unchanged control bypasses in the denominator. The 80 changed cases across five schedules had mean quality .90224 for the first release under both sign fits, and .92858 for a fresh 32-order fit. Selecting the best of 18 proposals by disclosed goals would give .92219 and .94993 respectively. At .95 the attained counts are 2 of 8 possible and 14 of 39 possible. These are retrospective ceilings at fixed gains and remain conditional on the registered development goals. The 80 cases reuse eight groups.
