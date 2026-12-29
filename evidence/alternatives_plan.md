# Which uncertainty matters?

Lock after pilots 103018 and 103043. Use all 96 independent histories 104200–104295 alternating arc and wave. Both recipients per history. Same public access and grading as moment_plan.md, with the fixed-prior nonlinear estimator. Every arm uses identical component measurements. At eight settled observations the 81 delay bindings for a given computation are indistinguishable. Shortlist computation graphs using their ridge objective on these eight. All arms then evaluate 46,656 candidates at each of five stages, buy four labels sequentially via bounded disagreement and export a single program. Refit on its own 12 and then the same 32. No unseen answers during selection.

* Full keeps the original 576 computations and a single estimated switch.
* Covariance keeps nine explanations, the mean and four antithetic pairs of coefficient draws. Each keeps the top 64 of 576 compositions. Its two response functions remain frozen. Compare to repeat (nine copies of the mean under the same pruning and sampling) and rotate (same perturbation lengths, coordinates cyclically shifted by three, also pruned). These arms screen 5,184 initial candidates vs 576 for full. Repeated copies count toward the cap.
* Repair keeps the original search and switch but refits both response functions using six rounds of soft assignments to branches. The output observed on a probe informs that assignment even if the estimated boundary was slightly off. Keep the original 96-point model as the initialization. No extra observations.
* Also deploy covariance and repair using the full buyer's IDs. This is diagnostic of what happens with the same purchases. No deployment savings from those replays.

Use mean squared error, average twins then form 10,000 paired percentile bootstrap draws within the two equally weighted shapes with NumPy default_rng(31768) reset per contrast. Each comparison requires a positive lower 95% bound, positive means for each shape and a positive mean after removing the single most favorable history. Require this at both refits. Claim a useful uncertainty distribution only if covariance beats full, repeat and rotate. Claim a useful assignment repair if repair beats full under both its own and fixed purchases. Preserve all failures and show exact lag recovery. These are two separate developmental tests, no inference about generality or human performance.

```bash
for k in {0..11}
do
  node evidence/alternatives.cjs $(seq $((104200+8*k)) $((104207+8*k))) > evidence/alternatives_$k.jsonl
done
```
