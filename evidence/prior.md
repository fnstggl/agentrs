# Memory helps initially when the world repeats. It can impede learning after a change.

[Lock](prior_plan.md) · [Investigator](prior.cjs) · [Reader](audit_prior.cjs) · [Reconstruction tests](test_prior.cjs) · [Scores and intervals](prior_results.json) · Raw histories [0](prior_0.jsonl) [1](prior_1.jsonl) [2](prior_2.jsonl) [3](prior_3.jsonl) [4](prior_4.jsonl) [5](prior_5.jsonl)

This is a separate synthetic experiment using the JavaScript branch of the program learner. It extends the earlier component fitting and fresh deployment. Each history includes 128 noisy examples of each of two operations. One operation has a decision boundary. Its angle and position change together. Across four practice problems the local computation changes but that boundary persists. Each problem starts with eight observations. The learner generates four inputs sequentially by random proposals and local changes and measures the replies. Its score favors questions on which proposed boundaries predict different outcomes after allowing for different program structures.

The transferable state contains probabilities for 81 boundary settings. For each setting, sum over 192 practice trees after fitting a separate affine output. Transfer 85% of the resulting belief and 15% uniform mass to a new problem with 576 possible deeper trees. Recompute the joint belief with each reply. Use predictive disagreement to generate recipient experiments. Deploy 16 sampled programs with freshly fitted outputs. The method, movement family, tree grammar, number of experiments and prior floor are supplied. It learns functions and beliefs. It has no learned stopping rule.

## Results

Mean squared prediction error. Twenty-four independent histories with two aligned recipients each and one recipient with the opposite change. Averages through 12 include the initial prediction. Same recipient rows except for the two independent policy comparisons. All scores use 96 other queries.

| Aligned | 8 | 12 | 32 | Mean 8 through 12 |
|---|---:|---:|---:|---:|
| Proposed | .01809 | .01178 | .01384 | .01221 |
| Forget practice | .03735 | .01352 | .01493 | .01897 |
| Exact replay | .02270 | .01428 | .01508 | .01480 |
| Variance practice | .01801 | .01165 | .01391 | .01210 |
| Random practice | .01397 | .01413 | .01230 | .01286 |
| Keep initial programs and refit | .01809 | .02250 | .01809 | .02209 |
| Forget, own purchases | .03735 | .00945 | | .01898 |
| Variance practice, own purchases | .01801 | .01165 | | .01194 |

Memory improved the aligned primary score over forgetting by .00676 [.00168, .01310] and revision beat locked programs by .00988 [.00432, .01670]. The lead over forgetting fell by .01752 [.00070, .03881] from eight to twelve. The advantage over repeating one practice problem was .00259 [−.00071, .00751]. Neither alternative practice buyer was reliably beaten. **The locked tests of distinct experience and experimental strategy both failed.** The primary advantage is concentrated in the starting point. Each live prefix reproduced the export obtained by reconstructing its belief from the same observations.

On opposite changes rigid transfer scored .11167, softened transfer .01757 and forgetting on its own purchases .01513. The uniform floor rescued .09410 [.05556, .13614] relative to rigidity. Forgetting still beat softened transfer by .00244 [.00014, .00606]. These are paired history bootstrap intervals, conditional on this generator.

## Why further evidence hurt

[Diagnostic code](diagnose_prior.cjs) · [Four largest increases from 8 to 32](diagnose_prior.jsonl). Selected after grading. Each pair in the traces is loss and count of exact planted trees among 16 exports. Diagnostics use privileged information only after the decisions.

| History, recipient | Actual 32 | No memory on same data | Supply correct wiring | Also supply true boundary, keep learned coefficients |
|---|---:|---:|---:|---:|
| 90204, 0 | .14948 | .14948 | .01473 | .00256 |
| 90218, 2 | .15521 | .15521 | .03874 | .00816 |
| 90215, 0 | .11203 | .12421 | .03349 | .00649 |
| 90213, 2 | .07003 | .07003 | .07003 | .00593 |

Removing purchase three for selection alone in 90204 brings loss to .01473. Removing purchase two for selection alone in 90215 brings it to .03349. All 32 observations still fit the deployed outputs. No single such removal rescues 90218. In 90213 the learner already had the correct wiring in every export. The discrete boundary approximation can make correct programs appear wrong, and simply forgetting prior practice leaves the problem in place. Test denser boundary inference on plausible structures against equally many unguided fits before enlarging the grammar.

## Resources and reproduction

The 24 panel durations sum to 479.087 seconds in V8, including 120.889 for initialization and practice. They can overlap. This is not elapsed training time. 18,044 component fitting attempts plus the preexisting world constructor's redundant estimates, 29,859,840 practice candidate fits including controls, 70,543,872 recipient candidate fits including restarts and 73,728 deployment readouts. Each practice policy processes 48 labels per history (12 unique on replay). Each recipient path uses 8+4 before the common continuation adds 20. Comparisons reuse scores or inputs where indicated. Diagnostics, verification and earlier development are extra. No cost-to-quality, human or recursive improvement claim.

Run `node evidence/audit_prior.cjs evidence/prior_*.jsonl`, `node evidence/test_prior.cjs` and `node evidence/diagnose_prior.cjs`. The checks passed under Node 24.24.0 including full numerical replay of 90204 and six data mutations. V8 and Node can resolve nearly tied continuous proposals differently. On Node, fresh generation of 90215 switched the practice winner from index 57 to 56 and gave .02037 instead of .11203. Use the published original trajectories as the record. This sensitivity is a limitation. Do not select the favorable runtime.
