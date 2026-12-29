# What the learner does with an ambiguous measurement

[Locked design](https://github.com/fnstggl/agentrs/blob/010685291038848ba82fdb9f38c47d1568453856/evidence/alternatives_plan.md) · [Results](alternatives_results.json) · [Acquisition and search](alternatives.cjs) · [Refit](agreement.cjs)

A fixed refit rule that uses the measured outcome to decide which branch learns from a probe passed both development tests. Sampling alternative boundaries failed. This tests a learned representation inside synthetic temporal programs. The refit procedure itself was written by the developer.

## Why it could work

A probe is bought near the current estimate of a boundary. That is precisely where the estimated side can be wrong. The original refit commits to one side using the input alone. If measurements from the other regime enter a fit, that error can spread even to points far from the boundary.

Keep exactly the same estimated boundary at deployment. During the earlier component fit, compute the signed margin m and each branch's residual e. Give the right branch weight sigmoid(m/0.021 + (e_left² − e_right²)/(2s²)) and the left the remaining weight. Start from the first 96 observations. Alternate assignment and two weighted ridge solves six times, decreasing s from 0.09 to 0.035. These scales were chosen in development. At deployment the measured answer is unavailable and only the input selects the side.

## Results

96 new histories, 48 of each curve, two recipients per history. Both share eight settled observations. Each policy buys four transient labels, exports one temporal program and refits its final affine readout from scratch at 12 and again at 32 on the common set. Both scores use the same 96 fresh windows per recipient. Lower mean squared error is better.

| Method | 12 | 32 | Exact delays out of 192 |
|---|---:|---:|---:|
| One estimate, hard assignment | .024593 | .022143 | 160 |
| Repeat identical estimate, prune search | .024532 | .021917 | 161 |
| Rotate coefficient noise | .023516 | .021286 | 159 |
| Estimated covariance | .023007 | .020574 | 162 |
| Outcome weighted refit | .016914 | .015728 | 171 |
| Same refit on original purchases | .016745 | .015576 | 168 |
| Covariance on original purchases | .024341 | .021746 | 163 |

The paired error reductions for the refit are .00768 [.00144, .01521] and .00642 [.00126, .01273]. At fixed purchases they are .00785 [.00261, .01482] and .00657 [.00218, .01240]. All four gains remain positive per shape and after dropping the most favorable history. With its own purchases at 32, it improves 54 histories and harms 24. These are developmental intervals without multiplicity adjustment. Covariance fails even against the original, with a 12-row difference of .00159 [−.00274, .00666]. Do not promote it.

Better purchases cannot fully explain the refit gain. Discarding boundary measurements, refitting fewer rows, or changing initialization could still suffice. An exact delay match says nothing about recovery of the entire computation.

## Cost and checks

Per history, 128 earlier measurements of each of two components, including the targeted probes within that allowance. All policies share these data. Per recipient and path, five evaluations of 46,656 hypotheses, including rejects. There were 313,528,320 candidate fits across seven paths, plus 1,603,584 eight-row screening scores across shared compiles, component search, acquisition forecasts, 16 terminal readout fits for representative selection per path and two cold fits for evaluation. Repair adds 12 weighted linear systems per detected split. Screening differs across arms. The recorded panel times sum to 149.868 s excluding pilots and verification. No claim of equal elapsed compute, total savings or faster human learning.

Reproduce with the locked commands, then run `python evidence/audit_alternatives.py` and `node evidence/verify_alternatives.cjs`. The first checks all histories, pairing, purchases, delay recovery and 10,000 paired bootstrap draws. The second recovers the models, interprets exported trees recursively and independently calculates cold readouts and grades. It matched the prior pilots on both recipients including traces. All 8,064 response and score checks agreed to within 1.4e-16. The verifier shares the simulator and component estimator. The check does not independently reproduce their assumptions.
