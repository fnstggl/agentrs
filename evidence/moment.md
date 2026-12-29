# Testing nonlinear revision and a prior learned from experience

[Locked design](moment_plan.md) at 4547d1b376a00946f847911c25be5a97d6968d85. [Prior learner](moment_train.cjs) · [Active procedure](moment.cjs) · [Temporal deployment](moment_trial.cjs) · [Paired estimates](moment_results.json).

The original [adaptive experiment](sections.md) could estimate a straight boundary precisely. On a curved boundary its measurements could agree locally yet lead to the wrong global function. Here the learner estimates the displacement of the boundary in a coordinate system aligned with the initial split. Six Chebyshev coefficients can change with feedback. This basis and the underlying operation language are supplied.

Let d be signed distance from the provisional boundary and z the tangential coordinate. The switch uses the sign of d − φ(z)ᵀw. A noisy response votes for the branch with smaller prediction error. Treat that as an uncertain half-space constraint on w. Approximate the resulting distribution by a Gaussian, shrinking the update for close branch predictions, large residuals and extreme surprises. Place the next probe on the predicted switch where the estimated variance of its location times the squared branch separation factor is largest. Fit the branch functions again after 32 purchases. This is an approximate update, without a calibrated likelihood.

**Plain** starts with independent coefficient uncertainty decreasing at high orders. **Trained** replaces 88% of that covariance with the empirical second moment of earlier inferred boundaries, including their posterior variance. Of 64 practice histories, five lacked an initial split. The remaining 59 inform the prior. The update algorithm itself stays fixed. Earlier tasks used straight lines and arcs. Waves were absent from training, but used in [development](moment_pilot.jsonl). The component that needs a split is known to the host. For this diagnostic only that component gets the nonlinear estimator. This is a privileged design choice across conditions.

The learner gets two sets of 128 component observations, eight settled observations per recipient and four measurements of transients chosen from 24. It commits to one executable program before any extra labels are revealed. Every arm uses the same disagreement rule, temporal search and refit. Each history contributes two recipients. Bounds resample histories separately within shape.

## Neither promotion criterion passed

| Earlier estimator | Split component MSE | All four delays correct /128 | Own 12 | Refit at 32 | Fixed IDs 12 | Fixed IDs 32 |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | .01865 | 85 | .06239 | .05284 | .06239 | .05284 |
| Adaptive line | .02427 | 70 | .06223 | .05554 | .07334 | .06043 |
| Plain nonlinear | .00736 | 99 | .04891 | .04000 | .04075 | .03565 |
| Experience-derived prior | .00908 | 101 | .04552 | .03768 | .04642 | .04018 |

The nonlinear reader improved on uniform when given the same transient IDs, by .02163 [.00900, .03585] at 12 and .01720 [.00714, .02875] at 32. This is an attribution control. Obtaining the uniform buyer's choices also required its component observations. Do not count this as an equal-cost standalone policy.

With its own choices the plain model was ahead on 48/64 histories at 12 but its mean advantage was uncertain at both refits (.01348 [−.00727, .03285] and .01284 [−.00247, .02765]). At 12 the mean gain was .02755 on arcs and −.00060 on waves. The learned second moment improved overall means over plain by .00339 and .00232. Both intervals include zero. Omitting the single most favorable history reverses both gains. Holding transient IDs fixed also reverses both averages.

## Failure analysis

The plain model's own 12-label mean was .00815 worse than on fixed IDs. One wave history, 103043, contributes .69680/64 = .01089 to that difference. The direction reverses if that history is removed. There is insufficient evidence that the new estimates systematically make the buyer worse.

In its first recipient, the program bound all four delays incorrectly and scored 1.29405. With uniform IDs it missed one and scored .14221. Across 128 recipients, the plain model's 64 sampled programs had variance below 1e-10 on the final purchase 20 times. Just one of those predictions missed by more than .3. In 103018's second recipient the last reply missed by .823 and the program scored .25416. With fixed IDs the same learner chose all four delays correctly and scored .00951. These are diagnostics, not evidence that eliminating ties would solve the average failure.

The current implementation passes a single estimated component to all 46,656 temporal candidates. Uncertainty in this shared estimate vanishes before the buyer computes disagreement. A clean falsifier would retain competing component fits and propagate them through the same candidate budget. Compare to a single fit and a neutral perturbation, with the buyer and final readout held constant. Do not treat this causal explanation as established.

## Reproduction and costs

Run `python evidence/audit_moment.py` and `node evidence/verify_moment.cjs`. NumPy reproduced the training covariance. A second recursive evaluator rebuilt the responses and independently refit archived programs. Maximum difference below 8e-16 on 6,144 checks. The pilot also checked the compiled reader against the straight-gate implementation, and a changed first reply altered the second measurement. Restoration recovered the original sequence.

Prior training took 6.217 seconds and consumed 96 initial and 32 adaptive observations for each of 59 split fits plus 96 observations each in five skipped histories. Evaluation took 113.915 summed history seconds. The seven distinct own and fixed-ID paths per recipient performed 209,018,880 candidate readout fits plus component estimation, 14,336 fits for final program selection and 1,792 cold refits. The host also generates unused simulator measurements. Design pilots, generation of unused rows, and independent audits do not constitute free experience. No all-in efficiency, autonomous invention or recursive improvement claim.
