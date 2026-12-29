# Different experiments, mostly the same deployed computation

[Locked comparison](https://github.com/fnstggl/agentrs/blob/24ded8875a1c5c714787aed18ad2f32de5bfb9e6/evidence/rival_plan.md) | [Learning procedure](rivals.cjs) | [Deployment](rival_panel.cjs) | [Results](rival_results.json) | [Independent audit](rival_audit.json)

**Drop local final-question optimization.** On 384 synthetic recipients, the learned policy changed the fourth measurement 322 times compared with the existing rule. Only 26 choices changed the exported program. With common data for the final refit, 14 changes reduced error and 12 increased it. A few costly mistakes outweighed more frequent corrections. A useful fourth observation clearly helps here. We found no reliable way to improve its selection through this kind of practice.

| Who chooses the fourth measurement | Loss at decision | Same program at 32 | At or below .01 at decision |
|---|---:|---:|---:|
| Stop at 11 | .01704 | .01540 | 295 |
| Existing disagreement rule | .01038 | .00964 | 318 |
| Largest forecast variance | .01173 | .01069 | 316 |
| Fixed challenge to nearby programs | .01126 | .01033 | 320 |
| Misassigned practice rewards | .01281 | .01187 | 312 |
| Trained blind to the three replies | .01548 | .01400 | 311 |
| Practice on 16 histories | .01098 | .01014 | 317 |
| Practice on 128 histories | .01170 | .01040 | 315 |

All methods use the same first three purchases after eight identical initial rows. Blind sees which offers remain, so its inputs can indirectly reflect earlier replies. The trained stopping model predicted positive benefit on every recipient and never declined the last purchase. Its weakest predicted log gain was .00193. The decision objective includes no explicit penalty for a purchase.

The learned buyer lowered MSE versus stopping by .00534 [.00236, .00868] at decision and .00500 [.00232, .00798] at 32. Its advantage over the existing rule was −.00132 [−.00361, .00052] and −.00075 [−.00272, .00092]. Its advantage over trained blind at 32 was .00360 [.00047, .00711], but reversed sign on arc and was inconclusive at 12. No promotion. Uncertainty uses the 192 independent histories, retaining both twins. This is one trained policy.

## What failed

The practice objective rewards an offer for improving a local winner's predictions of the other 20 offers. That winner comes from 18 possibilities. Deployment uses a different decision, a representative of 16 sampled programs after searching 46,656. Even the grading distribution differs. The offered windows often keep some sensor values fixed. All four sensors vary over time at grading.

In a [post-test comparison](rival_proxy.cjs), the learned choice gained .0245 more than the existing rule on the local log objective. Using the deployed algorithm on the other offers reduced that difference to .0011. Using independent grading windows changed it to −.0262. All [paired intervals](rival_proxy.json) include zero. This is consistent with a mismatch between training and use. It cannot establish that the local reward was learned or that changing the reward alone will help.

At 11, 55 recipients had at least one wrong delay. In 14 their correct delay vector could not be reached by a single local edit. The learned policy corrected 35 vectors and spoiled two. The existing rule corrected 34 and spoiled four. Exact delays still leave errors in the computation. Choosing the best tested paid question separately in hindsight would give .00790 and .00746. This uses privileged information and only the collected choices. It sets no limit on a new investigator.

## Checks and cost

[Replay](rival_check.cjs) verified the local choices, mask, stopping, observations, computations and losses. It shares the component recovery and local feature code. A separate solve matched the cold refits with maximum discrepancy 2.3e-16 or less over 11,724 numerical checks. A [Python reader](audit_rival.py) independently reconstructed the means and 22 paired intervals. The initial audit used the preceding study's seed. Matching the registered 107220 reproduced the intervals without changing any experimental record.

Practice reused all 256 previous primary recipients. Each of the 21 unbought offers per recipient was used in turn with 18 candidates, for 96,768 local counterfactual fits plus current and blind states, regression and the cost of the previous studies. Live evaluation shared first purchases and cached identical fourth choices. There were 1,683 distinct paid fourth branches, 132,490,944 graph scores including rejects and 3,228,004,224 conditional sign and mask evaluations. Also count the local challengers, component recovery, forecast draws, 16-way selection, refits and rejected research. Summed panel durations were 591.322 seconds across parallel jobs, excluding practice, pilots, the earlier studies and verification. These figures do not establish compute savings.

Use the locked commands. Run node evidence/rival_check.cjs with the 32 raw files in numeric order to generate rival_check.jsonl, then python evidence/audit_rival.py. For the diagnostic run node evidence/rival_proxy.cjs with indices 0 through 191, save stdout to evidence/rival_proxy.jsonl and run node evidence/rival_proxy.cjs read.

The experiment measured the consequences of a single choice in a supplied program language. A test of improving the procedure itself must measure the value retained by a new learner on subsequent problems under matched exposure and cost.
