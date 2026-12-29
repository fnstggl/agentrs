# Reconsidering an inherited computation

[Plan frozen at 3ab3cfc](reconsider_plan.md) · [Scoring](reconsider.cjs) · [Caller](reconsider_panel.cjs) · [Contrasts](reconsider_results.json) · [Checks](reconsider_audit.json)

The transition model passed the changed-timing comparison against keeping, starting over and fixed-graph replay. **It failed the promotion rule.** Simply transferring the wiring and inferring all delays again remains competitive. The new method also replaced a correct graph on one unchanged device and substantially increased error.

These are 96 five-probe source devices from the earlier study. New output-only measurements on each device test two locations of an internal change. One twin retains the timing and the other moves a single sensor to a new delay. Refit the source program on eight whole-device observations taken with the extra controls off. Run the same internal rewrite process with eight purchases. Cold refit at 32 holds selected structure fixed and retrains the new splice amplitude and readout. Source components stay fixed. All errors below average the two internal locations.

| Timing | Method | Exact base graphs | Error at 16 | Refit at 32 | No extra perturbation, 16 |
|---|---|---:|---:|---:|---:|
| steady | Keep old | 90 | 0.02171 | 0.02003 | 0.01527 |
| steady | Restart | 75 | 0.03621 | 0.03174 | 0.03055 |
| steady | Replay fixed graph | 93 | 0.01589 | 0.01496 | 0.00960 |
| steady | Keep topology prior | 86 | 0.02735 | 0.02456 | 0.02096 |
| steady | Allow timing changes | 93 | 0.01897 | 0.01780 | 0.01514 |
| changed | Keep old | 0 | 0.13004 | 0.11971 | 0.11514 |
| changed | Restart | 75 | 0.03621 | 0.03174 | 0.03055 |
| changed | Replay fixed graph | 28 | 0.09623 | 0.08757 | 0.08416 |
| changed | Keep topology prior | 86 | 0.02735 | 0.02456 | 0.02096 |
| changed | Allow timing changes | 89 | 0.02311 | 0.02118 | 0.01900 |

Under shifted timing the reduction against restarting was .01310 [.00069, .02593] at 16 and .01056 [.00012, .02142] at 32. The aggregate gain versus the topology prior was .00631 [−.00008, .01784] at 16. The lower bound against keeping in steady timing was −.01195, below the −.005 allowance.

## One high-consequence failure

Of six mistaken original graphs the transition rule fixed four. On these six, mean error fell from .21106 to .08215. Yet history 767 moved in the other direction. Two correct timing bindings were replaced. Loss rose by .51077, more than twice the mean change summed across the whole steady group in favor of the transition rule. The model gave the correct structure approximately .004 of posterior mass on the new prefix. A single fitted residual of about 1.11 dominates its error. A wrong graph with smaller, distributed errors acquired about .79. One noisy decision near a branch boundary can make the learner abandon an otherwise useful structure. This is a hypothesis about the cause. Test allowing a discrepant observation, then buying a new whole-device measurement where the old and replacement computations disagree.

## Verification

Run node reconsider_check.cjs on the 24 reconsider_j.jsonl files in numeric order into reconsider_check.jsonl, then python audit_reconsider.py. The [checker](reconsider_check.cjs) validated the single-sensor change and equality of corresponding latent inputs, recomputed transition mass by direct sums on two shapes per history, checked chosen graphs and rescored deployments and common refits independently. The [audit](audit_reconsider.py) recalculated paired contrasts. The 18,903 numerical checks differed by at most 2.56e−12. Shared host code limits independence. Costs include 2,144 prior and 145 source observations plus the 16 in the main comparison. Summed elapsed worker time was 85 s source reconstruction, 21 s prior scoring and 159 s for both conditions including comparisons sharing identical selected programs. The transition form and rate are engineered. No new self-improvement conclusion.
