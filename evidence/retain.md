# What went wrong on the first new observation?

[Locked plan](retain_plan.md) · [Deployment](retain.cjs) · [Caller](retain_panel.cjs) · [All results](retain_results.json) · [Checks](retain_audit.json)

**A single early commitment was costly.** The buyer considered competing explanations but used to deploy only the one with highest posterior probability, with one best fitting amplitude. When we retained several explanations and refit them on exactly the same observations, one purchase improved error on related changes in 74 of 96 histories. It had made mean error worse under the old deployment rule.

Mean squared error on fresh queries, equal weight for the familiar and logarithmic disturbances within each history. The starting error was .02138 on eight neutral observations. The last column keeps the eight-purchase roster fixed and re-estimates weights and amplitudes using the common set of 32 including those purchases.

| Deployment | +1 | +2 | +4 | +8 | 32 refit |
|---|---:|---:|---:|---:|---:|
| One edit, fitted amplitude | .03329 | .01958 | .01248 | .01102 | .01071 |
| One edit, average amplitudes | .03094 | .01906 | .01216 | .01069 | .01046 |
| Average edits, fitted amplitudes | .01990 | .01647 | .01120 | .01049 | .01033 |
| Average edits and amplitudes | .01941 | .01636 | .01113 | .01018 | .01009 |
| Halfway to one edit from prefix | .02320 | .01701 | .01293 | .01209 | .01186 |
| Same averaging with fixed purchases | .01927 | .01742 | .01325 | .00958 | .00967 |
| Same averaging after 12 histories | .02020 | .01745 | .01187 | .00984 | .00987 |
| Same averaging without learned syntax or curve | .02077 | .01961 | .01714 | .01118 | .01090 |

## Decisions

* First purchase passed. Gain .00197 [.00057, .00350] over the eight-row start and .01387 [.00975, .01851] over one edit, or 41.7% less error at matching purchases. The latter comparison improved 81/96 histories. Averaging edits mattered most. Averaging amplitude also passed, adding .00049 [.00009, .00098] at one. The fraction under .01 remained 33.9% from prefix to one, then rose to 57.3% at two. Mean gain alone is insufficient to claim fewer observations to that threshold.
* Sustained superiority failed. The 32-row difference versus the single edit was .00062 [−.00011, .00151]. Across 96 histories the learned roster had 17.05 members on average at one and 3.20 at eight. This trades computation for early accuracy. Fixed purchases remain a strong alternative. More practice failed the locked comparison with 12 histories at one.
* Protection passed only against the specified .005 harm margin versus untrained averaging. Under misleading changes one purchase still raised error from .01253 to .01366. On stable devices it rose from .00911 to .00956. No evidence of universally safe updating.
* The largest familiar errors at 32 concentrate on devices with high error even without a change. Histories 1125, 1175 and 1195 at 32 have familiar errors .11151, .09129 and .08023 and stable errors .08524, .04708 and .05188. This suggests uncertainty about the source model itself. It does not identify the responsible component.

## Accounting and replay

Same previously calibrated 96 challenge sources, new settings and noise, 96 queries per case, four cases per history. The two related settings share randomness. Source setup used 2,289 prior observations per device including component measurements. Practice for the shared splice prior used the [previous study](motif.md). Solver times summed across workers were 145.2 seconds setup and 129.3 seconds evaluation across arms, excluding prior work, pilots and checks. There is no matched human comparison or descendant result.

Run the [plan](retain_plan.md) with Node 24, then `node retain_check.cjs $(printf 'retain_%s.jsonl ' $(seq 0 23)) > retain_check.jsonl` and `python audit_retain.py > retain_audit.json` from evidence. [Replay](retain_check.cjs) checks prefix equality, purchase validity, learned buyer first and full trajectories, choice and quantiles, single-edit scores, all learned joint scores and the first joint score of each alternative. It evaluates edited paths separately using the same primitive functions. Across 18,816 numerical checks the maximum discrepancy divided by one plus the absolute reference was under 1e−12. The [Python audit](audit_retain.py) recovered all paired bounds and means. The published pilots reproduced exactly with Node. A separate JS engine produced floating-point discrepancies on one and rejected the second under the exact source replay check. Its outputs are excluded.
