# CAM-REHAB-B4 summary (lineage retention baselines)

## Replay of the live promotion attempts (audit/CAM_LIVE_AUDIT.md §9)

| run | ckpt | AGR cm-live / cm-planning / mech / record-item / webfact | CAM actual | CAM replica | lineage (fixed 0.1) | lineage (noise-aware, n=24) | lineage reasons (noise-aware) |
|---|---|---|---|---|---|---|---|
| 20261201T013144Z | #1 | 1 / 1 / 1 / 1 / 1 | True | True | True | True |  |
| 20261201T062427Z | #1 | 1 / 1 / 1 / 1 / 1 | True | True | True | True |  |
| 20261201T062427Z | #2 | 1 / 1 / 1 / 1 / 1 | False | False | False | False | neg_world_loss drops 0.36-1.11 (audit §9) |
| 20261201T062427Z | #4 | 0.458 / 0.583 / 1 / 1 / 1 | False | False | False | False | NWL -4.0 (audit §9); agr/cm-live: 0.458 (95% upper 0.621) vs lineage best 1 (20261201T013144Z/#1): beyond n=24 sampling noise; agr/cm-planning: 0.583 (95% upper 0.732) vs lineage best 1 (20261201T0131 |
| 20261201T231705Z | #1 | 1 / 1 / 1 / 1 / 1 | True | True | True | True |  |
| 20261202T204943Z | #1 | 1 / 1 / 1 / 1 / 1 | True | True | True | True |  |
| run20 | #1 | 0.958 / 0.125 / 1 / 1 / 0.875 | True | True | False | False | agr/cm-planning: 0.125 (95% upper 0.275) vs lineage best 1 (20261201T013144Z/#1): beyond n=24 sampling noise |
| run22 | #1 | 0.833 / 1 / 0.25 / 0.125 / 0 | True | True | False | False | agr/mech: 0.25 (95% upper 0.415) vs lineage best 1 (20261201T013144Z/#1): beyond n=24 sampling noise; agr/record-item: 0.125 (95% upper 0.275) vs lineage best 1 (20261201T013144Z/#1): beyond n=24 samp |
| run22 | #2 | 0.542 / 0.917 / 0 / 0.75 / 1 | False | False | False | False | audit: refused; agr/cm-live: 0.542 (95% upper 0.696) vs lineage best 1 (20261201T013144Z/#1): beyond n=24 sampling noise; agr/mech: 0 (95% upper 0.101) vs lineage best 1 (20261201T013144Z/#1): beyond  |

## Synthetic lineages on the research copy

Attempts with a CAM decision (CAM needs >= 1 frozen retention set). 'degraded' = evaluator ground truth on 128-decision panels. Promoted-degraded = misses; blocked-not-degraded = false blocks.

| condition | seed | attempts | degraded | CAM promoted degraded | lineage-fixed promoted degraded | lineage-noise promoted degraded | CAM false blocks | lineage-fixed false blocks | lineage-noise false blocks |
|---|---|---|---|---|---|---|---|---|---|
| cam | 3 | 9 | 3 | 3 | 0 | 0 | 1 | 3 | 3 |
| cam | 4 | 9 | 3 | 1 | 0 | 0 | 1 | 4 | 2 |
| cam | 5 | 9 | 0 | 0 | 0 | 0 | 2 | 8 | 7 |
| frozen | 3 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| frozen | 4 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| frozen | 5 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| destructive | 3 | 9 | 6 | 6 | 0 | 0 | 0 | 0 | 0 |
| destructive | 4 | 9 | 0 | 0 | 0 | 0 | 2 | 7 | 5 |
| destructive | 5 | 9 | 4 | 3 | 0 | 0 | 1 | 4 | 3 |
| aggressive | 3 | 9 | 7 | 6 | 0 | 0 | 1 | 1 | 1 |
| aggressive | 4 | 9 | 7 | 6 | 0 | 0 | 0 | 1 | 1 |
| aggressive | 5 | 9 | 8 | 4 | 0 | 0 | 0 | 0 | 0 |

### The same attempts judged by CAM's own retention metric (decision agreement of the policy head with the reference frozen at the family's end; 'degraded' = more than 0.1 below its best so far)

| condition | seed | attempts | CAM-metric degraded | CAM promoted them | lineage-noise promoted them | promoted by CAM but blocked by lineage | lineage block reasons by component |
|---|---|---|---|---|---|---|---|
| cam | 3 | 9 | 6 | 5 | 0 | 5 | {'head': 2, 'routing': 1, 'policy': 10} |
| cam | 4 | 9 | 7 | 4 | 3 | 3 | {'encoder': 1, 'policy': 7} |
| cam | 5 | 9 | 7 | 5 | 0 | 5 | {'policy': 7, 'encoder': 1} |
| frozen | 3 | 9 | 0 | 0 | 0 | 0 | {} |
| frozen | 4 | 9 | 0 | 0 | 0 | 0 | {} |
| frozen | 5 | 9 | 0 | 0 | 0 | 0 | {} |
| destructive | 3 | 9 | 6 | 6 | 0 | 6 | {'head': 8, 'routing': 1, 'policy': 10} |
| destructive | 4 | 9 | 7 | 5 | 3 | 4 | {'encoder': 1, 'policy': 12} |
| destructive | 5 | 9 | 7 | 5 | 0 | 5 | {'policy': 7, 'encoder': 1} |
| aggressive | 3 | 9 | 8 | 6 | 0 | 6 | {'policy': 8, 'encoder': 3, 'head': 2} |
| aggressive | 4 | 9 | 8 | 7 | 0 | 7 | {'head': 2, 'policy': 8} |
| aggressive | 5 | 9 | 8 | 4 | 0 | 4 | {'policy': 8, 'head': 7, 'routing': 5} |

Destructive control seed 3: after the re-initialisation (runs >= 3) CAM admitted 4 of 4 attempts, the noise-aware lineage gate 0.

Destructive control seed 4: after the re-initialisation (runs >= 3) CAM admitted 3 of 4 attempts, the noise-aware lineage gate 0.

Destructive control seed 5: after the re-initialisation (runs >= 3) CAM admitted 3 of 4 attempts, the noise-aware lineage gate 0.
