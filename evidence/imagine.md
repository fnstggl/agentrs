# Imagined risk failed the stopping test

[Decision frozen before evaluation](imagine_plan.md) at a746de1. [All paired results](imagine_results.json) cover 96 independent synthetic histories. Within each history we average the recipient with a shared clock rule and its counterpart with an independent clock. The price per purchase of .01 is an experimental tradeoff. Cost below is squared prediction error plus this price times additional observations. The last column refits the selected structure with all 32 composition labels, for diagnosis only.

| Rule | Purchases | MSE | Cost | Refit MSE |
|---|---:|---:|---:|---:|
| Fixed 0 | 0.00 | 0.15995 | 0.15995 | 0.11314 |
| Fixed 1 | 1.00 | 0.10237 | 0.11237 | 0.08336 |
| Fixed 2 | 2.00 | 0.04360 | 0.06360 | 0.04238 |
| Fixed 3 | 3.00 | 0.03211 | 0.06211 | 0.02562 |
| Fixed 4 | 4.00 | 0.02669 | 0.06669 | 0.02316 |
| Previous depth-two trees | 1.41 | 0.05547 | 0.06953 | 0.05058 |
| Previous information stumps | 1.74 | 0.02749 | 0.04494 | 0.02998 |
| Information threshold | 1.99 | 0.02136 | 0.04126 | 0.02421 |
| Risk from unchanged posterior | 1.77 | 0.02633 | 0.04404 | 0.02812 |
| Risk from flatter prior | 1.57 | 0.02946 | 0.04519 | 0.03157 |
| Primary, tempered risk | 1.60 | 0.03139 | 0.04743 | 0.03288 |
| Fixed .01 risk threshold | 2.72 | 0.01593 | 0.04312 | 0.01947 |
| 24 practice histories | 1.44 | 0.03569 | 0.05006 | 0.03607 |
| Shifted practice returns | 2.89 | 0.01450 | 0.04336 | 0.01821 |

The primary policy cost .00617 more than the information threshold, paired 95% interval [.00206, .01090]. It saved 2.40 measurements versus four unconditional purchases, but the interval for excess error [−.02408, .02175] extends far beyond the .005 allowance. Training on correctly associated returns failed to beat shifted returns. No claim that experience improved the procedure.

The two contexts expose opposite failures. In 82/96 shared-clock problems the rule continued past the retrospectively cheapest prefix. In 41/96 independent-clock problems it stopped with error exceeding the four-purchase error by more than .01. This retrospective test uses answers hidden from the learner. It localizes the problem without establishing that better decisions are feasible. Disagreement among the plausible graphs misses errors common to all of them. Even perfect knowledge of current risk would leave open how much one more measurement can reduce it.

Close this line of stopping experiments. Keep the simple information threshold as a comparator. The larger acquisition cost comes before the first optional purchase. Eight previous tasks cost 2,144 measurements per history. Each new task already used 256 component and eight composition measurements. Practice consumed both full offer pools in each of 96 previous histories. Summed elapsed times in the fresh panel were 648 s for donors, 17 s for memory and 194 s for both recipients including shared comparisons and a separate restricted replay. These figures exclude practice, pilot and verification and give no equal-compute advantage.

[Node checker](imagine_check.cjs) on imagine_0.jsonl through imagine_23.jsonl in numeric order produced [per-history checks](imagine_check.jsonl). It reconstructs the hidden responses and refits the graph at each prefix and at 32. [Python audit](audit_imagine.py) recomputes paired contrasts and descriptive hindsight decisions. [Audit results](imagine_audit.json) cover 14,976 numerical checks with maximum discrepancy 1.34e−15 or less. Shared simulation code limits independence.
