# More answers could make the learner worse because it discarded its best program

[Diagnosis protocol](carry_plan.md) | [Experiment](carry_study.py) | [Archive summary](carry_panel.json) | [Separate check](carry_audit.json)

The [earlier experiment](refine.md) found a sharp regression just after the fourth purchase. I replayed its 48 mixed-search episodes. The old method reproduced every selected row and all five archived checkpoints. The following comparisons diagnose those same cases. The [new replication design](protect_plan.md) includes a cheaper competing explanation.

## Where the error entered

The coarse search used seven rough versions of each signed graph to decide which 32 wirings should receive fine evaluation. The fine search then considered 125 versions of each finalist. A wiring could have an excellent fine solution while every rough version scored badly. Each fourth reply triggered a new coarse screen using all observations. The screen did not know about the best fine solution.

On 15 of 48 tasks, the screen removed the previous winning signed wiring at twelve observations. All five losses above .4 at that point followed such a removal. To isolate this, reserve one of the same 32 positions for the previous winner whenever it would be discarded. Keep no previous score, fitted prediction or response. All wiring and operation choices are reconsidered with the current evidence. The old final choice can still lose.

| History and recipient index | Fresh screen | Previous program refit | Reserve one wiring, then revise |
| --- | ---: | ---: | ---: |
| 1, 0 | .45698 | .05572 | .00263 |
| 1, 1 | .64681 | .04177 | .01921 |
| 3, 1 | .82988 | .02911 | .02911 |
| 4, 1 | .43365 | .13070 | .05758 |
| 10, 2 | .76702 | .04621 | .02946 |

These five are selected after the fact. For the last case, keeping the original eight-row program unchanged and refitting it at twelve would have achieved .00084. Preserving just the most recent wiring is imperfect.

## All 48 recipients, including the cases that got worse

| Observations | Fresh screen | Reserve one, same rows forced | Reserve one, own purchases |
| --- | ---: | ---: | ---: |
| 8 | .14029 | .14029 | .14029 |
| 12 | .14462 | .04335 | .04335 |
| 16 | .06994 | .03479 | .03447 |
| 24 | .03466 | .03158 | .03188 |
| 32 | .03315 | .03315 | .03316 |

At twelve observations the first four purchases are identical by design. The reduction is .10128 [.05194, .15675]. Nine histories improved and three tied. At sixteen, the effect with identical purchases is .03515 [.01107, .06590]. The advantage disappears at 32. Averaged over all 24 post-purchase budgets, the independent purchase version gained .02191 [.01281, .03192]. Intervals resample 12 whole histories. They do not account for selecting the diagnosis on these tasks.

For context, mean error first reached and stayed below .05 through the end of the curve at 12 total observations with retention and 20 without. These prefixes cost 143,200 and 298,400 fits respectively. This is a post hoc threshold on a mean curve. It cannot establish a per-task time to quality or include prior research costs. The average at the final budget is virtually unchanged.

Each complete arm pays for 24 additional observations and 531,200 candidate fits per recipient. Total 76,492,800 fits and 198.89 CPU seconds, including 61.86 seconds to reconstruct operation and direction memories. No new training data are supplied to the protected arm.

Preserving a past computation helps at a finite search budget. A full replay of the same history could recover that computation. It remains possible that keeping the initial shortlist and skipping all subsequent coarse screens is cheaper and just as useful.

```sh
python evidence/carry_study.py read evidence/carried_?.jsonl
python evidence/audit_retention.py carry
```
