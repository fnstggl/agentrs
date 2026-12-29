# A prior can improve learning or prevent recovery

[Locked design and code](https://github.com/fnstggl/agentrs/blob/02c2856a78efbad16b3effc3540123165fd7b8c4/evidence/edit_plan.md). The investigator learned which joint changes of threshold and angle to try from 16 anonymous tasks. We varied the relationship between past and future changes, keeping the input rows, noise and nesting of each pair fixed. Each problem required composing two learned operations under new wiring. See [history update](../swm/src/swm2/v3gpu/edit_basis.py) and [experiment](edit_study.py).

**The full criterion failed.** Relevant experience made a large difference, but 16 different tasks did not beat replaying the first four. A learned restriction actively harmed recovery when the old relationship stopped holding.

| Search | Related MSE at 32 | Changed MSE at 32 |
| --- | ---: | ---: |
| 16 tasks, live | .02764 | .13546 |
| Seven isotropic proposals, own purchases | .07313 | .06811 |
| Seven isotropic proposals, live rows | .09919 | .06340 |
| First four, live rows | .02328 | .14601 |
| Four repeated four times, live rows | .02235 | .14616 |
| Orthogonal history, live rows | .13916 | .01981 |
| Offset only, live rows | .10891 | .08040 |
| Frozen feature, live rows | .14712 | .16034 |

Each column has 24 recipients in 12 independent histories. The orthogonal history is mismatched on the left and appropriate on the right. All rows except frozen use 61,600 candidates per search. Comparisons that use live rows hold the data fixed and omit independent purchase choices.

On related recipients, MSE fell from .21335 at eight examples to .02764 at 32. Versus equally active isotropic search the reduction was .04550 [.02200, .07311], positive in 11 of 12 histories. The matched-row advantage over replay was -.00528 [-.01840, .00304]. A four-task prior already worked well. Its starting loss was .12079, so the 16-task arm's steeper improvement also reflects a worse start.

On changed recipients MSE fell from .42045 to .13546, yet the active isotropic alternative beat it by .06734 [.04322, .08903]. Even on identical purchased rows the isotropic alternative improved loss in all 12 histories. Replacing only the prior with the orthogonal one improved loss by .11565 [.08877, .14407]. These are paired 95% history bootstrap intervals. Starting from scratch with the same bank and final rows matched the live program in 48/48 cases.

## Mechanism and cost

The history update scores directions by marginalizing over ordered inputs and signed perturbations. It collapses the result to one line in a two-dimensional edit space. Later purchases reselect a graph and magnitude, but a perpendicular edit remains unreachable. This explains why buying more evidence cannot reliably compensate for a wrong history. The chosen family of edits and the identity of the modifiable component were supplied. No general invention or recursive improvement follows.

The panel took 382.99 CPU seconds, including 68.36 to build banks and 3.05 for all three teaching streams. Each history used 1,376 initial practice labels and 768 later labels in the live stream. Replay uses 192 distinct responses repeated four times. Each live recipient required 1,540,000 fits and 24 new labels. All recipient runs and controls together used 184,166,400 fits. The isotropic solver requires no extra direction training. Equal search budgets do not imply equal total cost.

[Summary](edit_panel.json) and [independent check](edit_audit.json). Reconcile from both halves of the archive with

```sh
python evidence/edit_study.py read evidence/axis_?.jsonl
python evidence/check_edit.py evidence/axis_?.jsonl
```
