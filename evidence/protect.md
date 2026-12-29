# Remember one program and still be willing to replace it

[Development diagnosis](carry.md) | [Locked replication](https://github.com/fnstggl/agentrs/blob/6e6a6764f210f61bc685af16956645c93d6a078f/evidence/protect_plan.md) | [Code](protect.py) | [Results](protect_panel.json) | [Contrasts](protect_audit.json)

## Did the fix transfer?

Yes, on 48 fresh synthetic recipients in 12 independent histories. Each method starts with eight examples and buys four more. A final program is fitted anew on those 12 and graded on 96 other examples. Each pair has related and shifted versions. Half of the recipients combine different operations in the two inner nodes, a change from the preceding evaluation. The same simulated operation families and supplied program grammar remain.

| What survives the fourth reply | With prior on edits | Without prior on edits | Fits per task |
| --- | ---: | ---: | ---: |
| Discard shortlist and rerun coarse screen | .11351 | .12639 | 143,200 |
| Retain all 32 and skip coarse screen | .06889 | .07620 | 81,600 |
| Reserve the last winning wiring and reopen search | **.03930** | **.05335** | 143,200 |

The old winner receives one slot only if it would otherwise be discarded. It gets no score bonus. Like each competitor it must earn its place on the new data and choose among 125 possible modifications. No exam labels decide what to preserve. Search costs count candidate fits, not exact operations per fit.

Within a column all three arms saw the same offers and purchased identical labels. The driver checks the input forecasts and errors, initial loss and identity of the 11-row winner. The intervention changes the final screen only. The mean error reduction over restarting was .07420 [.02420, .13504]. The protected program improved 10 tasks and tied 38. Compared with keeping the initial shortlist it improved nine and tied 39, saving .02958 [.00977, .05442] at higher compute. For each contrast seven whole histories improved and five tied. All intervals are paired, resampling the 12 histories 5,000 times.

The protected method started at .22591 MSE with eight labels. At twelve its mean was .03930 and median .01362. It improved over its own initial prediction on 47 of 48 recipients. The corresponding direction-blind method began stronger at .18994 but ended at .05335. Its final disadvantage was .01405 [.00577, .02295]. Both methods still had the base operations learned from earlier practice. This comparison also changes how the 125 proposals are distributed. See the [matched-history test](which_plan.md).

| Subgroup | Restart | Keep all | Protect one | Protect one, no direction |
| --- | ---: | ---: | ---: | ---: |
| Earlier nesting | .15651 | .06326 | .02894 | .04467 |
| New nesting | .07050 | .07452 | .04967 | .06203 |
| Related shift | .12248 | .02113 | .00771 | .03252 |
| Orthogonal shift | .10453 | .11665 | .07090 | .07418 |

The last two rows show a major limitation. Changed-task MSE remains about nine times related-task MSE. The direction advantage there was only .00328 [-.01612, .02645]. On different nesting, the advantage over restarting had a lower bound of zero. These are overlapping subsets. Broad transfer remains open.

## What it cost

The replication used 35,328,000 candidate fits and 280.43 CPU seconds, including 76.78 for history construction. The measured time for the 48 protected deployments, including initial and previous-program grading, totaled 34.07 CPU seconds compared with 33.46 for full rescreening and 32.17 for retaining all. The initial bank consumed 1,376 labels per history, and direction learning consumed another 768. The direction-blind method needs only the bank. Every final readout fits just a slope and an intercept. The operation weights and structure are reused.

A [secondary reference](context_cost.json) fits kernel ridge on these same rows. It selects by leave-one-out error among Gaussian and polynomial kernels and three regularization strengths. Its loss at eight and twelve was .59408 and .39717. Four repeated rows gave .60346. The first four passive offers gave .36902, so the investigator's chosen rows are not universally better for a different estimator. The kernel receives no previous tasks and uses far less computation. Despite the large final gap, the investigator's absolute loss reduction from four answers did not beat that of the kernel, difference -.01030 [-.10942, .08084]. This is a secondary reference, not an all-in, matched-cost ensemble win.

## Recheck

```sh
python evidence/protect.py read evidence/protected_?.jsonl
python evidence/audit_retention.py protect
python evidence/context_cost.py evidence/protected_?.jsonl
```

The last command includes a timing field. The separate reader checks equality of observations within interventions, history identities, candidate counts and paired differences, including sensitivity to leaving out each extreme.

## Why did the worst five still fail?

This is a retrospective diagnosis of all five protected losses above .1. Each was in the changed condition. Together they accounted for most of the remaining error. [Code](error_floor.py) and [records](floor.jsonl) include the paired related cases. The live algorithm was frozen before this analysis.

| History | Live | Best possible among finalists | True wiring family, fit on support | Best in true family | Best with denser changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | .38015 | .12633 | .12788 | .00117 | .00117 |
| 2 | .46925 | .11470 | .02074 | .02074 | .01348 |
| 4 | .13118 | .05112 | .13118 | .05112 | .00194 |
| 8 | .17845 | .12365 | .07561 | .01546 | .00321 |
| 9 | .11138 | .02269 | .15392 | .02269 | .00102 |

Only the live column measures the method. The two true-family columns use knowledge of the generating tree and allow all 16 combinations of argument order and sign for the two learned operations. The dense column adds 1,024 perturbations to the original 125 and retains privileged wiring. All readouts are freshly fitted on 12 observed labels. Each "best" column then selects on the 96 grading outcomes. This is deliberately privileged and cannot be used to select a deployed solution. It bounds what the indicated finite candidate set could have achieved on these particular examples.

Histories 1 and 8 retained none of the true wiring variants. In history 2 at least one variant survived, but its best possible grade still missed the best member of the full true family. In history 4 changing the selection rule within the existing finalists could never have matched the denser family. In history 9 even the existing finalists offered a large improvement. More options alone can make selection worse. For example, choosing by support fit in history 2 worsened from .02074 to .05734 after adding the dense candidates to the true family.

The experiment took another 67.89 CPU seconds. It reran ten deployments, reconstructed ten coarse screens and examined 24,384 additional fine fits per recipient. The GPU and CPU worker campaigns contributed no new data to this analysis.

## Does the content of the history matter?

[Attribution design](which_plan.md) | [Implementation](which_history.py) | [Results](which_panel.json) | [Audit](which_check.json)

We reran all 48 deployments and reproduced their actions and outcomes. Every alternative has the same 25 proposals along a learned direction and 100 on the disk. We changed only the history used to estimate the direction. In one control the 16 previous tasks changed along a perpendicular axis. In another, we replayed just the first four tasks four times. The latter has the same number of updates, but fewer unique observations.

| MSE after 12 observations | Original history | Perpendicular history | Replay |
| --- | ---: | ---: | ---: |
| Original shift direction | .00771 | .04599 | .03207 |
| Perpendicular shift direction | .07090 | .08854 | .11317 |

The first comparison is persuasive in isolation. The other direction is the critical check. The perpendicular history should help the perpendicular tasks, and it failed to do so on average. The matched-direction benefit across both directions was .01032 [-.01609, .03116]. Eight histories favored matching. On related tasks the advantage over replay was .02436 [-.00031, .06620]. Neither passed its criterion. The statistics show no reliable benefit of diversity here, even though the point estimates favor more experience. This was further analysis of the same cases, not a second replication.

Swapping the history changed the purchased sequence in 46/48 cases. Replaying four tasks changed it in 10/48. The procedure uses its history, but better use of relevant experience is a separate test. All three arms together took 188.95 CPU seconds including 82.49 for prior construction and 20,620,800 recipient fits.

```sh
python evidence/which_history.py read evidence/which_panel.jsonl
python evidence/check_history.py
```

## Did history change which evidence was gathered or what the agent did with it?

History 2 was the largest negative contribution to the matched-history contrast. I selected it retrospectively and crossed the rows chosen under each prior with all three decision procedures, preserving order, procedures and fresh refits. The original actions were forced and all 12 diagonal results reproduced. This is a case study.

| Which policy purchased the rows on history 2, changed, second nesting | Original decider | Perpendicular decider | Replay decider |
| --- | ---: | ---: | ---: |
| Original | .46925 | .47621 | .46925 |
| Perpendicular | 1.16452 | 1.22225 | 1.16452 |
| Replay | 1.51516 | 1.50963 | 1.51516 |

Changing the interpretation of the original evidence moved this error by less than .007. Changing the purchased rows while keeping the original decider moved it by as much as 1.046. None of the nine outcomes was good. On its related twin the same original rows yielded .00270, .64186 and .43472 under the three different deciders. There the interpretation itself was important. These effects can interact. A robust measurement strategy must be tested on both matching and misleading histories.

[Source](case_two.py) and [all four matrices](case_two.json). Reproduce with `python evidence/case_two.py`. Includes 36 solver calls, 5,155,200 fits and 33.61 CPU seconds. No training or selection on held-out answers was added.
