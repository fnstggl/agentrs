# What actually changed when the learner bought evidence?

[Locked plan](https://github.com/fnstggl/agentrs/blob/77eca1030dc605e8830f8352076cccd323308a28/evidence/revision_plan.md). Two synthetic studies. Every final estimate fits a new slope and intercept on the purchased rows and scores 96 other inputs. Error is mean squared error (MSE). Intervals use the 2.5 and 97.5 percentiles of 5,000 paired resamples of complete practice histories. These intervals describe sampling uncertainty inside the respective generators.

## Input replacement in the Python investigator

Two possible inputs agree on eight observations and on 40 of 48 offers. Each pair has the same initial evidence and opposite answers about which input matters. A pair of learned operations is available. A search over 8,800 signed trees predicts outcomes on offers before receiving a reply. The live linear stopping policy was fitted on prior trajectories and can stop immediately. See [tied_inputs.py](tied_inputs.py), [stopping study](stopping.md) and [the tree interpreter](../swm/src/swm2/v3gpu/combine.py).

Across 12 histories, 48 pairs and 96 recipients, the deployed tree used the correct input and excluded its duplicate 95 times. This counts input participation only. The first proposed measurement broke the tie in 43 of 48 pairs. The live agent bought 177 responses, changing its tree in 50 cases.

| Fresh fit | MSE | Excess over live, paired 95% interval |
| --- | ---: | ---: |
| Initial tree, final rows | .26418 | .25730 [.19062, .32628] |
| Other twin selects tree, true rows refit | .50474 | .49787 [.37120, .63075] |
| Selected tree | .00687 | reference |
| Clear state and search final rows | .00687 | zero in all 96 |

This identifies a benefit from changing what gets computed. The search recomputes the winner from the rows every time. A complete restart has access to all the same information. The match rules out credit for remembered recipient state beyond the purchased evidence. It does not tell us which rows a different policy would have bought.

Both stronger policy claims failed. At two purchases passive sampling got .25179, disagreement .02437 and greedy linear D-optimal design .02431. The D-optimal minus disagreement interval was [-.02260, .02556]. Pricing each label at .003 MSE, the tuned variance threshold beat the learned linear stop by .00277 [.00007, .00699]. It bought 1.57 labels on average versus 1.84. The single live error above .1 was history 11, pair 3, side 0. Both twins stopped at eight. For this side the first available purchase would have reduced .19533 to .00141. The result suggests testing an explicit estimate of the cost of stopping early.

Per history the component bank consumed 1,376 practice labels. The panel used 2,402,400 live candidate fits and 38,860,800 control and reconstruction fits. Total process time was 144.80 CPU seconds including 73.65 for practice. The prior stopping archive and policy fit are additional costs, shared across the panel. See [results](pytied.json) and [audit](pytied_audit.json).

## Revising the operation itself

[Standalone implementation](revision.cjs) using the [earlier paired world](tied.md). The learner has 128 measurements of each component. A penalty on polynomial degree and splits reduced false splits of a smooth component from 22/24 histories to 0/24, retaining 23/24 real splits. This by itself gave no clear overall quality advantage on unchanged tasks. We then let the investigator change a split by up to three steps of .16 in either direction. Each proposed offset applies at every use of that component in the program. It searches the wiring and offset jointly after each purchase. The investigator sees no change labels.

| 24 histories, 96 recipients per regime | Unchanged | Translated | Rotated |
| --- | ---: | ---: | ---: |
| Frozen operation, search on live rows | .01231 | .13653 | .09936 |
| Frozen operation, own active purchases | .01187 | .10943 | .09256 |
| Revisable operation, disagreement | .01332 | .02147 | .07962 |
| Undo offset only, retain selected wiring | .01204 | .07281 | .08723 |
| Revisable operation, D-optimal design | .01026 | .01933 | .06469 |

For translations, error at 8, 9, 10, 12 and 16 observations was .13173, .08528, .03848, .02252 and .02147. The locked contrasts passed. The live procedure reduced MSE by .11506 [.06637, .17865] versus freezing on identical rows, .08796 [.05501, .12438] versus freezing with independent purchases and .14450 versus crossed selection. Undoing just the offset cost .05134 [.03255, .07282]. The selected offset changed after eight observations on 62/96 problems. The unchanged harm was within .01, though 14 unnecessary edits remained.

The benefit depends on the available edits. For rotations the undo contrast was .00760 [-.00315, .02034]. The contribution of actually moving a split remains uncertain there. For translations the equally expensive D-optimal control was competitive, with a difference of -.00214 [-.00945, .00442] versus disagreement. Erasing and rebuilding matched in all 288 cases.

The supplied search family contains translations. This is evidence of useful selection within a designed family. It leaves open whether experience can teach the learner which edits to consider. The revisable search used 12,830,400 live fits per regime versus 1,900,800 for the frozen run. The panel including controls used 60,350,400 fits per regime, 18,046 candidate surface fits for the new banks and 68.54 CPU seconds overall. Timings exclude pilots. The comparisons establish no all-in cost advantage. See [results](rev.json) and [audit](rev_audit.json).

## Check the archives

The [independent reader](check_revision.py) imports neither investigator. It checks history and recipient identities, purchase and restart consistency, cost counts and paired sensitivity to removing the best or worst history. It reaggregates saved scores. Recomputing predictions requires the full commands in the locked plan.

```sh
node evidence/revision.cjs read evidence/revision_??.jsonl | cmp - evidence/rev.json
python evidence/tied_inputs.py read evidence/py_pair_?.jsonl | cmp - evidence/pytied.json
python evidence/check_revision.py py evidence/py_pair_?.jsonl | cmp - evidence/pytied_audit.json
python evidence/check_revision.py node evidence/revision_??.jsonl | cmp - evidence/rev_audit.json
```
