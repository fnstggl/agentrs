# What the learner could not represent

[Plan](weave_plan.md) at 6015cb2 · [Ordered trees](../swm/src/swm2/v3gpu/weave.py) · [Episode](../swm/src/swm2/v3gpu/refine.py) · [Driver](weave_trial.py) · [Reader](audit_weave.py) · [Scores](weave_results.json) · [Bank costs](weave_banks.jsonl) · [Rows 0](weave_0.jsonl) · [1](weave_1.jsonl) · [2](weave_2.jsonl) · [3](weave_3.jsonl) · [4](weave_4.jsonl)

**Broader structural search passes. More distinct experience fails the locked acquisition criterion.** These results apply to generated numerical systems with two reusable operations. The system learns the operations from previous problems within each history. The code supplies the operation families and a procedure for fitting and composing them.

## An exclusion in the previous algorithm

For three instructions the old enumerator allowed only a left chain or a balanced tree. If a noncommutative instruction needs a computed value in its second operand, a permutation of raw inputs generally cannot reproduce that. The new generator recursively splits leaves, assigns operations and binds variables. With five columns it generates 5,320 typed wirings before signs, up from 2,200. Subexpressions remain trees with distinct input leaves and at most three calls. The researcher did not invent this broader language on its own.

Each new screen checks all 21,280 signed wirings once, then six gate edits on 6,720 survivors. The old screen checks seven views of every signed wiring. The two screens and fine search together cost 143,200 candidate fits per episode in either solver. The new solver also changes the allocation of search. We cannot attribute the whole difference to representability. The old solver performed similarly on balanced trees already in its language, which is consistent with the proposed explanation.

## Locked results

Twenty independent histories each have two convention-following chains, a twin of the second chain with the final attachment reversed and a balanced program. The twin shares its inputs and additive noise but has its own responses from the first observation. This does not test detecting a switch after eight identical examples. Each recipient gives eight labels and four purchases from 48 offers. The learner predicts before each purchase, then exports eight programs using systematic quantiles. Each readout is trained anew. Results average 96 held-out inputs per recipient. The primary score weights the five prefix sizes equally. Paired intervals use 5,000 whole-history resamples. They are marginal.

| Search and practice | 8 | 9 | 10 | 11 | 12 | Average | Never reached .1 | Ended over .1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Old templates | .26909 | .24067 | .23227 | .25044 | .18894 | .23628 | 41 | 46 |
| Expanded, flat prior | .14146 | .10726 | .09816 | .08196 | .04048 | .09386 | 7 | 8 |
| Two problems repeated | .13895 | .10530 | .09265 | .07801 | .04405 | .09179 | 4 | 6 |
| Four problems repeated | .13406 | .09419 | .09572 | .07180 | .03847 | .08685 | 4 | 6 |
| Twelve different problems | .13437 | .09490 | .08498 | .07504 | .04542 | .08694 | 4 | 6 |
| Flat on twelve-task purchases | .14146 | .10863 | .09084 | .07999 | .04303 | .09279 | 4 | 5 |
| Twelve tasks, geometric design | .13437 | .10351 | .08894 | .08501 | .05224 | .09281 | 8 | 9 |

Flat expanded search reduced average loss by .14242 [.09396, .18967] versus the old templates, winning 19/20 history means. This is a 60.3% reduction. Gain on matched chains was .20369, reversed twins .16680 and balanced trees -.00451. In the flat arm, 64.4% of the final program slots used a formerly excluded shape. The problem generator deliberately includes shapes outside the old grammar. It would be a mistake to generalize the percentage to unrelated tasks.

## Why more experience stalls

For each parent-child type the learner stores two soft counts, for left and right. Counts come from the approximate posterior over 13,440 fits per short practice task. The log relative frequency of the observed operand position biases both survival and final weight. Each block of four tasks covers all four relationships, shuffled. The learner sees only numerical inputs and outputs. Replaying four tasks identified 80/80 preferred positions just as full practice did. The mean probability assigned to the correct side moved from .851 to .861. Two repeated tasks reached .692. The memory holds just four binary preferences. It cannot represent when a specific exception is likely.

Across all problems, the twelve-task gains were .00692 [-.00307, .01958] over flat, .00485 [-.00155, .01310] over two and -.00009 [-.00097, .00074] over four. It helped relative to flat on matched chains by .01941 [.00349, .04234] but hurt on reversed twins by .01063, just beyond the .01 tolerance. The advantage over flat on identical purchases was .00585 [.00099, .01244]. Against the label-blind design it was .00587 [-.00181, .01494]. That last contrast does not establish better experimentation.

At the last prefix twelve tasks lost to four by .00695. One reversed twin, history 6 recipient 2, contributes .52123 / 80 to that difference. Its loss fell from .62401 to .10278 when the full learner restarted with the four-task arm's purchases. This is evidence about a particular acquisition path. It does not license dropping the recipient. The first four practice tasks already give the estimator every type of input it expects. Scaling the same memory further has low priority.

## Secondary conventional comparison

[Code](weave_reference.py) · [Data](weave_reference.json)

| Estimator | 8 | Same 12 | Passive 12 | Passive 32 |
|---|---:|---:|---:|---:|
| Support cross-validation over 15 kernel fits | .40248 | .33171 | .32929 | .20526 |
| Marginal likelihood mixture over 465 kernel fits | .33488 | .28445 | .26707 | .16726 |

The second estimator averages over all nonempty variable subsets, five kernels and three noise levels. It integrates an overall scale. These target-only baselines have no practice histories. They are cheaper, use different inductive biases and are distinct from the worker's conventional ensemble. This comparison measures the value of the complete specialist on these problems. It cannot establish equal all-in efficiency.

## Does anything actually persist across observations?

[Restart experiment](weave_reset.py) · [Audit](audit_resetw.py) · [Results](resetw_results.json) · [Rows 0](resetw_0.jsonl) · [1](resetw_1.jsonl) · [2](resetw_2.jsonl) · [3](resetw_3.jsonl) · [4](resetw_4.jsonl)

[Intervention](weave_ablate.py) · [Retention alternative](../swm/src/swm2/v3gpu/rescue.py) · [Audit](audit_cutw.py) · [Results](cutw_results.json) · [Rows 0](cutw_0.jsonl) · [1](cutw_1.jsonl) · [2](cutw_2.jsonl) · [3](cutw_3.jsonl) · [4](cutw_4.jsonl)

The registered fresh restart used all twelve rows together, six radial views of every wiring and 124 finalists. It got .08006 versus .04542 for live. Two things changed besides the availability of earlier work. The restart dropped the unedited view and widened the shortlist. Both could matter. I ran two further studies on the same recipients after reading these outcomes. All follow-up intervals are exploratory.

| Final search | Fits per task | MSE |
|---|---:|---:|
| Registered restart, six radial, 124 finalists | 143,180 | .08006 |
| Six radial, 32 | 131,680 | .09727 |
| All seven, 32 | 152,960 | .08334 |
| All seven, 124 | 164,460 | .07086 |
| Exact last screen alone | 65,600 | .07898 |
| Interactive, cut retention | 143,200 | .07898 |
| Replay same twelve rows in shuffled order | 143,200 | .06805 |
| Interactive, preserve incumbent | 143,200 | .04542 |
| Interactive, preserve incumbent and other high-mass candidates | 143,200 | .04448 |

The live screen reserves one of 32 slots if it would otherwise lose the signed wiring selected at eleven observations. The prior finer search has tried 125 changes to its gate. The last coarse pass may discard that wiring on the strength of only one or seven gate settings. Rescuing it gives the finer pass another opportunity to optimize the gate. All readouts are refit. The recipient is never graded using saved predictions.

Turning off that one safeguard preserved every purchase and recorded forecast and exactly reproduced the last-screen-only loss on 80/80 recipients. The gain from retaining it was .03356 [.01346, .05638]. Thirteen recipients improved and one worsened. The other 66 were unchanged. Refitting the initial collection at twelve rows scored .13465. Keeping the initial answer fixed is a poor explanation of the improvement. Reordering the same purchased rows and repeating the whole search lost .02263 [.00244, .04623] versus original order. The offline solver has the same accessible observations, but the first eight and the order of the last four differ. It could reproduce the live result by replaying the original order. There is no evidence for extra knowledge inaccessible in the trajectory.

The further retention variant reweights previous programs by their last prediction error, sums weight per wiring and reserves at most eight places including the incumbent. This gained .00094 [.00018, .00187] but did not reduce the six terminal failures over .1 and the gain did not survive shuffled acquisition. Keep the single incumbent as the default. The retention mechanism is engineered. It supplies a causal example of useful state inside one investigation. It does not establish autonomous improvement of that mechanism.

## Cost, validation and scope

The locked study measured 165.92 CPU seconds for 20 operation banks and 511.31 for the panel including 83.08 for loading and practice. Base and edit-direction learning used 2,144 observations per bank. Each structural training arm used 161,280 fits per bank, with 384 exposures from either 64, 128 or 384 unique rows. Total structural practice was 9,676,800 fits. The 640 scored episodes used 91,646,400 solver fits counting rejections, plus 8 fresh readouts per initial, intermediate, final and held-set evaluation where applicable. The locked study times including grading were 74.8 CPU seconds for old, 47.0 for flat, 48.3 for full across the 80 recipients each. Trials shared banks. CPU work for the additional conventional checks was 4.16 seconds and for restart and intervention diagnostics 180.44 and 175.81. The diagnostic restart cached coarse ranks across widths. No all-in efficiency gain over systems without prior training is inferred.

Independent arithmetic recovered the primary means and the 19/20 history count. The reference script regenerated inputs and checked the 2,240 forecast errors against the actual purchased answers. The reader rejected duplicate histories, reversed restart IDs, a duplicate input leaf and a nonfinite loss. The local test suite passed 44 tests. The coarse emitter originally returned an unnormalized gate in a test while its vectorized search used normalized coefficients. It was corrected and tested before the lock. Test-only and public development data were used. No worker campaign changed.

The next useful question is whether a learner can extract **new reusable multi-step computations from experience**, when local edge counts are identical across conditions. Give both learners the same primitives. Hide which longer constructions recur. Compare to replay, a history from another source and an equally funded generic search. Test whether the learned structure helps, then make it misleading.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# From the repo root, with the public rows and a regenerated local cache
python evidence/fork_banks.py operation_cache 13639000 {0..19} > /tmp/weave_bank_costs.jsonl
python evidence/weave_trial.py {0..19} > /tmp/weave.jsonl
python evidence/audit_weave.py /tmp/weave.jsonl
python evidence/weave_reference.py /tmp/weave.jsonl
# Follow-ups read the original committed rows for exact trace checks.
python evidence/weave_reset.py {0..19} > /tmp/reset.jsonl
python evidence/audit_resetw.py /tmp/reset.jsonl
python evidence/weave_ablate.py {0..19} > /tmp/cut.jsonl
python evidence/audit_cutw.py /tmp/cut.jsonl
python -m unittest discover -s evidence -p 'test_*.py'
```
