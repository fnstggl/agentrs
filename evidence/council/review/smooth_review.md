# Paired practice and uncertain-incumbent review

## Reconstruction

A separate bitset implementation regenerated all 8,512 installations twice. It assigns a priority to each role, toggles both directions of each exceptional pair, tracks the index of the incumbent and applies the common uniform draws after each true transition. It reproduced the individual and split digests in both practice archives. The additional column paid 272,384 traces and 2,996,224 actions. The two columns jointly paid 544,768 traces, 5,992,448 actions and 4,358,144 displayed bits. The additional raw units and meter sums also matched their local records.

Of the paired installations, 6,352 reversed at least one comparison. Exactly 6,341 resulting tournaments had a cycle. This test uses distinct outdegrees in a complete tournament as a characterization of a total order. The observed tapes differed on 6,333 installations. Both versions give the same opening and temporal targets, with 11,802 changed displayed duel labels. The one training orientation error persisted. These are paired changes to the same simulated installations, with no additional independent training histories.

## Path calculation

For each word the independent reader considers all 256 hidden acceptance sequences under each policy. The incumbent before time t is the role at the most recent earlier acceptance, or the opening role. A comparison with idle wins for an active challenger. Ties with the incumbent and idle challenges fail. Under appeal, repeated opponents count once. Two different active opponents distinct from the challenger give acceptance probability 3/4. A comparison to the challenger itself cannot win.

A path's numerator is the product over eight decisions of its transition weight in fourths and its observed-bit weight in 150ths, using 137 for agreement and 13 otherwise. The common denominator is 600 to the eighth power. A time-index incidence matrix sums each path into its possible incumbent positions. The policy weights multiply the per-word likelihoods over the requested prefix, then normalize. Evidence channels use the corrected display itself even when the path assumes another outcome. This is exact marginalization under the stated independent-comparison surrogate. It does not recover a posterior over persistent rankings.

* For both practice columns and all histories, the reader compared 68,096 hard and 68,096 smoothed tensors at lengths 4, 8, 12 and 16. All smoothed values agreed after float32 rounding. All hard values, 238,336 comparison targets and 102,144 policy probes agreed.
* The four buyers supply 160 tapes. At all five lengths through 32, the reader checked 800 smoothed tensors containing three million values. The maximum discrepancy against the double calculation was below 6.87e-7.
* The only differences after float32 rounding were 12 small positive values at 32 in Climb Appeal groups 375500, 375505 and 375507. An integer branch enumeration with exact rational mode mixing certified the correctly rounded values on those three inputs. The largest difference was below 5.69e-14. No signs or zero masks changed. On the submitted float32 network, replacing the affected features by the exact rounded values left the full logits and policy outputs identical for the initial, Smooth, Both and Scramble states.

## Validation

Independent double-precision inference produced the following mean joint losses over eight histories. Lower values are better. The two columns use the same held installation IDs with the paired change of law.

| Training and evidence | Ordered validation | Exception validation |
|---|---:|---:|
| Initial, hard | 0.837278 | 0.835136 |
| Initial, smooth | 0.836128 | 0.834421 |
| Original, hard | 0.501854 | 0.601363 |
| Original, smooth | 0.502156 | 0.604222 |
| Exceptions, hard | 0.520595 | 0.564594 |
| Exceptions, smooth | 0.520104 | 0.565880 |
| Exceptions, smooth and shuffled | 0.838684 | 0.837009 |

The additional initialization scores on exceptions and both initial smooth scores are reader diagnostics. The original hard initialization on ordered validation and all trained and shuffled scores have recorded references. The maximum absolute difference in a reported loss was below 1.10e-7. All 32 new states had matching treatment and weight commitments, recorded batch orders and 384 scheduled steps per model. The shuffled assignment retains the same nine fixed points out of 8,000 as the original control. In these results, training with exceptions improves the mean on exception validation. Smoothing adds no clear incremental validation benefit. These held single-order tasks do not establish performance on majority voting.

The reference side uses the supplied feature functions, PyTorch random schedules and float32 inference for exact score-byte comparisons. The separate side uses the earlier NumPy reader. No retraining, timing replication, conventional solver audit, superiority test or approval is implied. The reviewer contributed to the conventional solver, which is outside this check.

## Reproduction

From the evidence root use NumPy and CPU PyTorch. The four reader commands give the receipts named after the modules. Append `--cache work/.cache/council` to the first and third readers to compare the local raw units, training records and original meters if available.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest council.review.test_smooth_read
python -B -m council.review.exception_read
python -B -m council.review.path_read
python -B -m council.review.smooth_models
python -B -m council.review.smooth_rounding
```
