# Learning in the presence of one bad observation

[Locked plan](https://github.com/fnstggl/agentrs/blob/cc0c44cb24784482ebe5f33330d0b8328a2461a4/evidence/suspect_plan.md) | [Method](suspect.cjs) | [Runner](suspect_panel.cjs) | [Results](suspect_results.json) | [Independent arithmetic](suspect_audit.json)

**Primary test failed.** A robust inference procedure solved the motivating case, then failed to beat the conventional controls reliably on 128 new histories. It did improve the response to a deliberately stale measurement in a separate test. A generic prior achieved essentially the same benefit as one learned from experience.

| Method | Ordinary 12 | Ordinary 32 | Stale 12 | Stale 32 |
|---|---:|---:|---:|---:|
| Ordinary | .00695 | .00664 | .11906 | .09958 |
| Exclude ambiguous component rows | .00731 | .00705 | .13105 | .10788 |
| Previous learned ranking | .00865 | .00883 | .13807 | .13026 |
| Learned prior alone | .01079 | .01016 | .12409 | .10649 |
| Generic robust | .00580 | .00564 | .01793 | .00913 |
| Robust with eight histories | .00580 | .00567 | .01990 | .00952 |
| Robust with 64 histories | .00814 | .00753 | .01766 | .00969 |
| Last method on ordinary purchases | .00604 | .00588 | .02315 | .01166 |

Mean squared error on 96 grading windows per recipient. The same tree is fitted from scratch with a common ridge readout at 12 and 32. Two recipients per history. Intervals resample histories within shape. Do not pool the two tests. The 32-history stress panel intentionally gives the approach a favorable setting.

### Where to use the change

On the primary panel, the generic method's mean advantage over ordinary inference was .00115 [−.00056, .00405] and .00100 [−.00053, .00355]. Previously learned ranking was worse than generic by .00285 [.00045, .00618] and .00319 [.00052, .00689]. At eight through 12 observations, ordinary inference met .01 MSE in 4, 40, 149, 208 and 227 of 256 recipients. The full method met it in 2, 33, 141, 201 and 224. At 11 the full method lost to exclusion at 12 by .00586 [.00075, .01162]. There is no evidence of a label saving on this test.

With one stale label the full approach reduced 12-row error by .10141 [.05532, .15819] versus ordinary inference and recovered 57/64 delay vectors versus 31/64. Giving it the ordinary purchases still reduced error by .09592 [.05268, .14967]. A separate robust readout on the same tree reduced .01766 to .00915. The most probable sign and mask combination identified the stale row at 12 in 53/64 recipients. This is a useful robustness result. There is no evidence that the 64-history prior caused it. Retain generic robustness as a control in unreliable environments. Keep ordinary inference for the cheaper reference.

### Why experience lost here

[Crossing the offers](suspect_cross.cjs) for [all three primary regressions above .05](suspect_cross.jsonl) shows that a different fourth measurement alone would have reduced .31511 to .0014, .06175 to .0025 and .23742 to .0019. We kept the 64-history prior and the first three purchases and substituted the generic fourth ID. In history 106119, the maximum disagreement between the two final explanations was .083 on the paid inputs but 1.194 on unbought inputs. Changing the measurement produces different predictions and separates them. The generic and full methods also chose different graphs on the same original four replies here. In history 106117, both explanations viewed at least one row as unreliable with probability above .98. Simply maximizing disagreement can also find a fragile prediction. Selection and interpretation both matter. This analysis was conditioned on severe regressions. It cannot determine whether a new acquisition rule would help on average.

### Costs and verification

The rank-one statistics avoid rebuilding each data matrix but every deletion is scored. Per robust path, 576 initial graph evaluations and four rounds of 46,656, including rejected structures. Two signs times 9 to 13 masks give 4,302,720 conditional affine models per recipient. The same counts apply to the no-suspect control, whose deletion weights are zero. Five such paths across 320 recipients give 6,884,352,000 analytic scores. Three earlier paths add 179,712,000 nominal single fits before cache savings. Also count 256 component observations and shared component reconstruction per history, the earlier 64-history development experience and refits to estimate the prior, 16-candidate deployment selection at every stage, forecasts, both readout comparisons, pilots, verification and post-test interventions. Main and stress panel durations summed to 915.225 and 221.625 seconds across parallel jobs. No all-in compute advantage measured.

Run [the plan](suspect_plan.md), then node evidence/suspect_check.cjs on the 40 raw files in numeric order to produce suspect_check.jsonl. Run python evidence/audit_suspect.py and node evidence/suspect_cross.cjs. The [verifier](suspect_check.cjs) recomputed all stage losses from the recorded programs using a separate interpreter and explicit row removal with direct residuals. It shares the component estimator. 40,960 checks passed, maximum absolute difference 2.6e-12 or smaller. [Python audit](audit_suspect.py) verified 78 paired intervals and the decisions. No human comparison or recursive improvement follows from these tests.
