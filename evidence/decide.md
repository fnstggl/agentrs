# When should the learner abandon its previous experience?

[Locked comparison](https://github.com/fnstggl/agentrs/blob/6e250070649363aca6e8c71b8f350c0359b50ef6/evidence/decide_plan.md) | [Evidence and switch](decide.cjs) | [Live experiment](decide_panel.cjs) | [All paired contrasts](decide_results.json) | [Audit](decide_audit.json)

**Role transfer replicated on 96 fresh histories. The learned switch failed its promotion test.** The simplest evidence switch had the lowest mean under the equal mixture of conditions. Its advantage over the learned one is uncertain. Use the evidence switch as the reference for deciding when to abandon memory in this environment.

## What the ninth investigation can recover

The old procedure with eight retained programs reduced mean loss over 8 to 10 observations from .17963 to .01249 on new computations sharing a relationship. This is a reduction of .16714 [.14243, .19407], about 93%. In the [first study](path.md) it was 80%. All four delays were correct on 83/96 versus 1/96 at eight in this replication. This is a strongly structured case. Eight previous investigations supplied 2,144 observations, including component calibration. The new composition itself requires a separate 256 observations of its new parts before the eight demonstrations. The system is given a language that contains the relationship. These are not end-to-end eight-shot results.

When the new delays were independent, early loss rose from .18277 to .20438 under the same memory, harm .02161 [.00157, .04238]. The late harm seen in the first study did not replicate at 12 or 32. The cost of misapplying knowledge is real in this benchmark, but its timing and size vary across samples.

## What one reply changes

The test compares how well the full data support the proposed computation under two alternative assignments of prior probability. One favors past structural relationships. The other is uniform over the 81 time assignments. Sum the graph likelihoods under each, before choosing any single program. On settled demonstrations alone, the ratio is one. Each purchased reply changes the ratio. Retain the previous memory mixture while this ratio is at least one and switch to independent inference otherwise. Reconsider after each experiment.

After one actual reply, the simple rule kept memory on 94/96 linked recipients, rejecting it on 78/96 independent recipients. The learned rule kept it on 95/96 linked and rejected it on only 27/96 independent recipients. At four replies the rejection counts were 82 and 47 on the independent problems. These are descriptive counts. Detecting whether a rule persists and minimizing expected prediction error are different objectives. The regression learned from future offered rows, with a different distribution from grading queries. It received no labels telling it when a rule persisted.

| Method | Linked 9–12 | Independent 9–12 | Equal mix | Linked at 32 | Independent at 32 |
|---|---:|---:|---:|---:|---:|
| No memory | .06066 | .06294 | .06180 | .01500 | .01732 |
| Previous memory | .00852 | .07936 | .04394 | .00710 | .01435 |
| Equal prior odds | .01247 | .07275 | .04261 | .00991 | .01078 |
| Simple evidence switch | .01030 | .06711 | .03871 | .00713 | .01456 |
| Learned with 16 histories | .00865 | .08052 | .04458 | .00747 | .01685 |
| Crossed practice rewards | .01366 | .07904 | .04635 | .01008 | .01336 |
| Learned with 96 histories | .00867 | .07614 | .04240 | .00747 | .01524 |
| Learned, no-memory purchase IDs | .01422 | .07073 | .04248 | .01286 | .01732 |

The learned system beat the 16-history version by .00218 [.00031, .00418] and crossed training by .00394 [.00139, .00663] over the equally weighted 9–12 score. Its gain versus simple switching was −.00370 [−.01048, .00169]. It also failed to beat the old memory and equal prior odds reliably. Additional decision practice helped relative to two controls. It did not produce the best available method.

The learned system met the separate tolerance of less than .01 excess loss on independent problems at 12 and 32. Its upper endpoints were .00245 and .00173. Yet it lost by .01320 [.00352, .02309] averaged over 9–12 there. An endpoint alone would have missed the failure. With the no-memory purchases fixed, early benefit over no memory on linked problems remained .16472 [.13996, .19196]. Evidence for the structural prior is stronger than evidence for the learned policy.

## Costs and limits

The learned switch replayed the 96 preceding histories, two recipient conditions, two acquisition paths, five stages, 1,920 training rows clustered by 96 histories. It trained against subsequently revealed offers only. The new trial used 768 donor tasks and 96 pairs of recipients with shared components. The 2,105 distinct recipient states after caching and the donor states required 233,133,120 graph scores in total, including rejected programs. The recipient computation forms three posterior views per state for each decision, including controls. Count the prior experiments, component learning, question selection, 16-way medoid comparisons and refits as additional work. Panel durations summed to 771.250 seconds across concurrent jobs, excluding pilots, practice and verification. There is no all-in speed, human efficiency or recursive improvement claim.

Follow the plan, then run node evidence/decide_check.cjs with the 24 raw files in numeric order and save stdout in evidence/decide_check.jsonl. Run python evidence/audit_decide.py. [The checker](decide_check.cjs) replayed the actual learned decisions, forecasts and purchases. On the same purchased inputs it forced both candidate inference modes and checked the emitted program against the chosen mode. It also verified the pre-existing methods against the earlier compiler, and recovered the cold fits with an independent readout solve. 15,744 numerical checks passed with maximum difference below 8e-16. [Python aggregation](audit_decide.py) verified 63 paired intervals, retaining both conditions per history. The checks share the simulator and component estimator. These are synthetic results for one engineered family with a deliberately learnable structural relation.
