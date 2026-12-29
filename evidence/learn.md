# Does practice teach the investigator how to acquire evidence?

[Prospective plan and frozen policy](https://github.com/fnstggl/agentrs/blob/592a7def23898885b40631374efb04cb602fa45d/evidence/learn_plan.md) · [Results](learn_results.json) · [Training and diagnostics](learn_validate.json)

**Feedback improved experimental choices in both panels. Additional practice helped only on the original distribution. The trained buyer did not beat the best simple strategy.** The stricter acquisition test failed in both panels.

### What changed

The [previous experiment](design.md) used a planner that assumed transfer and a reader that could reject it. The new [belief update](learn_belief.cjs) keeps the same two explanations in both places. Each candidate has an executable sensor tree, an effect location, a signed strength and a readout. A common switch orientation predicts one sign across settings according to the learned rule. The other explanation treats the signs as independent. Each response multiplies the weights of both explanations by their respective likelihoods. Keep the alternatives alive even when the current best graph changes. We verified that all four- and eight-purchase single-graph losses are identical to refitting the inference model from scratch. The state implements a reusable computation, not extra information.

The [designer](learn_action.cjs) draws 32 weighted hypotheses. It estimates whether a proposed input would separate temporal wiring, effect location or transfer hypotheses. It also estimates how different their other predictions are. All buyers except passive explore 120 real-valued settings per purchase. Switch addresses are assigned. The planner uses a sampled sign for independent orientations on a proposed measurement and their mean for other questions. This is approximate. The resulting acquisition score is a learned linear function of 19 engineered features. It has separate weights before the first, second/third, and later readings.

For [practice](learn_practice.cjs), the same state branches over 12 possible settings. Each branch commits a graph, refits it and measures MSE on independent practice questions. Train by within-state ridge regression on negative log(.004 + MSE). Only one action advances the history. The procedure sees 96 source histories, each with two recipients, eight steps and 12 alternatives, or 18,432 graded forks. The 24-history control uses the first quarter. The pooled control sees every same fork with one score for all stages. The trained blind control retains only the input features. In the forecast control the planner sees its predicted means, while the final graph receives the true observations. All learning and all comparisons here are in simulation.

### Results

The 96 new histories in A use the original distribution. B has another 96, reverses the hidden timing change, and widens the range of effect magnitudes. It changes two factors together. Each history contributes a related and unrelated recipient. Eight initial steady readings are common. Report MSE on 96 future questions per recipient. Refit holds the graph chosen after four purchases unchanged, then fits it using 32 rows total. Lower is better.

| Policy | A +4 | B +4 | A refit | B refit |
|---|---:|---:|---:|---:|
| Passive | .06252 | .06658 | .05675 | .05847 |
| Trained blind | .05234 | .06667 | .04638 | .06040 |
| Forecast substituted during planning | .05255 | .06566 | .04342 | .05390 |
| One score for all steps | .04991 | .06270 | .04132 | .05401 |
| 24 histories | .04779 | .05598 | .03992 | .04647 |
| 96 histories | .04416 | .05678 | .03598 | .04842 |
| Fixed wiring-first strategy | .04586 | .05410 | .03954 | .04759 |
| Fixed impact strategy | .05181 | .05302 | .04567 | .04832 |

* The learned strategy improved on four passive purchases by .01836 [.00820, .03024] in A and .00980 [.00121, .01963] in B. In B this came mostly from unrelated cases, with .09294 vs .11462. Related cases were .02063 vs .01855 and the upper harm limit .01153 missed the .01 criterion.
* The effect of telling the planner the true replies instead of its forecasts was .00839 [.00410, .01326] and .00887 [.00014, .01774]. Both also beat the trained blind policy. This is evidence that replies let the algorithm buy better measurements. It was narrowly positive on the shifted panel. Intervals are pointwise paired bootstrap estimates.
* The additional 72 histories helped in A by .00364 [.00052, .00705] but the change in B was −.00081 [−.00551, .00319]. Neither the advantage over wiring-first nor the advantage over the equal-practice pooled policy replicated. No causal credit to a better researcher across generations.
* Passive eight scored .04232 and .04910. Its all-graph average scored .04118 and .04848. Neither four-versus-eight test passed. Eight initial readings make these comparisons 12 versus 16 total observations.

### Why the shortfall persists

[Post-test diagnostics](learn_diagnose.cjs) recomputed every first four replies and exported graph with the batch reader. On related recipients, exchanging actual replies for those of an alternative clock during graph selection alone raised loss from .01327 to .14191 in A and from .02063 to .15633 in B. Restoring replies restored the artifact.

Providing the actual tree AND site in the diagnostic grader reduced related B loss from .02063 to .01032, but unrelated B was still .08801 versus .09294. Providing both correct structure and whether the source was relevant gave .00521 and .07820. The latter is a diagnostic substitution, not a lower bound or an available policy. Independent switch mappings leave considerable residual uncertainty. An unrelated mapping cannot generally be predicted on a never-seen setting from these four readings.

The learned strategy chose nearly zero initial strength, then mean strengths .40, .70 and .74 in A. It assigned only .70 mean reuse probability to related recipients after four readings. Every exactly zero intervention loses a chance to compare signs. The average maximum possible reuse probability under this model was .77 in A and .76 in B for related cases. That is the price of isolating wiring. The approach still uses a fixed mutation language and a human-specified learning rule.

### Costs and reproduction

Training forks took 122.829 summed seconds. Source history construction took 397.861/395.245 summed seconds for A/B and source estimation took 258.921/246.845. Multi-arm evaluation took 240.161/177.016 summed seconds. Diagnostics added 71.699. Recorded acquisition times across recipients were 17.318/14.852 s for the learned four and 5.972/3.900 s for passive eight. These concurrent CPU measurements include initialization and fixed arm ordering, so cannot establish an isolated speed ratio. Earlier practice, discarded alternatives, and graph evaluation also cost work. There is no all-in compute win here.

In a disposable copy of evidence, use Node 24. Practice inputs are the archived gate_src blocks 0–23. Stored [training records](learn_validate.json) include every chosen index and candidate loss rounded to eight decimals. To reconstruct exact features and fit use the following. Timing fields will vary. If regenerating the validation object with newly measured times, regenerate the weights file in the same run. To regenerate learnsrc, run challenge_history.cjs on successive four-ID blocks in 16100–16195 and 17100–17195, then value_source.cjs on the resulting learnbase files. The planner's particle score function was subsequently exposed as a reusable interface for the SQLite study. The original implementation is pinned in the plan link.

```sh
for i in $(seq 0 23); do node learn_practice.cjs gate_src_$i.jsonl > learn_practice_$i.jsonl; done
node learn_fit.cjs > learn_weights.json
for i in $(seq 0 47); do node learn_panel.cjs learnsrc_$i.jsonl > learnscore_$i.jsonl; done
node learn_read.cjs > learn_results.json
node learn_diagnose.cjs $(seq 0 47) > learn_diagnose.jsonl
node learn_validate.cjs > learn_validate.json
```
