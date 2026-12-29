# Learning to choose a first experiment

[Plan](https://github.com/fnstggl/agentrs/blob/0c2d97db8387e3f521b4e4e1e7f11ab5ed6d2d56/evidence/horizon_plan.md) · [Replication decision](https://github.com/fnstggl/agentrs/blob/96a558c99354bb7beeb6286c61eab465b3b5d3da/evidence/horizon_replication.md) · [Conditional results](horizon_results.json) · [Fresh results](horizon_fresh.json)

**The intervention worked on behavior and failed on prediction.** Drop first-action intensity as an explanation sufficient to repair learning. Keep the [impact rule](value.md) as a benchmark. Neither an advantage over that rule nor a benefit of increasing practice from 24 to 96 histories was established.

Train a linear ranker on 4,608 paired forks, changing only which outcome supplies the target. One gets credit for the graph fitted after the first experiment. The other gets credit after a second experiment chosen by impact on the first reply. At deployment all arms use impact for the second purchase. The separate transfer gate can reject the prior. Score one exported graph on 96 held-out inputs after eight steady readings plus two purchases, then refit the same structure on all 32 readings. The refit is a separate diagnostic, never used to purchase. No latent answer enters the policy.

| First purchase | Related +2 | Related refit | Unrelated +2 | Unrelated refit |
|---|---:|---:|---:|---:|
| **Familiar sources, new interventions** | | | | |
| Immediate credit | .08968 | .07910 | .13817 | .11691 |
| Delayed credit | .08011 | .07116 | .15397 | .12263 |
| Impact | .07410 | .05980 | .17022 | .13121 |
| **Fresh sources** | | | | |
| Immediate credit | .08767 | .06907 | .15719 | .12223 |
| Delayed credit | .09616 | .07987 | .16985 | .12420 |
| Delayed, 24 histories | .10208 | .08537 | .16070 | .12264 |
| Delayed, trained through gate | .08860 | .07581 | .17693 | .13375 |
| Impact | .08743 | .07469 | .17052 | .13305 |
| Fixed first ID | .08989 | .06831 | .17646 | .13033 |

MSE, lower is better. Each panel has 96 histories with paired related and unrelated recipients. Estimate uncertainty over histories, stratified by switch type. These are two panels of the same synthetic family. With the first 96 sources, all eight calibration responses matched exactly and the new switch inputs were disjoint from the earlier evaluation.

Delaying credit changed 87/96 first actions in the first panel and 86/96 in replication. Absolute first intensity rose .164 to .714 and .173 to .702. Related loss reductions were .00957 [−.01504, .03445] and −.00849 [−.03508, .02147]. Fresh refit reduction was −.01079 [−.02948, .00814]. Fresh unrelated harm could be as high as .03185 after two, above the .01 limit. Neither panel passes. The earlier diagnostic which gave the buyer the right wiring tested entire pairs of choices. Inferring that low intensity alone caused its errors would have been wrong.

## A limit on deciding to reuse

[The gate](value_trust.cjs) compares the same unknown orientation across all m purchases to a new independent orientation on each. For fixed graph and amplitude, write L(s) for the nonnegative likelihood of an orientation sequence. The shared likelihood averages the two constant-sign sequences, while the independent likelihood averages all 2^m. Therefore their ratio is at most 2^(m−1), also after summing with identical priors on graph and magnitude. At one purchase they are identical. At two, equal prior odds imply a maximum posterior probability of 2/3 for reuse under this model. The reverse evidence can be much stronger. This is a model-specific constraint, independent of probe intensity. There is no such universal bound on all possible learning environments.

Despite that limit, a log ratio just above zero selects full reuse. On fresh sources the delayed policy reused on 75/96 related cases and 55/96 unrelated ones. That is a plausible cause of wasted evidence. Both the initial graph and the effect location can also be wrong. A test must change the inference rule on exactly the same purchased rows.

## Reproduction and costs

The initial machine disconnected. We completed training and the conditional panel in a separate V8 runtime. The original machine returned during that panel, allowing the fresh-source replication in Node 24. For fresh sources, 96 initial histories cost 384.178 summed seconds and their source estimates 251.689. Training forks took 224.363 summed seconds. Multi-arm evaluation took 201.447 and 37.348 summed seconds respectively. These include different runtime conditions and overlapping jobs. No speed comparison. Training reuses the practice material in [value](value.md). All full arms can be read off the same training forks. Duplicate interrupted work and simulator development are additional costs, so these are incomplete lifetime totals.

Run in a disposable copy of evidence. The vs_train and vs_exam caches are from the previous study. For fresh inputs regenerate horizonbase with challenge_history.cjs on successive four-ID blocks from 11100 through 11195, then run value_source.cjs on those files to obtain vs_next. Timing fields and final floating point digits can vary.

```sh
for i in $(seq 0 23); do node horizon_practice.cjs vs_train_$i.jsonl > horizon_train_$i.jsonl; done
node horizon_fit.cjs > horizon_weights.json
for i in $(seq 0 23); do
  node horizon_test.cjs vs_exam_$i.jsonl > horizon_exam_$i.jsonl
  node horizon_test.cjs vs_next_$i.jsonl > horizon_fresh_$i.jsonl
done
node horizon_read.cjs exam > horizon_results.json
node horizon_read.cjs fresh > horizon_fresh.json
```
