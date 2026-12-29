# Should the learner commit after two observations?

[Locked test](https://github.com/fnstggl/agentrs/blob/2850d9ae7b8ed32ab30b5a1b408e706aa07a976b/evidence/orientation_plan.md) · [Inference](orientation.cjs) · [Experiment](orientation_panel.cjs) · [Results](orientation_results.json) · [Checks](orientation_check.jsonl)

**Keeping uncertainty helped. The evidence does not establish that the learner knew when to reuse its prior after two readings.** It beat the identical computation forced into a binary decision, but a fixed 50/50 blend was just as effective at that point. Preserve the experiment as a mechanism result. Do not replace the incumbent on these data.

## Why

In the [earlier model](horizon.md), the switch rule and an independent orientation have identical one-reading likelihoods. Two readings can favor reuse by at most 2:1. The old gate nevertheless exported a fully committed graph. More powerful experiments cannot remove that particular statistical limit under these assumptions.

The revised cold learner carries a single tree, its learned operations, an effect location and a candidate switch program. The program describes the relative signs of the effect across settings. Each fit starts from the graph and available readings. The investigator retains no fitted amplitude, slope, offset or trust weight in the graph.

For each graph, fit a regularized affine readout on the first eight steady rows. Use nine quadrature points around that estimate and a discrete grid of signed effect magnitudes. Predict dynamic observations with a Student-t likelihood. For each amplitude and readout, multiply likelihoods under a common orientation and separately multiply the per-reading average of the two likelihoods under independent orientations. Sum over nuisance parameters for each explanation. Weight graphs by their calibration evidence and the sum of the two likelihoods, using equal prior odds of related and unrelated devices. This is approximate inference. The simulation deliberately has equal proportions. The rule can be imperfect even on a related device.

Select one graph, then cold fit it. The expected prediction is p times the shared prediction plus (1−p) times the independent prediction, where p is posterior reuse probability on the fitted graph. Hard converts p to 0 or 1, half always sets it to .5. These three arms use the same data, selected structure, nuisance integrals and posterior state. Original changes both inference and selection. The stronger ensemble evaluates every graph. All arms use identical sequential impact purchases. This tests reading and deployment, not a new acquisition algorithm.

## Results

Two panels of fresh histories, 12100–12195 and 13100–13195. Each has 96 paired related and unrelated recipients, grouped by history. MSE on 96 unseen inputs per recipient. Lower is better. Purchases are in addition to eight steady readings.

| Method | A +2 | B +2 | A +4 | B +4 | A +8 | B +8 |
|---|---:|---:|---:|---:|---:|---:|
| Original | .11404 | .12299 | .05347 | .05647 | .04520 | .04318 |
| Hard, matched | .11134 | .11539 | .05415 | .05919 | .04438 | .04127 |
| Fixed half | .09995 | .10585 | .05798 | .06572 | .05521 | .05502 |
| Soft, one graph | .10079 | .10614 | .05204 | .05825 | .04408 | .04121 |
| All graphs | .07472 | .09322 | .04980 | .05237 | .04226 | .04046 |

* Soft over matched hard at two purchases passes with reductions .01055 [.00659, .01529] and .00925 [.00606, .01280]. The unrelated reductions were .02074 and .02262. The related changes were +.00036 and −.00412. The main gain was resisting misleading prior knowledge.
* Soft over original at two passes in isolation, .01326 [.00536, .02179] and .01684 [.00451, .03264]. Soft over fixed half fails, −.00084 [−.00224, .00035] and −.00029 [−.00174, .00111]. The 32-row refit also failed superiority to original in both panels. Both promotion decisions are negative.
* With eight purchases the soft rule beats half by .01113 and .01381. Its mean probability of reuse on related cases is .932 and .952, versus .089 and .063 on unrelated cases. Thresholding becomes competitive as uncertainty decreases.
* Switching the timing replies during graph selection at eight purchases, then fitting on real rows, raises related loss by .13209 and .15399. That effect survives refit on all 32 rows, .13145 [.09870, .16947] and .15145 [.12469, .18013]. Restoring the real replies restores both the exported graph and predictions. These controls show that feedback determines a useful structure in this restricted graph language.
* The graph chosen after two had 32-row refit loss .09074 and .09148. Searching again with all 32 achieved .04130 and .04374. An early structural mistake can survive a much better fit. Selecting after eight narrows this gap, .04264 and .03999. At two purchases the full ensemble also beat soft by .02606 and .01293. These comparisons motivate changing how the investigator disambiguates graphs before export.

The learner uses a human-designed search language and a fixed acquisition rule. Its sensor and switch estimates come from prior simulated experience. This is neither a human comparison nor evidence of recursive improvement.

## Checks and reproduction

[Separate verification](orientation_check.cjs) directly sums both possible signs at each of two purchases, checks one-observation equality, recomputes old scores and refits saved eight-purchase graphs. Maximum absolute discrepancy across 384 cases was below 1.5e−15. Each comparison uses 10,000 stratified paired bootstrap samples. Intervals are pointwise. Elapsed times summed across concurrent jobs for A/B were 446.146/450.836 s building histories, 266.355/259.163 s learning the source, 146.072/106.759 s for the multi-arm experiment. Checks added 43.248 s. Earlier practice, discarded experiments and costs from [the preceding study](horizon.md) still count toward project cost. There is no measured all-in speedup.

From a disposable evidence directory with Node 24, use the archived inputs or regenerate each block. Elapsed times can vary.

```sh
for i in $(seq 0 47); do
  a=$((12100+1000*(i/24)+4*(i%24)))
  node challenge_history.cjs $(seq "$a" "$((a+3))") > gatebase_$i.jsonl
  node value_source.cjs gatebase_$i.jsonl > gate_src_$i.jsonl
  node orientation_panel.cjs gate_src_$i.jsonl > orientation_$i.jsonl
done
node orientation_read.cjs > orientation_results.json
node orientation_check.cjs $(seq 0 47) > orientation_check.jsonl
```
