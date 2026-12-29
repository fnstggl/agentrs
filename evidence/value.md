# Which measurement makes a better graph?

[Prospective study](https://github.com/fnstggl/agentrs/blob/b27f616f37df1a029412f0c62d0b39277d65fb64/evidence/value_plan.md) · [Practice](value_practice.cjs) · [Selector](value.cjs) · [Acquisition loop](value_live.cjs) · [All paired outcomes](value_results.json)

**The trained buyer beat fixed order and choosing all its measurements up front. It failed against a stronger, untrained acquisition rule.** The untrained rule had the best average related-device learning curve. Earlier practice was competitive with full practice. Do not credit the extra practice as improving the research procedure here.

## Test

Each simulated history has a new estimated source graph and a recovered [switch program](polarity.md). Eight steady observations are already available. We pay for dynamic responses one at a time. After 2, 4 and 8 purchases the investigator exports one graph. We recalibrate on its own evidence, then separately on all 32 observations with the graph unchanged. The selection policy never sees test questions or answers. The 32-row fits are extra diagnostics and never feed the next decision.

The trained policy assigns a scalar value to each remaining experiment from features of its intensity, timing, prediction distribution, wiring disagreement and relation to other available experiments. Only the linear combination is learned. In practice we forked each state over every available offer, selected a graph with the transferred rule, refit it, and measured prediction loss on independent practice questions. Scores for the immediate policy target the within-state advantage in negative log(.004 + loss). A joint alternative also rewards improvement after 32-row refitting. Training assumes the switch rule is shared. At deployment a separate evidence test can discard it. The step-1 decision therefore has a potential mismatch to subsequent use.

The fixed **impact** rule uses 32 samples from the current fitted hypotheses. For each pair, it multiplies how distinguishable they are on a prospective observation by their mean squared disagreement over all *other* offers. It sums those products and buys the highest score. This values an experiment that resolves uncertainty about many other inputs. It is an engineered decision rule.

## Results

96 fresh histories 10100–10195, each with one related and one unrelated recipient. Lower is better. The curve gives weights .25/.50/.25 to error after 2/4/8 purchases. Last column repeats that calculation for the frozen graphs recalibrated on all 32 observations. The table is for related recipients.

| Buyer | +2 | +4 | +8 | Curve | 32-row curve |
|---|---:|---:|---:|---:|---:|
| Fixed offer order | .12109 | .03226 | .02133 | .05174 | .04330 |
| Trained without feedback features | .11161 | .02996 | .01753 | .04726 | .03928 |
| Trained, all choices up front | .09178 | .04772 | .02269 | .05248 | .04084 |
| Trained, 24 prior histories | .07139 | .02306 | .02093 | .03461 | .02998 |
| Trained, 96 histories | .08232 | .02323 | .01942 | .03705 | .03124 |
| Predictive variance | .06905 | .03252 | .01877 | .03821 | .03450 |
| Estimated information | .08494 | .02532 | .02122 | .03920 | .03505 |
| Integrated variance reduction | .09216 | .02910 | .01405 | .04110 | .03622 |
| **Impact** | **.06183** | **.01615** | **.01585** | **.02749** | **.02521** |

The trained buyer lowered immediate curve error by 28.4% versus fixed order, gain .01469 [.00363, .02645]. The gap against a trained buyer using only inputs was inconclusive. Impact beat the trained buyer by .00956 [.00062, .02100], with an inconclusive difference on the 32-row curve. Its 46.9% reduction against fixed order is descriptive because impact was picked from the comparators after scoring. On unrelated recipients the ordering reversed, trained .10517, impact .11717 and fixed .12243. A device with an unfamiliar switch mapping can require a different experiment.

Crossing the clock replies during selection raised the trained buyer's curve from .03705 to .17671. We kept the actual measurement IDs and cold-fit labels fixed. Exact restoration passed for all 96 related trajectories. [Separate checks](value_check.cjs) recovered the 16- and 32-reading scores exactly for both live and impact with the earlier inference code. The maximum discrepancy in the live prediction means or variances was below 4.6e−14. After the original host went offline, a [second JavaScript runtime](value_port.jsonl) reproduced the check with loss differences under 3e−17. The second check tolerates 1e−10 when comparing regenerated response floats, which differed in the last decimal places. Both computations use the same simulator.

**Stopping failed its criterion.** At a simulated price of .003 per reading, the learned stop rule used 4.96 purchases on related and 4.67 on unrelated problems. Across both it scored .07058 including price, ahead of always buying eight with the trained buyer (.07671). Its advantage over always buying four (.07339) was inconclusive. So was its .00057 advantage over eight with impact [−.00562, .00582]. This is not a wall-time comparison.

## What limited learning?

1. **Weak first experiments.** Mean absolute intensity across the first two offers was .324 for the trained buyer and .640 for impact. Even when handed the correct graph wiring and site, the learner achieved .03355 MSE on the trained buyer's rows versus .01013 on impact's rows. The paired difference was .02341 [.00638, .04616]. This isolates a problem with which measurements it got. It does not isolate intensity from the other variables that changed. One-step improvement can favor readings easy to fit immediately but insufficient to reveal a signed response.
2. **Unreachable graphs.** [Diagnostic](value_diagnosis.jsonl) histories 10104, 10127 and 10140 lack the true wiring among the 21 single-edit alternatives. At 16 readings these three recipients account for 36.8% of live error and 45.8% of impact error. Meanwhile 10114 has the correct wiring available, yet live MSE is .562. Supplying the true wiring and site gets .0562. The signed model's best grid fit on that correct wiring has larger penalized residual sum (1.837) than a wrong candidate (1.221). A wider search alone cannot repair that scoring problem.

## Two attempted repairs on the opened panel

The [first repair](value_repair.json) reopens a graph in three steps. Generate the 192 assignments of inputs and operators to the inherited tree shape. Keep its three best steady fits plus the original assignment. Explore all 81 timing combinations for each and penalize the expansion for extra search. On average this adds 233.875 new wirings to the original 21. The same observations support every proposal. An explicit mixture allows one exceptional reading during selection. There is no new supervision.

It repaired 10127 (.09254 to .00085) and 10140 (.41661 to .06028) for the trained buyer at 16 observations. On 10104 it generated the correct alternative (.00918), yet retained the old one (.17657). More seriously, branching only under the shared-rule model hurt unrelated devices (.08600 to .09479). The assumption that the earlier rule applies can itself explain an apparently useful edit.

The [second repair](value_unified.json) tested the same extra wirings under both shared and independent orientations, with total prior odds 1 to 8 for moving outside the original neighborhood. It uses plain likelihoods throughout. Current local log odds were independently recovered to 1e−7 before widening each decision. Mean MSE changed from .01942 to .01501 for related and .08600 to .08324 for unrelated devices using the trained buyer. Only three and four predictions changed respectively. Both intervals include no improvement. With the impact buyer, unrelated loss rose from .07847 to .07945. These are exploratory findings. Do not promote either expanded search to a general solution.

## Costs and reproduction

Each arm used the same 8 steady examples and same graph grammar in the initial test. All scored the same observation features even if discarded. Each normal decision compared 651 combinations over 21 wirings, with the extra orientation marginalization at handoff. Fixed-order acquisition could omit a great deal of that computation in production. The training archive contains 192 trajectories of 8 steady + 24 dynamic + 96 grading measurements, grouped into 96 histories with paired recipients sharing settings, earlier programs and some measurements. Rejected alternatives use that archive, not free new samples. Each history inherits prior sensor learning plus 256 six-measurement switch tasks. See [cost records](value_results.json). Summed per-history times include 80.564 s scoring training alternatives, 75.924 s for stop practice, 634.084 s building exam histories, 341.864 s preparing exam models and 124.698 s for the multi-arm exam. Extra exploratory repair panels took 97.227 and 131.947 summed seconds. These are concurrent CPU runs, not comparator speeds or complete lifetime costs. No efficiency or human benchmark claim.

From a disposable copy of evidence with Node 24, Python and NumPy, use the archived vs_train, vs_dev and vs_exam inputs. They are generated by value_source.cjs from contextbase, jointbase (first eight blocks) and utilitybase respectively. Full alternatives regenerate from the training inputs. Elapsed fields can vary.

```sh
for i in $(seq 0 23); do node value_practice.cjs vs_train_$i.jsonl > vp_$i.jsonl; done
OPENBLAS_NUM_THREADS=1 python3 value_learn.py > value_weights.json
OPENBLAS_NUM_THREADS=1 python3 value_crossfit.py > value_folds.json
node value_limit.cjs $(printf 'vs_train_%s.jsonl ' $(seq 0 23)) > value_stops.jsonl
python3 value_stop.py > value_stop.json
for i in $(seq 0 23); do
  node value_exam.cjs vs_exam_$i.jsonl > value_test_$i.jsonl
  node value_repair_panel.cjs "$i" > vfix_$i.jsonl
  node value_unified_panel.cjs "$i" > vbalanced_$i.jsonl
done
node value_diagnose.cjs $(seq 0 23) > value_diagnosis.jsonl
node value_check.cjs $(seq 0 23) > value_check.jsonl
python3 value_read.py > value_results.json
python3 value_repair.py > value_repair.json
python3 value_unified.py > value_unified.json
```
