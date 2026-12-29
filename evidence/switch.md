# Identical starts, different repairs

[Plan before scoring](switch_plan.md) · [Host](switch_host.cjs) · [Source](switch_source.cjs) · [Decisions](rewire_check.cjs) · [Caller](switch_panel.cjs) · [Results](switch_results.json)

**The learner can use feedback to change which input it reads. The second check failed to beat simpler decisions.** The score is prediction error, lower is better. These are 96 new simulated histories, each tested in three linked worlds. They do not count as 288 independent trials. In all three a control changes the output of an internal operation. Two additionally change which past measurement of a sensor is used. The first eight observations match exactly. The next eight actions are fixed. The investigator sees their outcomes and writes a graph before any grading questions. Coefficients and posterior weights are fitted from scratch on the same roster at 16 and 32 observations.

## Two shifted worlds per history

| Rule | Exact input wiring / 192 | Error at 16 | Error at 32 |
|---|---:|---:|---:|
| Keep prior wiring | 1 | .135021 | .112466 |
| Use repair from the other shifted world | 5 | .123909 | .103679 |
| Accept only with both checks | 126 | .029547 | .027452 |
| Initial threshold only | 133 | .027850 | .025569 |
| Highest initial score, no threshold | 163 | .016622 | .014387 |

Both checks lowered error against keeping the wiring by .085014 [.064925,.109104] at 32 and against the other world's choice by .076227 [.058339,.097002]. Exchanging the decision alone keeps the recipient data for internal correction and fitting. Reinstating real feedback recovered the same predictions. The effect held in direction for both geometries and both disturbance types. Both shifted wirings were recovered in 49/96 histories with two checks and 75/96 without a threshold. That requires resolving which replacement applies, beyond detecting a change. It does not show invention of the graph language, a learned experiment designer, or recursive improvement.

## When only the control response changed

| Rule | Exact input wiring / 96 | Newly broken correct graphs | Error at 32 |
|---|---:|---:|---:|
| Keep prior wiring | 88 | 0 | .009539 |
| Both checks | 90 | 0 | .007296 |
| Initial threshold only | 89 | 1 | .009191 |
| Highest initial score | 66 | 25 | .018587 |

Protection passed. A zero count is specific to this sample. The two checks failed the direct comparison on all three worlds. At 32 the unrestricted score won .015787 versus .020734. The built-in two-thirds change rate favors changing the graph. An [exploratory reweighting](switch_trade.json) puts the crossover for the two strategies around 46% changed at 32, with a wide paired bootstrap range of 29–61%. This depends on these exact conditional distributions. It is not an estimate of real change rates.

The investigator is given a grammar of lag changes, operation substitutions and subtree exchanges. It infers a prior tree from past encounters, synthesizes its neighbors, measures their fit and consults learned correction priors. The [second check](rewire.md) let each explanation fit its own correction before replacing anything. It sometimes preserves an unnecessary commitment. There is no trained end-to-end editor here.

## Replay

The panel took 709.8 summed worker seconds, excluding prior experience, generating the history files and the extra check. Every method sees the same count of recipient measurements. Initial-only rules need less computation. Comparisons share previous training including the component measurements in [span](span.md). Frozen worker campaigns remain separate.

The [checker](switch_check.cjs) verified triplet identity, the intervention, decision routing, and roster equivalence for repeated branches for all 96 histories. It reran the full proposals on eight histories and reproduced 114 distinct fit scores. This replay shares the program primitives. The [reader](switch_read.py) resamples whole histories within clock type. The [tradeoff calculation](switch_trade.py) recombines conditional means at assumed frequencies.

```sh
for i in $(seq 0 23); do node switch_panel.cjs switchbase_$i.jsonl > switch_$i.jsonl; done
python switch_read.py > switch_results.json
node switch_check.cjs $(printf 'switch_%s.jsonl ' $(seq 0 23)) > switch_check.jsonl
python switch_trade.py > switch_trade.json
```
