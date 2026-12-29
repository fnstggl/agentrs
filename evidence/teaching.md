# A learned optimizer can train its successor. Does the successor teach better?

**The recursive improvement test failed.** The editor changed future research behavior. The advantage over a continuing editor with the same experience was inconsistent. A two-purchase rule was cheaper and obtained a better average result than either generation-three child, though its uncertainty intervals overlap both.

[Lock and decision](https://github.com/fnstggl/agentrs/blob/99f64beeb166fb0d93092c36ebe21025b4427e6d/evidence/teaching_plan.md) | [Optimizer](../swm/src/swm2/v3gpu/selfteach.py) | [Deployment](teaching_study.py) | [Results](teach_panel.json) | [Audit](teach_audit.json)

## What the learner actually improved

The target of optimization is a research decision. Given the graph search's predictions, residuals and disagreement, should the investigator pay for another measurement? A small policy makes this decision from 14 signals. The policy can change how many labels the solver sees and which program it ultimately exports. The conditional choice of the next offer uses the same disagreement rule in every arm.

A 97-parameter optimizer learns a nonlinear correction to a normalized gradient step. It sees gradient and momentum statistics, the coordinate value and agreement signals. It never sees the generating law. We differentiate the cost of a newly trained policy on a different history through five actual updates. Earlier gradient values are detached. This is a first-order approximation. A frozen parent can apply its learned update to its own copy. Every stage gets 20 steps, identical practice for its controls, one fixed teacher and a student, with moments cleared between stages.

We evaluated two different abilities. In the direct test each version trains a new decision policy. In the child test each version gets ten steps to train an identically initialized new optimizer. That optimizer in turn trains a fresh decision policy. This extra step tests future teaching ability. The investigators in this test use the new [coarse and fine search](refine.md), which differs from the search used to generate the training archive.

## Child results

The score is fresh MSE plus .003 per extra label. Lower is better. The price is a simulation choice. Each policy starts from eight observations and may buy eight more.

| Procedure that trained the fresh optimizer | Linear policy | Hidden-layer policy |
| --- | ---: | ---: |
| Frozen original I0 | .09707 | .08275 |
| Second descendant | .10829 | .08342 |
| Third descendant | .10392 | .08251 |
| Same practice using frozen I0 as teacher | .10945 | .08785 |
| Same practice using ordinary updates | .10809 | .08236 |
| Ordinary optimizer as teacher from the outset | .09704 | .08694 |
| Skip training and always buy two | .06802 | .06802 |

With a linear policy, the third descendant changed 60 of 192 decisions versus the equal-practice I0 teacher. The difference favoring self-teaching was .00553 [-.00011, .01104]. With a hidden layer it changed 47 of 192 decisions and the difference was .00535 [-.01034, .01720]. Only one of four starts favored self-teaching in each comparison. The intervals resample 12 independent histories after averaging the four paired starts. There are 48 distinct test problems, not 192 independent problems.

The third descendant's child used 4.20 extra labels on average for linear policies and 5.90 with a hidden layer. Their respective MSEs were .09131 and .06482, with 141,446 and 166,504 mean candidate fits. Buying two labels achieved .06202 with 73,600 fits. The controls include buying 0, 2, 4 and 8, plus a variance threshold. The best fixed choice is descriptive, selected among those controls after seeing this panel.

In the direct test self-teaching through generation three scored .09737 and .08281. The corresponding frozen-teacher continuations scored .09007 and .08210. Earlier results against a frozen model alone would have overstated the effect of recursive teaching.

## Why this is difficult

At 8, 9, 10, 11, 12 and 16 total rows, average MSE was .12788, .10634, .06202, .06023, .17189 and .06802. In six cases it exceeded .4 immediately after the fourth purchase. The first new coarse screening occurs exactly there. This independently reproduces the risk of losing a good solution at a refresh. The training traces came from a solver that always reconsidered every wiring. They did not expose the policy to this kind of pruning. Optimizing how the policy learns cannot supply missing experience. This is a competing explanation, not a causal verdict about the optimizer.

## Costs and separation

Ground truth stayed outside decision making. The 120 original training and 180 former evaluation trajectories were reused as development data, with disjoint groups for optimization, teaching and fitting. Those earlier studies consumed 44.46 and 116.53 CPU seconds. The first freeze took 7.30 seconds. Recomputing the freeze for the actual panel, reader and decision audit added 8.58, 7.51 and 7.33 seconds. The new panel used 136.87 CPU seconds including 65.95 for practice, with 18,352,000 candidate fits for all full and truncated runs. Each history used 1,376 bank labels and 768 labels for direction learning. Neither the price metric nor these small simulations demonstrate a gain in all-in cost.

Every test problem had a full trace and a separate live truncated run by a generation-three child. The live policy made 258 purchases in aggregate. The driver checks exact agreement of scores, rows, signals and stopping times. Additional policies use counterfactual prefixes because their next offer conditional on continuing is identical. This shortcut would be invalid if the policies selected different offers.

```sh
python evidence/teaching_study.py read evidence/offspring_?.jsonl
python evidence/archive_stops.py evidence/offspring_?.jsonl | cmp - evidence/decisions.jsonl
python evidence/audit_panels.py teach evidence/offspring_?.jsonl
```

The decision reader independently evaluates the frozen policies in double precision. The standard-library reader validates all 176 decision sequences, every start's contrasts, operation counts and reported means from the saved trajectories. This is reproducibility within the evidence branch. No external approval, human comparison, autonomous invention of an update language or general RSI is implied.

## Did the policy train on the wrong kind of experience?

[Exploratory chronological replay](relearn.py) used the first four complete histories for warm-up, then tested the next eight in their original seed order. After each history its outcomes became available. For each decision the rule compares stopping now with each possible later budget using log price differences from similar prior diagnostics at that step. It reevaluates after every purchase. This is a different, simple algorithm used identically on two experience sources. It does not change the frozen test.

With prior trajectories of the current solver, the new rule bought 2.875 measurements and scored .05107 including price (.04244 MSE). With an equally large rotating sample of old trajectories it bought 1.1875 and scored .08203 (.07846 MSE). The difference was .03096 [.00940, .05423] across eight groups. A fitted constant based on previous current histories scored .06471 with the same average purchases. Always buying two scored .05379. Its difference from using recent experience was .00273 [-.01200, .02282]. Even a hindsight choice with access to all query losses is bounded by .02808 on these paths. Hindsight is unavailable to the investigator.

This comparison is exploratory, on 32 recipients with overlapping practice sets. Use the intervals descriptively. Data sources differ in both solver and task distribution. The experiment motivates teaching on current investigations, but cannot attribute the difference to the solver alone. No new environment answers or simulation runs were needed. The full traces used as training data cost more than a real truncated policy would have spent. See [all decisions](relearn.json).

```sh
python evidence/relearn.py | cmp - evidence/relearn.json
```
