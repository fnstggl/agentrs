# Predicting a revision versus reopening the search

[Decision fixed before evaluation](https://github.com/fnstggl/agentrs/blob/c85d51a223d7e4f9d9d2c6f7bee75ddd1ad9935d/evidence/belief_plan.md) · [Solver](../swm/src/swm2/v3gpu/imagine.py) · [Driver](belief_trial.py) · [Arithmetic reader](audit_belief.py)

**Reject promotion of the conditional simulator.** The recipient learns from a single new answer. Evidence for the added value of expensive simulation is weaker. Keeping the cheap product rule with a reopened search as the operational reference costs less and has better median error. Under this protocol no superiority in mean error over the simulator is established for either method.

## Fresh results

64 new synthetic problems, four per independent operation history. Each problem requires a composition of two learned functions. The generator remains familiar and the chains are expressible in the supplied grammar. The restricted half has a nonlinear dependency among inputs that breaks on eight offers and on evaluation. All methods start from eight labels. The solver sees 48 possible measurements and can buy one. Loss is MSE on 96 withheld predictions per recipient, using a newly fitted readout. Means give each history equal weight.

| Rule | Mean | Median | Problems improved over eight labels | MSE above .1 |
|---|---:|---:|---:|---:|
| Before purchase | .20815 | .12650 | | 36 |
| Initial program refitted on simulator's nine rows | .19148 | .12678 | 39 | 37 |
| Random purchase in expectation | .17793 | .11640 | 44 | 34 |
| Disagreement | .16462 | .06918 | 45 | 24 |
| Leverage times disagreement (product) | .16483 | .05949 | 45 | 21 |
| Product then reopen program search | .13622 | **.04923** | **49** | **17** |
| Simulate replies and update beliefs | **.13296** | .07066 | 46 | 22 |

The simulator improved over eight labels in all 16 history means by .07518 [.04480, .12390]. With the same purchased row, allowing program revision instead of holding the initial program and refitting the readout improved by .05852 [.02606, .10470]. The final tree differed in 20 of 64 cases. Changes to the operation parameters and signs also count in that contrast. These observations support the joint revision mechanism.

The estimated simulator gain over the product rule with identical final search was .03187 [-.00260, .07667]. Over disagreement it was .03165 [.00141, .06747]. The latter interval crossed zero under a separate paired t check. Over product plus reopened search the gain was .00326 [-.01578, .03144], positive in four histories and -.00805 without its best history. Intervals in brackets are the prespecified paired 5,000-draw bootstrap. All three lower bounds and all leave-best-out means had to be positive. The failure is decisive under that rule.

The simulator changed 49 choices relative to product and 54 relative to disagreement. Its predicted loss averaged .05803 versus .13296 realized, with optimistic forecasts in 44 cases. Forecasts are evaluated under the simulator's own approximate distribution. Misspecification, selection of the minimum and observation noise can all contribute. All 64 selected losses matched the counterfactual table exactly. The table was produced after both live choices. Selecting the best action from it with hindsight would yield .06856, which is unavailable to the investigator.

**Replay after interruption.** The original outputs were lost when the environment disconnected. Rebuilt all 16 banks and reran the locked procedure at 374d5355. Means and counts in the original table agree at displayed precision. This recovers reproducible evidence on the same seeds. It adds no independent recipients. Replay costs were 113.60 CPU seconds for bank creation, 173.46 for the acquisition panel and 34.88 for the crossover. The original timings below remain separate.

[Replayed rows 0](belief_0.jsonl) · [1](belief_1.jsonl) · [2](belief_2.jsonl) · [3](belief_3.jsonl) · [Practice](belief_banks.jsonl) · [Scores](belief_scores.json) · [Arithmetic checks](belief_audit.json) · [Crossover](belief_cross.json)

## What happens if both methods reopen the search?

In a [post hoc intervention](belief_cross.py), I repeated the logged simulator purchase, preserved its incumbent and reopened the search with the same nine labels. The old refitted grades had to match. With the same final search the simulator achieved .12682 against .13622, a gain of .00940 [-.01224, .03855]. Reopening after a simulated purchase gained .00614 [.00069, .01436]. On open inputs the simulator scored .10346 versus .15455. On restricted inputs the direction reversed, .15019 versus .11790, a loss of .03228 [.00914, .05627]. These are exploratory subgroup results.

The sixteen operation banks cost 86.78 CPU seconds and 34,304 practice labels. The panel used 159.01 CPU seconds including 111.81 for live simulation and 35.74 for product with extra search. Simulation required 2,304,000 extra candidate fits per case on top of 69,600 search fits. Reopened product used 131,200 search fits. Each case also had 192,000 evaluator-only candidate fits. The extra crossover cost 36.23 seconds. These times exclude development and earlier work.

Use the acquisition plan's environment and SciPy 1.17.0, then the locked commands. To read and check new records on a fresh output tree

    split -l 4 -d -a1 --additional-suffix=.jsonl belief.jsonl evidence/belief_
    cp belief_banks.jsonl evidence/
    python evidence/belief_trial.py read evidence/belief_?.jsonl > evidence/belief_scores.json
    python evidence/audit_belief.py
    python evidence/belief_cross.py

## Which offers broke a misleading dependency?

A [post hoc check](belief_support.py) reconstructs the eight offers per restricted problem that depart from the input relationship seen on the first eight observations. I also verified those masks against the actual generated features on all 32 problems. Product chose one of these offers on 26 problems, simulation on 17. Both did so on 16. Even there the reopened simulator had .02311 higher mean loss. These groups are defined by policy choices, so this cannot isolate a causal effect of breaking the dependence. The product rule uses a measure of how far each proposed input extends beyond the current observations. That signal can survive even when all surviving models share a mistaken assumption.

[Group counts and interaction](belief_support.json). Run `python evidence/belief_support.py` after saving the crossover output as `evidence/belief_cross.json`.
