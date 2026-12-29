# G2 failed. Retain restart and hold Stage E

[Design](structural_plan.md) · [Caller](lab/agent.py) · [Instrumented witness](integration.json) · [Structural control data](structural_controls.json) · [G2 implementation](lab/geometry_trial.py) · [Rows](geometry_trials.jsonl) · [Summary](geometry_results.json) · [Ledger](development.jsonl)

## What the editor can do

The typed program interpreter executes explicit one-step delayed state, with bounded operations and a fresh process test. The bridge imports transitions from grow_agent, drops the former output partition, and fits fresh labels. Two all-word equivalence checks reject a changed edge. In D03–D05 an observed prediction failure locates a transition. A supplied generator emits either a new destination or a new state with independently bound successors. Invalid attempts are charged. Duplicate behaviors are collapsed before ranking. Reported posterior probabilities assume a hand-specified error model and priors. Scratch is a uniform predictive fallback, not a trained scratch editor. A separate full restart actually competes below.

In D07 all 48 one-edit cases were covered and recovered exactly after a fresh change of output labels. No false replacements in 32 unchanged or relabel controls. All 16 cases requiring two new states missed coverage, despite mean .96094 on length-four inputs. These use fixed probes and a supplied state grammar. Do not infer invention or broad generalization from high short-horizon accuracy.

In D08 a paid buyer fits the value of candidate disagreement on 12 practice purchases. It sees one experiment that separates plausible successor graphs and one that does not. It scores both before requesting an answer. After the answer, the editor scores future predictions, simulates expected goal accuracy after refitting candidate outputs and freezes one executable graph. Replacing all forecasts to the buyer with agreement makes it stop. This is one working path on word machines. The C08 value interface is shared, but the word model has separate practice, encoding and parameters from the console. There is no cross-domain transfer result.

## Test of the next claim

Eight groups of 16 structural recipients each. One side of each of 64 pairs has the simple continuation. The other requires a different outgoing letter from practice. The eight commissioning traces agree within a pair. The method can buy one more trace or replay one commissioning trace. Seven more observations finish the 16-trace refit. The same graph is refitted again at 32. All 256 length-four words graded per recipient. Numbers are accuracy percentages at both budgets.

| Comparison | All structural cases | 64 requiring the new continuation |
|---|---:|---:|
| Live editor | 100 | 100 |
| Clean restart, same procedure | 100 | 100 |
| Full two-state enumeration | 100 | 100 |
| Frozen library | 95.90 | 91.80 |
| Random choice among consistent proposals | 95.90 | 96.67 |
| Forecast channel severed | 95.90 | 91.80 |
| No growth | 77.54 | 75 |
| Edited edge removed | 77.54 | 75 |
| Edge restored | 100 | 100 |

The library and exhaustive controls get the live observations. The random control shares the live candidate generation. Full enumeration tries 256 transition tables, so equal work is asserted only for the clean restart. The live and restart paths each buy one experiment on each structural recipient. With the channel cut, all stop. No measured loss on the separate 128 keep and 128 relabel controls. No late benefit from 16 more traces. The paired advantage over restart is exactly zero, interval [0,0] at both budgets. Over the frozen library it is .04102 [.04102,.04102]. Balanced renamings give identical differences across groups, so these intervals carry no information about generality. The independent reader reconstructs choices, refits, scores, edge effects and recorded ties. It is an internal check.

The C11 [fourth slot](fourth.jsonl) also exactly matches its original value buyer in 3,072 paired deployments, including action histories, price and score. A typed input binding and fresh sign reproduce ordinary signed projection. That port cannot demonstrate a new procedure. The new gate and this portability check do not share a learned representation.

## Decision

At these sizes the task saturates. Even an ideal method cannot beat 100%. The equal-work restart rebuilds the same answer because the editor retains no task-specific intermediate search state. Another sweep of learning rates cannot fix that. Retire the saturated task as a diagnostic. Keep G2 open. Test incremental retention of useful proposals on larger held-out, multi-edit problems where a strong from-scratch search is below ceiling under the same total work. Keep all paid evidence available to the restart, include cached and rejected work, and compare a matched-memory fixed editor. A gain over a weakened restart would have no scientific value.

The measured bills in the rows are partial. They include simulation and deployment events, exclude some host generation, passive trace preparation and design work, and do not support an all-in speedup. The cheaper fixed library remains relevant where its coverage is sufficient. This is not a human, frontier or recursive-improvement comparison.

```sh
python -m unittest test_graph test_export test_propose test_posterior test_dissent test_refit test_structural test_integration test_structure_gate
python -m lab.geometry_read geometry_trials.jsonl
python -m lab.geometry_trial geometry_trials.jsonl | cmp geometry_results.json -
python roadmap.py next development.jsonl
# To regenerate to a scratch path
for i in $(seq 0 7); do python -m lab.geometry_trial "$i"; done > /tmp/g2.jsonl
python -m lab.geometry_trial /tmp/g2.jsonl | cmp geometry_results.json -
```
