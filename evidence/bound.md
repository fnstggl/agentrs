# What two measurements can teach the learner

[Frozen plan](https://github.com/fnstggl/agentrs/blob/a3030d5d87a5bcccb9768439204c5c59ae510982/evidence/bound_protocol.md) · [Full results and intervals](bound_results.json) · [Verification by history](bound_check.jsonl) · [Planner](bound_plan.cjs) · [Decision and deployment](bound_panel.cjs)

The new measurement policy reduced average error at ten observations by 27.5% and 19.2% compared with the previous policy on devices using recurring switch rules. **The registered acquisition test failed.** The second panel missed 20% and the improvement after refitting on disjoint observations was uncertain. Two new measurements still lost to four under the prior policy. The new policy reliably beat passive observation and an input-only policy trained in earlier experiments on both endpoints in both panels.

## How the measurement decision changed

The learner infers two switch programs from 256 prior devices, then reasons about the wiring of a new one. Each of the eight initial readings is taken with no switch intervention and identical readings across all lags of a sensor. Those observations help fit the steady response but cannot identify the lag change or the switch. A planner has to decide what to perturb. Each purchase returns one noisy scalar.

The earlier buyer averaged the separation of model predictions on a candidate input. Two nearly indistinguishable explanations could be obscured by many easy comparisons. The [new objective](bound_plan.cjs) samples 96 explanations and estimates how much future disagreement will be left among the ones consistent with both measurements.

For each pair of explanations i,j, D is their mean squared predictive difference on public settings. K is a smoothed overlap of their measurement predictions, including the alternative sign under an unrelated rule. For two candidate experiments, multiply their overlaps to get W. Rank plans by minimizing the following approximate risk.

\[
R = \frac{1}{96}\sum_i \frac{\sum_{j\ne i} W_{ij}D_{ij}}{1+\sum_{j\ne i}W_{ij}}.
\]

The planner searches 120 pairs, pays for the first setting, updates the [joint probabilities](group_belief.cjs) with the reply, then searches 120 second settings including its original choice. After both replies it commits one tree and intervention location by summing probability over rules, then selects one rule. A [new fit](orientation.cjs) keeps the executable structure and learned operations, discards the old readout and estimates the continuous response again. The experimenter supplied the search procedure and graph language. The tests do not show that the learner invented the procedure.

## Fresh recipients

Each panel has 64 independently generated histories. Each history contributes two devices using recurring rules and one with an unrelated rule. Panel B reverses the lag shift and widens the effect range. Reported losses are mean squared error on 96 questions per device. Lower is better. The common fit keeps the committed graph, discards the two purchased readings and uses eight steady and sixteen disjoint predetermined readings. The four-purchase comparator uses twelve observations in its first column for each panel.

| Selector on recurring devices | A first | B first | A common | B common |
|---|---:|---:|---:|---:|
| New planner | .07582 | .08510 | .06705 | .07707 |
| Earlier policy | .10457 | .10532 | .09507 | .09360 |
| One-step search with equal model evaluation count | .08539 | .10224 | .07551 | .08124 |
| Pair score without local normalization | .08689 | .09030 | .07743 | .07766 |
| Original pair executed unchanged | .09633 | .10079 | .08665 | .08787 |
| Second setting based on predicted first answer | .06894 | .09844 | .06040 | .08397 |
| Trained input-only policy | .12187 | .11265 | .11018 | .09791 |
| Passive | .14432 | .13138 | .13662 | .11756 |
| Earlier policy with four purchases | .04531 | .05625 | .04283 | .05049 |

The gain over the earlier policy at 10 was .02875 [.00599, .05482] and .02022 [.00204, .03996]. On the disjoint refit it was .02803 [.00533, .05383] and .01653 [−.00110, .03512]. In B, only 31 of 64 histories improved at 10. The mean reflects larger gains on some histories. On the unrelated rule the first-fit loss was .10547 versus .12096 and .13154 versus .14101. Both harm checks passed but neither unrelated gain was reliable.

**The mechanism tests separate evidence use from experimental planning.** Substituting replies from a different timing change for graph selection alone raised loss to .18670 and .17170. Exact wiring and location recovery fell from 47.7% and 53.9% to 3.9% in both. Both the training and evaluation targets stayed fixed. Changing only the switch for selection had much less effect, with losses .07969 and .09610. Replacing the first answer with its forecast only for the second action was competitive. Both real answers still entered the final graph decision. The planning, replanning and switch-specific tests all failed their respective two-panel criteria.

## Why many switches remain unresolved

Across the 384 recipients the two switch scores at the chosen structure tied within tolerance in 299 cases, including inactive sites. A separate batch reader reproduced all 768 deployment losses exactly and found the selected structure maximized total mass within tolerance. It used the same simulator and refit code. This checks consistency within the project.

The switch term is θ u f(x), for an unknown signed strength θ, an intervention u and a binary program f. If a second program agrees with f up to one constant sign on all settings with nonzero u, changing the sign of θ as needed yields exactly the same contribution in every measurement. The prior has symmetric strength levels. Nothing downstream can recover that distinction from identical internal values. With a single active measurement this is always possible. With two, the two programs must predict different relative signs even to be distinguishable. Distinct predictions still do not guarantee a useful difference after noise and nonlinear processing.

In [diagnostic replacements](bound_diagnosis.json), only 28 of 128 supported recipients per panel had both nonzero interventions and a genuine sign contrast. Supplying the true wiring and site alone reduced first-fit loss to .04943 and .05888. Supplying the better aligned stored program alone reduced it to .05958 and .06322. Supplying both gave .02708 and .03352. These are privileged diagnostics using simulator information.

## A third experiment helps on recurring rules but also encourages false transfer

[Extension design](https://github.com/fnstggl/agentrs/blob/c838fcfe481a5210fec4922ed98b7e19b749915f/evidence/bound_third_plan.md) · [Action](bound_third.cjs) · [Results](bound_third_results.json)

This follow-up uses the same histories and changes the interface. On the third purchase the learner can choose one of six addresses. It identifies the earlier intervention with greatest absolute strength. It asks for an address where the two learned programs predict opposite relationships to that earlier setting. Its controls use an address where they predict the same relationship or simply the first available address. All three take the same physical action, pay for one reply, and fit a fresh graph. The new learner does not see the control replies.

| Recurring devices | A at 11 | B at 11 | A common | B common |
|---|---:|---:|---:|---:|
| Designed contrast | .03868 | .04739 | .03774 | .04519 |
| Assigned address | .05095 | .06837 | .04652 | .06029 |
| Same relationship | .05862 | .07983 | .05025 | .06830 |

Relative to the assigned address, error fell by 24.1% and 30.7%. Gains were .01227 [.00607, .01911] and .02099 [.01091, .03198]. The gains survived a common fit that used none of the purchased observations. In panel A exact wiring and site actually fell from 69.5% to 68.0%, so structural recovery alone cannot explain the score.

**Both panels failed the unrelated-device safety criterion.** At 11, the designed contrast scored .10636 vs .10202 on A and .14586 vs .14023 on B. Upper harm bounds were .01312 and .01194, above .01. In B the designed third observation even lost to stopping after two, by .01432 [.00374, .02758]. If the two learned explanations offer opposite answers then any sign can appear consistent with one of them. A measurement that separates two explanations can be poor at testing whether either explanation applies.

## Costs and reproduction

All arms share stored base estimates and learn sign rules from 1,536 prior readings. The main Node panel took 90.4 seconds elapsed with seven concurrent processes and 576.5 user CPU seconds across the processes, including the comparators. These exclude generation of prior estimates and the third-measurement extension. Per-device mean decision times under load for joint versus matched were 212 vs 179 ms and 244 vs 195 ms. These cover the first two measurements and updates, excluding prior induction and refit. No lifetime speedup, cross-domain or recursive claim.

In the evidence directory using Node 24, each data block has 16 histories in order. In the main data, each arm has first-fit MSE, common-fit MSE, then exact wiring and site. In each history the first two recipients reuse a sign rule, the third is unrelated. The extension records all candidate third actions, their forecasts and the separate replies. The source estimates can be regenerated by running challenge_history.cjs on the IDs, then value_source.cjs on those records.

```bash
node bound_read.cjs
node bound_verify.cjs bound_data_{0..7}.jsonl
node bound_diagnose.cjs bound_data_{0..7}.jsonl
node bound_third_read.cjs bound_plus_{0..7}.jsonl
node bound_panel.cjs bound_sources.jsonl > reproduced.jsonl
node bound_third.cjs reproduced.jsonl > extension.jsonl
```
