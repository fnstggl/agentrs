# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-2-2-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 38 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001257)
- [FACT] Latest independently verified result: status pending, value 0 against target 38, uncertainty 0; excluded: none. 19 signed verifications so far (records: ev-0000001253)
- [FACT] Resources used: duration_s 560.473 of 2.592e+06; money 0 (no limit set); compute_s 189.261 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 8/15, workshop.ledger 5/15, workshop.inspect 2/15 (records: dec-0000000066, dec-0000001194)
- [FACT] operation “workshop.run” chosen 8 time(s) (records: dec-0000000414, dec-0000000495, dec-0000000576, dec-0000000655, dec-0000000740, dec-0000000886, … +2 more)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000066, dec-0000000153, dec-0000000327, dec-0000000806, dec-0000001115)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000240, dec-0000001194)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000686, exp-0000001239)

## 3. What succeeded
- [FACT] 12 executed action(s) finished with status ok: workshop.ledger 5/12, workshop.run 5/12, workshop.inspect 2/12 (records: ev-0000000069, ev-0000000156, ev-0000000243, ev-0000000330, ev-0000000417, ev-0000000498, … +6 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000261)
- [FACT] 3 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000085, ev-0000000170, ev-0000000347)
- [FACT] 8 delayed outcome(s) matured for “workshop.run” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000434, ev-0000000436, ev-0000000517, ev-0000000596, ev-0000000681, ev-0000000906, … +2 more)

## 4. What failed
- [FACT] 3 action(s) did not complete: failed/unknown 2/3, denied/resource_limit 1/3 (records: ev-0000000742, ev-0000000968, ev-0000001040)
- [FACT] 3 obstacle record(s): informational 2/3, resource 1/3 (records: ob-0000000816, ob-0000001046, ob-0000001125)
- [FACT] Obstacle on action aa9ca0c000038_18b520386838e07d: “workshop.run: resource: rate limit: station S5 accepts one run per 150 s; retry in 81 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000816)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3888888888888889): “resource_limit” (basis: ob-0000000816)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.1111111111111111): “unknown” (basis: ob-0000000816)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “invalid_arguments” (basis: ob-0000000816)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “stale_observation” (basis: ob-0000000816)
- [FACT] Obstacle on action aa9ca0c000041_f7dfe5dae8efb6f8: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status failed (unknown)” (records: ob-0000001046)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3684210526315789): “resource_limit” (basis: ob-0000001046)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15789473684210525): “unknown” (basis: ob-0000001046)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “invalid_arguments” (basis: ob-0000001046)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “stale_observation” (basis: ob-0000001046)
- [FACT] Obstacle on action aa9ca0c000042_18b520386838e07d: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001125)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.35): “resource_limit” (basis: ob-0000001125)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2): “unknown” (basis: ob-0000001125)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “invalid_arguments” (basis: ob-0000001125)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “stale_observation” (basis: ob-0000001125)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 12 registered prediction(s) have been resolved; mean absolute error 0.556; 100% within one and 100% within two predictive standard deviations (n=12) (records: pred-0000000086, pred-0000000171, pred-0000000262, pred-0000000348, pred-0000000435, pred-0000000437, … +6 more)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000686, exp-0000001239)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.run 5/8, workshop.ledger 2/8, workshop.inspect 1/8 (total-variation distance 0.20) (records: dec-0000000066, dec-0000000576, dec-0000000655, dec-0000001194)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000816, ob-0000001125)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 27 of 28 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 9/19, experiential 9/19, semantic_adapters 1/19 (records: lu-0000000159, lu-0000000160, lu-0000000246, lu-0000000247, lu-0000000333, lu-0000000420, … +21 more)
- [FACT] Latest such update (frequent; trigger: “matured_outcomes:4_independent/4_rows”): prediction change {'latent_b': 0.06297967582941055, 'latent_z': 0.08913204073905945, 'max_abs': 0.08913204073905945, 'policy_probs': 0.004946370143443346}, weight change {'experiential': 0.3075505197048187, 'heads': 0.4085226058959961}, losses {'consequence': 0.5322293639183044, 'content': 1.0, 'fast_prior': 1.2737200260162354, 'retention': 0.09822727739810944, 'world_model': 2.2128899097442627} (records: lu-0000001242)
- [FACT] Mean absolute error of resolved predictions: 0.809 over the earlier half, 0.303 over the later half (records: pred-0000000086, pred-0000000171, pred-0000000262, pred-0000000518, pred-0000000597, pred-0000000682)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000159, lu-0000000160, lu-0000000246, lu-0000000247, pred-0000000518, pred-0000000597)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 5/14, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000161, mu-0000000248, mu-0000000334, mu-0000000421, mu-0000000504, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000001256)
- [FACT] Record counts — decisions 15, experiments 2, resolved predictions 12, learning updates 28, meta updates 15, obstacles 3 (records: run directory)
