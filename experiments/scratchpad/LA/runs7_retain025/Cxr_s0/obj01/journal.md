# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001212)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001207)
- [FACT] Resources used: duration_s 452.258 of 2.592e+06; money 0 (no limit set); compute_s 145.895 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 9/15, workshop.run 5/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001187)
- [FACT] operation “workshop.ledger” chosen 9 time(s) (records: dec-0000000066, dec-0000000156, dec-0000000642, dec-0000000800, dec-0000000876, dec-0000000954, … +3 more)
- [FACT] operation “workshop.run” chosen 5 time(s) (records: dec-0000000242, dec-0000000320, dec-0000000479, dec-0000000553, dec-0000000719)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000402)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.ledger 9/14, workshop.run 4/14, workshop.inspect 1/14 (records: ev-0000000069, ev-0000000159, ev-0000000245, ev-0000000323, ev-0000000405, ev-0000000557, … +8 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000084, ev-0000000176)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 34, mean 5.67, range 0–10 (0 measured by the verifier) (records: ev-0000000262, ev-0000000329, ev-0000000343, ev-0000000570, ev-0000000584, ev-0000000741)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/unknown 1/1 (records: ev-0000000483)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000000562)
- [FACT] Obstacle on action acce5f5000020_cf0825b160b2542e: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status ok” (records: ob-0000000562)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.26666666666666666): “resource_limit” (basis: ob-0000000562)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.13333333333333333): “unknown” (basis: ob-0000000562)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “invalid_arguments” (basis: ob-0000000562)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “stale_observation” (basis: ob-0000000562)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 3.56; 50% within one and 62% within two predictive standard deviations (n=8) (records: pred-0000000085, pred-0000000177, pred-0000000263, pred-0000000330, pred-0000000344, pred-0000000571, … +2 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 7/8, workshop.run 1/8 (total-variation distance 0.59) (records: dec-0000000066, dec-0000000553, dec-0000000642, dec-0000001187)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.59 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000553, dec-0000000642, dec-0000001187)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 25 of 26 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 9/19, heads 9/19, semantic_adapters 1/19 (records: lu-0000000073, lu-0000000074, lu-0000000162, lu-0000000248, lu-0000000326, lu-0000000327, … +19 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.004192105874982224}, weight change {}, losses {'surprise': 0.19154618150136413} (records: lu-0000001210)
- [FACT] Mean absolute error of resolved predictions: 2.61 over the earlier half, 4.5 over the later half (records: pred-0000000085, pred-0000000177, pred-0000000263, pred-0000000344, pred-0000000571, pred-0000000585)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 15/15); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000163, mu-0000000249, mu-0000000328, mu-0000000410, mu-0000000489, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001211)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 8, learning updates 26, meta updates 15, obstacles 1 (records: run directory)
