# CAM Live research journal — run obj04

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-4` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001201)
- [FACT] Latest independently verified result: status pending, value 15 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001195)
- [FACT] Resources used: duration_s 575.415 of 2.592e+06; money 0 (no limit set); compute_s 154.077 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 6/15, workshop.inspect 5/15, workshop.ledger 4/15 (records: dec-0000000066, dec-0000001173)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000154, dec-0000000235, dec-0000000313, dec-0000000551, dec-0000000631, dec-0000001173)
- [FACT] operation “workshop.inspect” chosen 5 time(s) (records: dec-0000000387, dec-0000000466, dec-0000000942, dec-0000001019, dec-0000001095)
- [FACT] operation “workshop.ledger” chosen 4 time(s) (records: dec-0000000066, dec-0000000711, dec-0000000789, dec-0000000865)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.run 5/14, workshop.inspect 5/14, workshop.ledger 4/14 (records: ev-0000000069, ev-0000000157, ev-0000000238, ev-0000000391, ev-0000000469, ev-0000000554, … +8 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000083)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 26, mean 3.71, range 0–11 (0 measured by the verifier) (records: ev-0000000168, ev-0000000176, ev-0000000255, ev-0000000480, ev-0000000572, ev-0000000652, … +1 more)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/unknown 1/1 (records: ev-0000000317)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000000396)
- [FACT] Obstacle on action acce5f5000063_cf0825b160b2542e: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000396)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5806451612903226): “resource_limit” (basis: ob-0000000396)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.12903225806451613): “unknown” (basis: ob-0000000396)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03225806451612903): “invalid_arguments” (basis: ob-0000000396)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03225806451612903): “stale_observation” (basis: ob-0000000396)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 5.45; 38% within one and 75% within two predictive standard deviations (n=8) (records: pred-0000000084, pred-0000000169, pred-0000000177, pred-0000000256, pred-0000000481, pred-0000000573, … +2 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.inspect 2/7, workshop.ledger 1/7; second half: workshop.ledger 3/8, workshop.inspect 3/8, workshop.run 2/8 (total-variation distance 0.32) (records: dec-0000000066, dec-0000000551, dec-0000000631, dec-0000001173)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.32 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000551, dec-0000000631, dec-0000001173)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000396)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 22 of 23 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000160, lu-0000000241, lu-0000000320, lu-0000000321, lu-0000000322, lu-0000000395, … +16 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.7840920451904391}, weight change {}, losses {'surprise': 3.192054707023222} (records: lu-0000001198)
- [FACT] Mean absolute error of resolved predictions: 6.63 over the earlier half, 4.26 over the later half (records: pred-0000000084, pred-0000000169, pred-0000000177, pred-0000000481, pred-0000000573, pred-0000000653)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000160, lu-0000000241, lu-0000000320, lu-0000000321, pred-0000000481, pred-0000000573)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 15 skipped (insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 7/15, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000161, mu-0000000242, mu-0000000324, mu-0000000397, mu-0000000473, … +10 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001200)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 8, learning updates 23, meta updates 16, obstacles 1 (records: run directory)
