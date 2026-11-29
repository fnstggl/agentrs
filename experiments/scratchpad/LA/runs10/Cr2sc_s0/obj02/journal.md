# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001207)
- [FACT] Latest independently verified result: status pending, value 8 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001202)
- [FACT] Resources used: duration_s 338.336 of 2.592e+06; money 0 (no limit set); compute_s 136.87 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 8/15, workshop.run 5/15, workshop.inspect 2/15 (records: dec-0000000067, dec-0000001182)
- [FACT] operation “workshop.ledger” chosen 8 time(s) (records: dec-0000000067, dec-0000000618, dec-0000000782, dec-0000000867, dec-0000000952, dec-0000001028, … +2 more)
- [FACT] operation “workshop.run” chosen 5 time(s) (records: dec-0000000157, dec-0000000239, dec-0000000317, dec-0000000470, dec-0000000545)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000390, dec-0000000705)

## 3. What succeeded
- [FACT] 12 executed action(s) finished with status ok: workshop.ledger 8/12, workshop.run 2/12, workshop.inspect 2/12 (records: ev-0000000070, ev-0000000160, ev-0000000242, ev-0000000394, ev-0000000622, ev-0000000708, … +6 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000083)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 11, mean 1.83, range 0–5 (0 measured by the verifier) (records: ev-0000000178, ev-0000000180, ev-0000000259, ev-0000000642, ev-0000000797, ev-0000000876)

## 4. What failed
- [FACT] 3 action(s) did not complete: failed/unknown 3/3 (records: ev-0000000321, ev-0000000474, ev-0000000550)
- [FACT] 3 obstacle record(s): informational 3/3 (records: ob-0000000399, ob-0000000555, ob-0000000628)
- [FACT] Obstacle on action acce5f5000033_cf0825b160b2542e: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000399)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.35294117647058826): “resource_limit” (basis: ob-0000000399)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.11764705882352941): “unknown” (basis: ob-0000000399)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “invalid_arguments” (basis: ob-0000000399)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “stale_observation” (basis: ob-0000000399)
- [FACT] Obstacle on action acce5f5000035_cf0825b160b2542e: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status failed (unknown)” (records: ob-0000000555)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3333333333333333): “resource_limit” (basis: ob-0000000555)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “unknown” (basis: ob-0000000555)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “invalid_arguments” (basis: ob-0000000555)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “stale_observation” (basis: ob-0000000555)
- [FACT] Obstacle on action acce5f5000036_cf0825b160b2542e: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000628)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3157894736842105): “resource_limit” (basis: ob-0000000628)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.21052631578947367): “unknown” (basis: ob-0000000628)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “invalid_arguments” (basis: ob-0000000628)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “stale_observation” (basis: ob-0000000628)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 2.01; 100% within one and 100% within two predictive standard deviations (n=7) (records: pred-0000000084, pred-0000000179, pred-0000000181, pred-0000000260, pred-0000000643, pred-0000000798, … +1 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.ledger 1/7, workshop.inspect 1/7; second half: workshop.ledger 7/8, workshop.inspect 1/8 (total-variation distance 0.73) (records: dec-0000000067, dec-0000000545, dec-0000000618, dec-0000001182)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.73 ≥ 0.25); the records do not say why (basis: dec-0000000067, dec-0000000545, dec-0000000618, dec-0000001182)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000399, ob-0000000628)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 9/18, heads 9/18 (records: lu-0000000074, lu-0000000163, lu-0000000164, lu-0000000245, lu-0000000324, lu-0000000325, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.00936269104828271}, weight change {}, losses {'surprise': 0.272950621024615} (records: lu-0000001205)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 10/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000165, mu-0000000246, mu-0000000327, mu-0000000400, mu-0000000480, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001206)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 7, learning updates 25, meta updates 15, obstacles 3 (records: run directory)
