# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001195)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001190)
- [FACT] Resources used: duration_s 368.152 of 2.592e+06; money 0 (no limit set); compute_s 136.849 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 8/15, workshop.ledger 6/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001167)
- [FACT] operation “workshop.run” chosen 8 time(s) (records: dec-0000000156, dec-0000000237, dec-0000000395, dec-0000000702, dec-0000000774, dec-0000000851, … +2 more)
- [FACT] operation “workshop.ledger” chosen 6 time(s) (records: dec-0000000066, dec-0000000467, dec-0000000548, dec-0000000625, dec-0000001022, dec-0000001167)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000317)

## 3. What succeeded
- [FACT] 10 executed action(s) finished with status ok: workshop.ledger 6/10, workshop.run 3/10, workshop.inspect 1/10 (records: ev-0000000069, ev-0000000159, ev-0000000240, ev-0000000320, ev-0000000471, ev-0000000551, … +4 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000082)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 19, mean 2.71, range 0–7 (0 measured by the verifier) (records: ev-0000000175, ev-0000000179, ev-0000000258, ev-0000000862, ev-0000000876, ev-0000000884, … +1 more)

## 4. What failed
- [FACT] 5 action(s) did not complete: failed/unknown 3/5, denied/resource_limit 2/5 (records: ev-0000000399, ev-0000000706, ev-0000000779, ev-0000000957, ev-0000001104)
- [FACT] 5 obstacle record(s): informational 3/5, resource 2/5 (records: ob-0000000478, ob-0000000786, ob-0000000860, ob-0000001031, ob-0000001176)
- [FACT] Obstacle on action acce5f5000034_cf0825b160b2542e: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000478)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4): “resource_limit” (basis: ob-0000000478)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15): “unknown” (basis: ob-0000000478)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “invalid_arguments” (basis: ob-0000000478)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “stale_observation” (basis: ob-0000000478)
- [FACT] Obstacle on action acce5f5000038_cf0825b160b2542e: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status failed (unknown)” (records: ob-0000000786)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.38095238095238093): “resource_limit” (basis: ob-0000000786)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.19047619047619047): “unknown” (basis: ob-0000000786)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “invalid_arguments” (basis: ob-0000000786)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “stale_observation” (basis: ob-0000000786)
- [FACT] Obstacle on action acce5f5000039_cf0825b160b2542e: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status ok” (records: ob-0000000860)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.36363636363636365): “resource_limit” (basis: ob-0000000860)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.22727272727272727): “unknown” (basis: ob-0000000860)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “invalid_arguments” (basis: ob-0000000860)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “stale_observation” (basis: ob-0000000860)
- [FACT] Obstacle on action acce5f5000041_cf0825b160b2542e: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 82 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001031)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.391304347826087): “resource_limit” (basis: ob-0000001031)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.21739130434782608): “unknown” (basis: ob-0000001031)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “invalid_arguments” (basis: ob-0000001031)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “stale_observation” (basis: ob-0000001031)
- [FACT] Obstacle on action acce5f5000043_cf0825b160b2542e: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 58 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001176)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4166666666666667): “resource_limit” (basis: ob-0000001176)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.20833333333333334): “unknown” (basis: ob-0000001176)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “invalid_arguments” (basis: ob-0000001176)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “stale_observation” (basis: ob-0000001176)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 3.73; 25% within one and 75% within two predictive standard deviations (n=8) (records: pred-0000000083, pred-0000000176, pred-0000000180, pred-0000000259, pred-0000000863, pred-0000000877, … +2 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.run 5/8, workshop.ledger 3/8 (total-variation distance 0.20) (records: dec-0000000066, dec-0000000548, dec-0000000625, dec-0000001167)
- [FACT] After 3 obstacle(s) the next chosen action used a different operation (records: ob-0000000478, ob-0000001031, ob-0000001176)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/16, experiential 8/16 (records: lu-0000000162, lu-0000000163, lu-0000000243, lu-0000000244, lu-0000000323, lu-0000000402, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.01768829282636351}, weight change {}, losses {'surprise': 0.46507847310682504} (records: lu-0000001193)
- [FACT] Mean absolute error of resolved predictions: 2.87 over the earlier half, 4.59 over the later half (records: pred-0000000083, pred-0000000176, pred-0000000180, pred-0000000863, pred-0000000877, pred-0000000885)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 15/15); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000164, mu-0000000245, mu-0000000324, mu-0000000403, mu-0000000479, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001194)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 8, learning updates 24, meta updates 15, obstacles 5 (records: run directory)
