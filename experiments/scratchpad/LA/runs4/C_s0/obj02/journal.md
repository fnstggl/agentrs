# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001221)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001216)
- [FACT] Resources used: duration_s 400.02 of 2.592e+06; money 0 (no limit set); compute_s 158.68 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001196)
- [FACT] operation “workshop.ledger” chosen 8 time(s) (records: dec-0000000066, dec-0000000155, dec-0000000699, dec-0000000779, dec-0000000962, dec-0000001041, … +2 more)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000242, dec-0000000324, dec-0000000476, dec-0000000549, dec-0000000623, dec-0000000858)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000402)

## 3. What succeeded
- [FACT] 12 executed action(s) finished with status ok: workshop.ledger 8/12, workshop.run 3/12, workshop.inspect 1/12 (records: ev-0000000069, ev-0000000158, ev-0000000245, ev-0000000327, ev-0000000405, ev-0000000703, … +6 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000083, ev-0000000172)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 17, mean 2.43, range 0–7 (0 measured by the verifier) (records: ev-0000000263, ev-0000000265, ev-0000000344, ev-0000000872, ev-0000000880, ev-0000000888, … +1 more)

## 4. What failed
- [FACT] 3 action(s) did not complete: failed/unknown 3/3 (records: ev-0000000480, ev-0000000554, ev-0000000628)
- [FACT] 3 obstacle record(s): informational 3/3 (records: ob-0000000559, ob-0000000633, ob-0000000708)
- [FACT] Obstacle on action acce5f5000035_cf0825b160b2542e: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status failed (unknown)” (records: ob-0000000559)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.42105263157894735): “resource_limit” (basis: ob-0000000559)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.10526315789473684): “unknown” (basis: ob-0000000559)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “invalid_arguments” (basis: ob-0000000559)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “stale_observation” (basis: ob-0000000559)
- [FACT] Obstacle on action acce5f5000036_cf0825b160b2542e: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status failed (unknown)” (records: ob-0000000633)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4): “resource_limit” (basis: ob-0000000633)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15): “unknown” (basis: ob-0000000633)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “invalid_arguments” (basis: ob-0000000633)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “stale_observation” (basis: ob-0000000633)
- [FACT] Obstacle on action acce5f5000037_cf0825b160b2542e: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000708)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.38095238095238093): “resource_limit” (basis: ob-0000000708)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.19047619047619047): “unknown” (basis: ob-0000000708)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “invalid_arguments” (basis: ob-0000000708)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “stale_observation” (basis: ob-0000000708)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 3.12; 44% within one and 100% within two predictive standard deviations (n=9) (records: pred-0000000084, pred-0000000173, pred-0000000264, pred-0000000266, pred-0000000345, pred-0000000873, … +3 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 6/8, workshop.run 2/8 (total-variation distance 0.46) (records: dec-0000000066, dec-0000000549, dec-0000000623, dec-0000001196)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.46 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000549, dec-0000000623, dec-0000001196)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000708)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000161, lu-0000000162, lu-0000000248, lu-0000000249, lu-0000000330, lu-0000000408, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.010442188198317697}, weight change {}, losses {'surprise': 0.3111187058062811} (records: lu-0000001219)
- [FACT] Mean absolute error of resolved predictions: 2.04 over the earlier half, 3.99 over the later half (records: pred-0000000084, pred-0000000173, pred-0000000264, pred-0000000345, pred-0000000873, pred-0000000881)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 15/15); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000163, mu-0000000250, mu-0000000331, mu-0000000409, mu-0000000487, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001220)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 9, learning updates 25, meta updates 15, obstacles 3 (records: run directory)
