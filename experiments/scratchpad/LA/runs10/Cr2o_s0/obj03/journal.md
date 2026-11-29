# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001198)
- [FACT] Latest independently verified result: status pending, value 21 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001193)
- [FACT] Resources used: duration_s 491.87 of 2.592e+06; money 0 (no limit set); compute_s 140.499 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 8/15, workshop.ledger 6/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001172)
- [FACT] operation “workshop.run” chosen 8 time(s) (records: dec-0000000066, dec-0000000147, dec-0000000381, dec-0000000455, dec-0000000546, dec-0000000700, … +2 more)
- [FACT] operation “workshop.ledger” chosen 6 time(s) (records: dec-0000000303, dec-0000000623, dec-0000000844, dec-0000001018, dec-0000001095, dec-0000001172)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000225)

## 3. What succeeded
- [FACT] 12 executed action(s) finished with status ok: workshop.ledger 6/12, workshop.run 5/12, workshop.inspect 1/12 (records: ev-0000000069, ev-0000000150, ev-0000000228, ev-0000000306, ev-0000000459, ev-0000000549, … +6 more)
- [FACT] 9 delayed outcome(s) matured for “workshop.run” actions: total 26, mean 2.89, range 0–8 (0 measured by the verifier) (records: ev-0000000087, ev-0000000089, ev-0000000168, ev-0000000472, ev-0000000486, ev-0000000567, … +3 more)

## 4. What failed
- [FACT] 3 action(s) did not complete: failed/unknown 3/3 (records: ev-0000000385, ev-0000000704, ev-0000000776)
- [FACT] 3 obstacle record(s): informational 3/3 (records: ob-0000000464, ob-0000000781, ob-0000000854)
- [FACT] Obstacle on action acce5f5000049_cf0825b160b2542e: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status ok” (records: ob-0000000464)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4): “resource_limit” (basis: ob-0000000464)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15): “unknown” (basis: ob-0000000464)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “invalid_arguments” (basis: ob-0000000464)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “stale_observation” (basis: ob-0000000464)
- [FACT] Obstacle on action acce5f5000053_ceb181b02860b703: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status failed (unknown)” (records: ob-0000000781)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.38095238095238093): “resource_limit” (basis: ob-0000000781)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.19047619047619047): “unknown” (basis: ob-0000000781)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “invalid_arguments” (basis: ob-0000000781)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “stale_observation” (basis: ob-0000000781)
- [FACT] Obstacle on action acce5f5000054_ceb181b02860b703: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000854)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.36363636363636365): “resource_limit” (basis: ob-0000000854)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.22727272727272727): “unknown” (basis: ob-0000000854)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “invalid_arguments” (basis: ob-0000000854)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “stale_observation” (basis: ob-0000000854)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 3.29; 33% within one and 100% within two predictive standard deviations (n=9) (records: pred-0000000088, pred-0000000090, pred-0000000169, pred-0000000473, pred-0000000487, pred-0000000568, … +3 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.inspect 1/7, workshop.ledger 1/7; second half: workshop.ledger 5/8, workshop.run 3/8 (total-variation distance 0.48) (records: dec-0000000066, dec-0000000546, dec-0000000623, dec-0000001172)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.48 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000546, dec-0000000623, dec-0000001172)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000854)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 9/18, heads 9/18 (records: lu-0000000153, lu-0000000154, lu-0000000231, lu-0000000232, lu-0000000309, lu-0000000388, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.0113962194443928}, weight change {}, losses {'surprise': 0.2534153368174375} (records: lu-0000001196)
- [FACT] Mean absolute error of resolved predictions: 4.12 over the earlier half, 2.62 over the later half (records: pred-0000000088, pred-0000000090, pred-0000000169, pred-0000000487, pred-0000000568, pred-0000000941)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000153, lu-0000000154, lu-0000000231, lu-0000000232, pred-0000000487, pred-0000000568)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 4/14, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 4/14, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000155, mu-0000000233, mu-0000000310, mu-0000000391, mu-0000000465, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001197)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 9, learning updates 25, meta updates 15, obstacles 3 (records: run directory)
