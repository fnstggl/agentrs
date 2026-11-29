# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001210)
- [FACT] Latest independently verified result: status pending, value 27 against target 100, uncertainty 0; excluded: none. 18 signed verifications so far (records: ev-0000001204)
- [FACT] Resources used: duration_s 2098.95 of 2.592e+06; money 0 (no limit set); compute_s 167.818 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 9/15, workshop.ledger 4/15, workshop.inspect 2/15 (records: dec-0000000066, dec-0000001154)
- [FACT] operation “workshop.run” chosen 9 time(s) (records: dec-0000000154, dec-0000000234, dec-0000000315, dec-0000000394, dec-0000000472, dec-0000000551, … +3 more)
- [FACT] operation “workshop.ledger” chosen 4 time(s) (records: dec-0000000694, dec-0000000850, dec-0000000927, dec-0000001075)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000066, dec-0000000773)

## 3. What succeeded
- [FACT] 12 executed action(s) finished with status ok: workshop.run 6/12, workshop.ledger 4/12, workshop.inspect 2/12 (records: ev-0000000069, ev-0000000157, ev-0000000237, ev-0000000318, ev-0000000397, ev-0000000475, … +6 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000082)
- [FACT] 9 delayed outcome(s) matured for “workshop.run” actions: total 31, mean 3.44, range 0–6 (0 measured by the verifier) (records: ev-0000000170, ev-0000000176, ev-0000000255, ev-0000000336, ev-0000000414, ev-0000000492, … +3 more)

## 4. What failed
- [FACT] 3 action(s) did not complete: failed/unknown 2/3, denied/resource_limit 1/3 (records: ev-0000000634, ev-0000001007, ev-0000001158)
- [FACT] 3 obstacle record(s): informational 2/3, resource 1/3 (records: ob-0000000703, ob-0000001085, ob-0000001208)
- [FACT] Obstacle on action acce5f5000052_c3ceef1a00d14267: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 78 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000703)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5): “resource_limit” (basis: ob-0000000703)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “invalid_arguments” (basis: ob-0000000703)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “stale_observation” (basis: ob-0000000703)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “visual_grounding” (basis: ob-0000000703)
- [FACT] Obstacle on action acce5f5000057_a5f9bafa760f4e38: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001085)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.47619047619047616): “resource_limit” (basis: ob-0000001085)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.09523809523809523): “unknown” (basis: ob-0000001085)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “invalid_arguments” (basis: ob-0000001085)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “stale_observation” (basis: ob-0000001085)
- [FACT] Obstacle on action acce5f5000059_a5f9bafa760f4e38: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked” (records: ob-0000001208)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.45454545454545453): “resource_limit” (basis: ob-0000001208)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.13636363636363635): “unknown” (basis: ob-0000001208)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “invalid_arguments” (basis: ob-0000001208)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “stale_observation” (basis: ob-0000001208)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 10 registered prediction(s) have been resolved; mean absolute error 2.29; 70% within one and 100% within two predictive standard deviations (n=10) (records: pred-0000000083, pred-0000000171, pred-0000000177, pred-0000000256, pred-0000000337, pred-0000000415, … +4 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000001208)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 6/7, workshop.inspect 1/7; second half: workshop.ledger 4/8, workshop.run 3/8, workshop.inspect 1/8 (total-variation distance 0.50) (records: dec-0000000066, dec-0000000551, dec-0000000632, dec-0000001154)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.50 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000551, dec-0000000632, dec-0000001154)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000703, ob-0000001085)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 26 of 27 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 9/18, heads 9/18 (records: lu-0000000073, lu-0000000160, lu-0000000240, lu-0000000241, lu-0000000321, lu-0000000322, … +20 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.35445236091385013}, weight change {}, losses {'surprise': 2.5967901982804644} (records: lu-0000001207)
- [FACT] Mean absolute error of resolved predictions: 1.57 over the earlier half, 3.01 over the later half (records: pred-0000000083, pred-0000000171, pred-0000000177, pred-0000000415, pred-0000000493, pred-0000000574)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 8/14, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000161, mu-0000000242, mu-0000000323, mu-0000000401, mu-0000000479, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000001209)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 10, learning updates 27, meta updates 15, obstacles 3 (records: run directory)
