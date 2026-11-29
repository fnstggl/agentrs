# CAM Live research journal — run obj04

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-4` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001164)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001159)
- [FACT] Resources used: duration_s 411.835 of 2.592e+06; money 0 (no limit set); compute_s 160.554 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 7/15, workshop.ledger 6/15, workshop.inspect 2/15 (records: dec-0000000066, dec-0000001138)
- [FACT] operation “workshop.run” chosen 7 time(s) (records: dec-0000000154, dec-0000000313, dec-0000000379, dec-0000000445, dec-0000000526, dec-0000000671, … +1 more)
- [FACT] operation “workshop.ledger” chosen 6 time(s) (records: dec-0000000066, dec-0000000821, dec-0000000902, dec-0000000979, dec-0000001054, dec-0000001138)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000235, dec-0000000590)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: workshop.ledger 6/11, workshop.run 3/11, workshop.inspect 2/11 (records: ev-0000000069, ev-0000000157, ev-0000000238, ev-0000000449, ev-0000000594, ev-0000000674, … +5 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000083)
- [FACT] 5 delayed outcome(s) matured for “workshop.run” actions: total 29, mean 5.8, range 0–11 (0 measured by the verifier) (records: ev-0000000174, ev-0000000176, ev-0000000468, ev-0000000691, ev-0000001074)

## 4. What failed
- [FACT] 4 action(s) did not complete: denied/resource_limit 3/4, failed/unknown 1/4 (records: ev-0000000315, ev-0000000382, ev-0000000528, ev-0000000755)
- [FACT] 4 obstacle record(s): resource 3/4, informational 1/4 (records: ob-0000000387, ob-0000000454, ob-0000000600, ob-0000000831)
- [FACT] Obstacle on action acce5f5000063_868fe2e7ca6af04a: “workshop.run: resource: rate limit: station S5 accepts one run per 150 s; retry in 51 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000387)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5238095238095238): “resource_limit” (basis: ob-0000000387)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “invalid_arguments” (basis: ob-0000000387)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “stale_observation” (basis: ob-0000000387)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “visual_grounding” (basis: ob-0000000387)
- [FACT] Obstacle on action acce5f5000064_868fe2e7ca6af04a: “workshop.run: resource: rate limit: station S5 accepts one run per 150 s; retry in 43 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000454)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5454545454545454): “resource_limit” (basis: ob-0000000454)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “invalid_arguments” (basis: ob-0000000454)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “stale_observation” (basis: ob-0000000454)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “visual_grounding” (basis: ob-0000000454)
- [FACT] Obstacle on action acce5f5000066_2ef930d55b8ca51c: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 81 s”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000600)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5652173913043478): “resource_limit” (basis: ob-0000000600)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “invalid_arguments” (basis: ob-0000000600)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “stale_observation” (basis: ob-0000000600)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “visual_grounding” (basis: ob-0000000600)
- [FACT] Obstacle on action acce5f5000069_c9650b7cc2488d7d: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000831)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5416666666666666): “resource_limit” (basis: ob-0000000831)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “unknown” (basis: ob-0000000831)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “invalid_arguments” (basis: ob-0000000831)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “stale_observation” (basis: ob-0000000831)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 6 registered prediction(s) have been resolved; mean absolute error 4.12; 50% within one and 67% within two predictive standard deviations (n=6) (records: pred-0000000084, pred-0000000175, pred-0000000177, pred-0000000469, pred-0000000692, pred-0000001075)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.ledger 1/7, workshop.inspect 1/7; second half: workshop.ledger 5/8, workshop.run 2/8, workshop.inspect 1/8 (total-variation distance 0.48) (records: dec-0000000066, dec-0000000526, dec-0000000590, dec-0000001138)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.48 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000526, dec-0000000590, dec-0000001138)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000600, ob-0000000831)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 22 of 23 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000160, lu-0000000241, lu-0000000242, lu-0000000318, lu-0000000319, lu-0000000386, … +16 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.008753027880758633}, weight change {}, losses {'surprise': 0.29094157142104093} (records: lu-0000001162)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 15/15); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000161, mu-0000000243, mu-0000000321, mu-0000000388, mu-0000000455, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001163)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 6, learning updates 23, meta updates 15, obstacles 4 (records: run directory)
