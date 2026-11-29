# CAM Live research journal — run obj05

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-5` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001173)
- [FACT] Latest independently verified result: status pending, value 5 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001168)
- [FACT] Resources used: duration_s 374.678 of 2.592e+06; money 0 (no limit set); compute_s 188.21 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 8/15, workshop.ledger 5/15, workshop.inspect 2/15 (records: dec-0000000066, dec-0000001148)
- [FACT] operation “workshop.run” chosen 8 time(s) (records: dec-0000000154, dec-0000000320, dec-0000000413, dec-0000000649, dec-0000000713, dec-0000000796, … +2 more)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000066, dec-0000000232, dec-0000000925, dec-0000001069, dec-0000001148)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000484, dec-0000000564)

## 3. What succeeded
- [FACT] 9 executed action(s) finished with status ok: workshop.ledger 5/9, workshop.run 2/9, workshop.inspect 2/9 (records: ev-0000000069, ev-0000000236, ev-0000000323, ev-0000000488, ev-0000000567, ev-0000000717, … +3 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000084, ev-0000000253)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 11, mean 1.83, range 0–3 (0 measured by the verifier) (records: ev-0000000335, ev-0000000343, ev-0000000345, ev-0000000353, ev-0000000578, ev-0000000739)

## 4. What failed
- [FACT] 6 action(s) did not complete: denied/resource_limit 4/6, failed/unknown 2/6 (records: ev-0000000158, ev-0000000417, ev-0000000651, ev-0000000798, ev-0000000862, ev-0000001006)
- [FACT] 6 obstacle record(s): resource 4/6, informational 2/6 (records: ob-0000000241, ob-0000000494, ob-0000000725, ob-0000000867, ob-0000000935, ob-0000001078)
- [FACT] Obstacle on action acce5f5000079_5687601747230d6a: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000494)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4375): “resource_limit” (basis: ob-0000000494)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.28125): “unknown” (basis: ob-0000000494)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03125): “invalid_arguments” (basis: ob-0000000494)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03125): “stale_observation” (basis: ob-0000000494)
- [FACT] Obstacle on action acce5f5000082_ceaa83e93374d1c5: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 9 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000725)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.45454545454545453): “resource_limit” (basis: ob-0000000725)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2727272727272727): “unknown” (basis: ob-0000000725)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.030303030303030304): “invalid_arguments” (basis: ob-0000000725)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.030303030303030304): “stale_observation” (basis: ob-0000000725)
- [FACT] Obstacle on action acce5f5000084_ceaa83e93374d1c5: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 60 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000867)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.47058823529411764): “resource_limit” (basis: ob-0000000867)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2647058823529412): “unknown” (basis: ob-0000000867)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.029411764705882353): “invalid_arguments” (basis: ob-0000000867)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.029411764705882353): “stale_observation” (basis: ob-0000000867)
- [FACT] Obstacle on action acce5f5000085_ceaa83e93374d1c5: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 51 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000935)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4857142857142857): “resource_limit” (basis: ob-0000000935)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2571428571428571): “unknown” (basis: ob-0000000935)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.02857142857142857): “invalid_arguments” (basis: ob-0000000935)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.02857142857142857): “stale_observation” (basis: ob-0000000935)
- [FACT] Obstacle on action acce5f5000087_ceaa83e93374d1c5: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 25 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001078)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5): “resource_limit” (basis: ob-0000001078)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.25): “unknown” (basis: ob-0000001078)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.027777777777777776): “invalid_arguments” (basis: ob-0000001078)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.027777777777777776): “stale_observation” (basis: ob-0000001078)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 1.15; 100% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000085, pred-0000000254, pred-0000000336, pred-0000000344, pred-0000000346, pred-0000000354, … +2 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 3/7, workshop.ledger 2/7, workshop.inspect 2/7; second half: workshop.run 5/8, workshop.ledger 3/8 (total-variation distance 0.29) (records: dec-0000000066, dec-0000000564, dec-0000000649, dec-0000001148)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.29 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000564, dec-0000000649, dec-0000001148)
- [FACT] After 4 obstacle(s) the next chosen action used a different operation (records: ob-0000000241, ob-0000000494, ob-0000000935, ob-0000001078)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000073, lu-0000000161, lu-0000000240, lu-0000000326, lu-0000000327, lu-0000000420, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.015464427497154036}, weight change {}, losses {'surprise': 0.2714417784825919} (records: lu-0000001171)
- [FACT] Mean absolute error of resolved predictions: 1.45 over the earlier half, 0.847 over the later half (records: pred-0000000085, pred-0000000254, pred-0000000336, pred-0000000346, pred-0000000354, pred-0000000579)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000073, lu-0000000161, lu-0000000240, lu-0000000326, pred-0000000346, pred-0000000354)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 6/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 5/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 4/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000162, mu-0000000242, mu-0000000328, mu-0000000423, mu-0000000495, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001172)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 8, learning updates 25, meta updates 15, obstacles 6 (records: run directory)
