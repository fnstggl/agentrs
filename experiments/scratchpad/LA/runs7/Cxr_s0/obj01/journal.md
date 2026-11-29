# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001180)
- [FACT] Latest independently verified result: status pending, value 28 against target 100, uncertainty 0; excluded: none. 18 signed verifications so far (records: ev-0000001176)
- [FACT] Resources used: duration_s 542.019 of 2.592e+06; money 0 (no limit set); compute_s 140.256 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 9/15, workshop.ledger 4/15, workshop.inspect 2/15 (records: dec-0000000066, dec-0000001134)
- [FACT] operation “workshop.run” chosen 9 time(s) (records: dec-0000000066, dec-0000000227, dec-0000000306, dec-0000000465, dec-0000000542, dec-0000000609, … +3 more)
- [FACT] operation “workshop.ledger” chosen 4 time(s) (records: dec-0000000386, dec-0000000755, dec-0000000902, dec-0000000980)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000150, dec-0000001057)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: workshop.run 5/11, workshop.ledger 4/11, workshop.inspect 2/11 (records: ev-0000000069, ev-0000000153, ev-0000000230, ev-0000000309, ev-0000000389, ev-0000000468, … +5 more)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 31, mean 4.43, range 0–8 (0 measured by the verifier) (records: ev-0000000090, ev-0000000092, ev-0000000247, ev-0000000327, ev-0000000485, ev-0000000632, … +1 more)

## 4. What failed
- [FACT] 4 action(s) did not complete: denied/resource_limit 3/4, failed/unknown 1/4 (records: ev-0000000544, ev-0000000693, ev-0000000838, ev-0000001138)
- [FACT] 4 obstacle record(s): resource 3/4, informational 1/4 (records: ob-0000000618, ob-0000000764, ob-0000000911, ob-0000001168)
- [FACT] Obstacle on action acce5f5000021_9334f7d3c96b2276: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 3 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000618)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.375): “resource_limit” (basis: ob-0000000618)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “invalid_arguments” (basis: ob-0000000618)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “stale_observation” (basis: ob-0000000618)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “visual_grounding” (basis: ob-0000000618)
- [FACT] Obstacle on action acce5f5000023_8c5d970814bce810: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 7 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000764)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4117647058823529): “resource_limit” (basis: ob-0000000764)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “invalid_arguments” (basis: ob-0000000764)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “stale_observation” (basis: ob-0000000764)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “visual_grounding” (basis: ob-0000000764)
- [FACT] Obstacle on action acce5f5000025_4b535dabc1981ba6: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 63 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000911)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4444444444444444): “resource_limit” (basis: ob-0000000911)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “invalid_arguments” (basis: ob-0000000911)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “stale_observation” (basis: ob-0000000911)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “visual_grounding” (basis: ob-0000000911)
- [FACT] Obstacle on action acce5f5000029_c9650b7cc2488d7d: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked” (records: ob-0000001168)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.42105263157894735): “resource_limit” (basis: ob-0000001168)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.10526315789473684): “unknown” (basis: ob-0000001168)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “invalid_arguments” (basis: ob-0000001168)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “stale_observation” (basis: ob-0000001168)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 2.69; 57% within one and 86% within two predictive standard deviations (n=7) (records: pred-0000000091, pred-0000000093, pred-0000000248, pred-0000000328, pred-0000000486, pred-0000000633, … +1 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000001168)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.inspect 1/7, workshop.ledger 1/7; second half: workshop.run 4/8, workshop.ledger 3/8, workshop.inspect 1/8 (total-variation distance 0.23) (records: dec-0000000066, dec-0000000542, dec-0000000609, dec-0000001134)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000764, ob-0000000911)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 26 of 27 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 9/19, heads 9/19, semantic_adapters 1/19 (records: lu-0000000073, lu-0000000074, lu-0000000156, lu-0000000233, lu-0000000312, lu-0000000313, … +20 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 1.0819156002629686}, weight change {}, losses {'surprise': 5.891093457965299} (records: lu-0000001167)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 8/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 7/15); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000157, mu-0000000234, mu-0000000314, mu-0000000394, mu-0000000472, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000001179)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 7, learning updates 27, meta updates 15, obstacles 4 (records: run directory)
