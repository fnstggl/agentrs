# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001039)
- [FACT] Latest independently verified result: status pending, value 2 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001034)
- [FACT] Resources used: duration_s 229.073 of 2.592e+06; money 0 (no limit set); compute_s 102.776 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 8/15, workshop.ledger 5/15, workshop.inspect 2/15 (records: dec-0000000038, dec-0000001010)
- [FACT] operation “workshop.run” chosen 8 time(s) (records: dec-0000000235, dec-0000000317, dec-0000000381, dec-0000000447, dec-0000000670, dec-0000000732, … +2 more)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000038, dec-0000000097, dec-0000000515, dec-0000000594, dec-0000000868)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000158, dec-0000001010)

## 3. What succeeded
- [FACT] 8 executed action(s) finished with status ok: workshop.ledger 5/8, workshop.inspect 2/8, workshop.run 1/8 (records: ev-0000000041, ev-0000000100, ev-0000000161, ev-0000000238, ev-0000000519, ev-0000000597, … +2 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000172)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000052, ev-0000000111)
- [FACT] 2 delayed outcome(s) matured for “workshop.run” actions: total 4, mean 2, range 2–2 (0 measured by the verifier) (records: ev-0000000251, ev-0000000259)

## 4. What failed
- [FACT] 7 action(s) did not complete: denied/resource_limit 7/7 (records: ev-0000000319, ev-0000000384, ev-0000000450, ev-0000000672, ev-0000000735, ev-0000000803, … +1 more)
- [FACT] 7 obstacle record(s): resource 7/7 (records: ob-0000000389, ob-0000000456, ob-0000000525, ob-0000000741, ob-0000000809, ob-0000000877, … +1 more)
- [FACT] Obstacle on action acce5f5000006_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 70 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000525)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2857142857142857): “resource_limit” (basis: ob-0000000525)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “invalid_arguments” (basis: ob-0000000525)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000000525)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “visual_grounding” (basis: ob-0000000525)
- [FACT] Obstacle on action acce5f5000009_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 40 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000741)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3333333333333333): “resource_limit” (basis: ob-0000000741)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “invalid_arguments” (basis: ob-0000000741)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “stale_observation” (basis: ob-0000000741)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “visual_grounding” (basis: ob-0000000741)
- [FACT] Obstacle on action acce5f5000010_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 33 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000809)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.375): “resource_limit” (basis: ob-0000000809)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “invalid_arguments” (basis: ob-0000000809)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “stale_observation” (basis: ob-0000000809)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “visual_grounding” (basis: ob-0000000809)
- [FACT] Obstacle on action acce5f5000011_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 25 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000877)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4117647058823529): “resource_limit” (basis: ob-0000000877)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “invalid_arguments” (basis: ob-0000000877)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “stale_observation” (basis: ob-0000000877)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “visual_grounding” (basis: ob-0000000877)
- [FACT] Obstacle on action acce5f5000013_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 7 s”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000001020)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4444444444444444): “resource_limit” (basis: ob-0000001020)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “invalid_arguments” (basis: ob-0000001020)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “stale_observation” (basis: ob-0000001020)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “visual_grounding” (basis: ob-0000001020)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 4 registered prediction(s) have been resolved; mean absolute error 1.14; 75% within one and 100% within two predictive standard deviations (n=4) (records: pred-0000000053, pred-0000000112, pred-0000000173, pred-0000000252)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.run 4/8, workshop.ledger 3/8, workshop.inspect 1/8 (total-variation distance 0.09) (records: dec-0000000038, dec-0000000447, dec-0000000515, dec-0000001010)
- [FACT] After 3 obstacle(s) the next chosen action used a different operation (records: ob-0000000525, ob-0000000877, ob-0000001020)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 22 of 22 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000103, lu-0000000164, lu-0000000241, lu-0000000242, lu-0000000243, lu-0000000322, … +16 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.05439057783026203}, weight change {}, losses {'surprise': 0.7842369508779866} (records: lu-0000001037)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 12/15, no_policy_update_recorded 3/15); latest bootstrap mix 1.0 (records: mu-0000000044, mu-0000000104, mu-0000000165, mu-0000000244, mu-0000000323, mu-0000000390, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001038)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 4, learning updates 22, meta updates 15, obstacles 7 (records: run directory)
