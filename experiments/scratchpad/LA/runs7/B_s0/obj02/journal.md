# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001175)
- [FACT] Latest independently verified result: status pending, value 16 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001169)
- [FACT] Resources used: duration_s 498.191 of 2.592e+06; money 0 (no limit set); compute_s 151.905 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 9/15, workshop.ledger 5/15, workshop.inspect 1/15 (records: dec-0000000067, dec-0000001162)
- [FACT] operation “workshop.run” chosen 9 time(s) (records: dec-0000000067, dec-0000000148, dec-0000000381, dec-0000000460, dec-0000000617, dec-0000000688, … +3 more)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000227, dec-0000000539, dec-0000000831, dec-0000001005, dec-0000001083)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000304)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000004, exp-0000000700)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: workshop.run 5/11, workshop.ledger 5/11, workshop.inspect 1/11 (records: ev-0000000070, ev-0000000151, ev-0000000230, ev-0000000307, ev-0000000384, ev-0000000463, … +5 more)
- [FACT] 8 delayed outcome(s) matured for “workshop.run” actions: total 18, mean 2.25, range 0–6 (0 measured by the verifier) (records: ev-0000000086, ev-0000000090, ev-0000000169, ev-0000000401, ev-0000000481, ev-0000000924, … +2 more)

## 4. What failed
- [FACT] 4 action(s) did not complete: failed/unknown 2/4, denied/resource_limit 2/4 (records: ev-0000000621, ev-0000000691, ev-0000000759, ev-0000001164)
- [FACT] 4 obstacle record(s): informational 2/4, resource 2/4 (records: ob-0000000696, ob-0000000765, ob-0000000840, ob-0000001173)
- [FACT] Obstacle on action acce5f5000037_a5f9bafa760f4e38: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000696)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.21428571428571427): “resource_limit” (basis: ob-0000000696)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.14285714285714285): “unknown” (basis: ob-0000000696)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “invalid_arguments” (basis: ob-0000000696)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000000696)
- [FACT] Obstacle on action acce5f5000038_005d1d0735c57de4: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 61 s”; next: “alternative workshop.run finished with status failed (unknown)” (records: ob-0000000765)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.26666666666666666): “resource_limit” (basis: ob-0000000765)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.13333333333333333): “unknown” (basis: ob-0000000765)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “invalid_arguments” (basis: ob-0000000765)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “stale_observation” (basis: ob-0000000765)
- [FACT] Obstacle on action acce5f5000039_a5f9bafa760f4e38: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000840)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.25): “resource_limit” (basis: ob-0000000840)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.1875): “unknown” (basis: ob-0000000840)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “invalid_arguments” (basis: ob-0000000840)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “stale_observation” (basis: ob-0000000840)
- [FACT] Obstacle on action acce5f5000044_780963d7c889af32: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 36 s” (records: ob-0000001173)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.29411764705882354): “resource_limit” (basis: ob-0000001173)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.17647058823529413): “unknown” (basis: ob-0000001173)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “invalid_arguments” (basis: ob-0000001173)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “stale_observation” (basis: ob-0000001173)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 2.15; 88% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000087, pred-0000000091, pred-0000000170, pred-0000000402, pred-0000000482, pred-0000000925, … +2 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000001173)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000004, exp-0000000700)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.run 5/8, workshop.ledger 3/8 (total-variation distance 0.14) (records: dec-0000000067, dec-0000000539, dec-0000000617, dec-0000001162)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000840)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000154, lu-0000000155, lu-0000000233, lu-0000000310, lu-0000000311, lu-0000000387, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.08929354052173237}, weight change {}, losses {'surprise': 1.1863159771125702} (records: lu-0000001172)
- [FACT] Mean absolute error of resolved predictions: 1.16 over the earlier half, 3.14 over the later half (records: pred-0000000087, pred-0000000091, pred-0000000170, pred-0000000482, pred-0000000925, pred-0000000933)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 12/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000156, mu-0000000234, mu-0000000312, mu-0000000388, mu-0000000468, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001174)
- [FACT] Record counts — decisions 15, experiments 2, resolved predictions 8, learning updates 25, meta updates 15, obstacles 4 (records: run directory)
