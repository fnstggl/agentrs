# CAM Live research journal — run obj05

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-5` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001215)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001210)
- [FACT] Resources used: duration_s 1079.01 of 2.592e+06; money 0 (no limit set); compute_s 186.558 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 7/15, workshop.run 5/15, workshop.inspect 3/15 (records: dec-0000000067, dec-0000001190)
- [FACT] operation “workshop.ledger” chosen 7 time(s) (records: dec-0000000067, dec-0000000155, dec-0000000707, dec-0000000787, dec-0000000864, dec-0000000949, … +1 more)
- [FACT] operation “workshop.run” chosen 5 time(s) (records: dec-0000000240, dec-0000000321, dec-0000000473, dec-0000000559, dec-0000000632)
- [FACT] operation “workshop.inspect” chosen 3 time(s) (records: dec-0000000394, dec-0000001035, dec-0000001114)

## 3. What succeeded
- [FACT] 12 executed action(s) finished with status ok: workshop.ledger 7/12, workshop.inspect 3/12, workshop.run 2/12 (records: ev-0000000070, ev-0000000158, ev-0000000243, ev-0000000398, ev-0000000476, ev-0000000711, … +6 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000085, ev-0000000171)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 7, mean 1.17, range 0–3 (0 measured by the verifier) (records: ev-0000000258, ev-0000000262, ev-0000000487, ev-0000000501, ev-0000000885, ev-0000000966)

## 4. What failed
- [FACT] 3 action(s) did not complete: failed/unknown 3/3 (records: ev-0000000325, ev-0000000563, ev-0000000637)
- [FACT] 3 obstacle record(s): informational 3/3 (records: ob-0000000404, ob-0000000642, ob-0000000717)
- [FACT] Obstacle on action acce5f5000078_8ef8f995b822b289: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000404)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.52): “resource_limit” (basis: ob-0000000404)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.12): “unknown” (basis: ob-0000000404)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “invalid_arguments” (basis: ob-0000000404)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “stale_observation” (basis: ob-0000000404)
- [FACT] Obstacle on action acce5f5000081_c9650b7cc2488d7d: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status failed (unknown)” (records: ob-0000000642)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5): “resource_limit” (basis: ob-0000000642)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15384615384615385): “unknown” (basis: ob-0000000642)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “invalid_arguments” (basis: ob-0000000642)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “stale_observation” (basis: ob-0000000642)
- [FACT] Obstacle on action acce5f5000082_cf0825b160b2542e: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000717)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.48148148148148145): “resource_limit” (basis: ob-0000000717)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.18518518518518517): “unknown” (basis: ob-0000000717)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “invalid_arguments” (basis: ob-0000000717)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “stale_observation” (basis: ob-0000000717)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 1.44; 62% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000086, pred-0000000172, pred-0000000259, pred-0000000263, pred-0000000488, pred-0000000502, … +2 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 5/8, workshop.inspect 2/8, workshop.run 1/8 (total-variation distance 0.45) (records: dec-0000000067, dec-0000000559, dec-0000000632, dec-0000001190)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.45 ≥ 0.25); the records do not say why (basis: dec-0000000067, dec-0000000559, dec-0000000632, dec-0000001190)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000404, ob-0000000717)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000074, lu-0000000161, lu-0000000246, lu-0000000328, lu-0000000329, lu-0000000402, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.004893185879697254}, weight change {}, losses {'surprise': 0.1913137605645091} (records: lu-0000001213)
- [FACT] Mean absolute error of resolved predictions: 1.15 over the earlier half, 1.73 over the later half (records: pred-0000000086, pred-0000000172, pred-0000000259, pred-0000000488, pred-0000000502, pred-0000000886)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 15/15); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000162, mu-0000000247, mu-0000000331, mu-0000000405, mu-0000000480, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000001214)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 8, learning updates 25, meta updates 15, obstacles 3 (records: run directory)
