# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001142)
- [FACT] Latest independently verified result: status pending, value 6 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001137)
- [FACT] Resources used: duration_s 263.501 of 2.592e+06; money 0 (no limit set); compute_s 142.225 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: dec-0000000067, dec-0000001117)
- [FACT] operation “workshop.ledger” chosen 8 time(s) (records: dec-0000000067, dec-0000000582, dec-0000000728, dec-0000000808, dec-0000000885, dec-0000000962, … +2 more)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000156, dec-0000000315, dec-0000000378, dec-0000000447, dec-0000000515, dec-0000000661)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000238)

## 3. What succeeded
- [FACT] 10 executed action(s) finished with status ok: workshop.ledger 8/10, workshop.run 1/10, workshop.inspect 1/10 (records: ev-0000000070, ev-0000000159, ev-0000000241, ev-0000000586, ev-0000000732, ev-0000000811, … +4 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000086)
- [FACT] 2 delayed outcome(s) matured for “workshop.run” actions: total 12, mean 6, range 6–6 (0 measured by the verifier) (records: ev-0000000172, ev-0000000180)

## 4. What failed
- [FACT] 5 action(s) did not complete: denied/resource_limit 5/5 (records: ev-0000000317, ev-0000000381, ev-0000000450, ev-0000000518, ev-0000000663)
- [FACT] 5 obstacle record(s): resource 5/5 (records: ob-0000000387, ob-0000000456, ob-0000000523, ob-0000000591, ob-0000000738)
- [FACT] Obstacle on action acce5f5000033_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 55 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000387)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4117647058823529): “resource_limit” (basis: ob-0000000387)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “invalid_arguments” (basis: ob-0000000387)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “stale_observation” (basis: ob-0000000387)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “visual_grounding” (basis: ob-0000000387)
- [FACT] Obstacle on action acce5f5000034_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 48 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000456)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4444444444444444): “resource_limit” (basis: ob-0000000456)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “invalid_arguments” (basis: ob-0000000456)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “stale_observation” (basis: ob-0000000456)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “visual_grounding” (basis: ob-0000000456)
- [FACT] Obstacle on action acce5f5000035_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 40 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000523)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.47368421052631576): “resource_limit” (basis: ob-0000000523)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “invalid_arguments” (basis: ob-0000000523)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “stale_observation” (basis: ob-0000000523)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “visual_grounding” (basis: ob-0000000523)
- [FACT] Obstacle on action acce5f5000036_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 32 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000591)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5): “resource_limit” (basis: ob-0000000591)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “invalid_arguments” (basis: ob-0000000591)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “stale_observation” (basis: ob-0000000591)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “visual_grounding” (basis: ob-0000000591)
- [FACT] Obstacle on action acce5f5000038_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 13 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000738)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5238095238095238): “resource_limit” (basis: ob-0000000738)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “invalid_arguments” (basis: ob-0000000738)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “stale_observation” (basis: ob-0000000738)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “visual_grounding” (basis: ob-0000000738)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 3 registered prediction(s) have been resolved; mean absolute error 3.91; 33% within one and 33% within two predictive standard deviations (n=3) (records: pred-0000000087, pred-0000000173, pred-0000000181)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.ledger 1/7, workshop.inspect 1/7; second half: workshop.ledger 7/8, workshop.run 1/8 (total-variation distance 0.73) (records: dec-0000000067, dec-0000000515, dec-0000000582, dec-0000001117)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.73 ≥ 0.25); the records do not say why (basis: dec-0000000067, dec-0000000515, dec-0000000582, dec-0000001117)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000591, ob-0000000738)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/17, heads 8/17, semantic_adapters 1/17 (records: lu-0000000162, lu-0000000163, lu-0000000164, lu-0000000244, lu-0000000320, lu-0000000385, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.015635942252821916}, weight change {}, losses {'surprise': 0.45522040524231716} (records: lu-0000001140)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 13/15, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 2/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000165, mu-0000000245, mu-0000000321, mu-0000000389, mu-0000000458, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001141)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 3, learning updates 25, meta updates 15, obstacles 5 (records: run directory)
