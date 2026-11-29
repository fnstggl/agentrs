# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001144)
- [FACT] Latest independently verified result: status pending, value 3 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001139)
- [FACT] Resources used: duration_s 331.266 of 2.592e+06; money 0 (no limit set); compute_s 154.857 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 7/15, workshop.run 7/15, workshop.inspect 1/15 (records: dec-0000000067, dec-0000001119)
- [FACT] operation “workshop.ledger” chosen 7 time(s) (records: dec-0000000067, dec-0000000582, dec-0000000727, dec-0000000887, dec-0000000966, dec-0000001043, … +1 more)
- [FACT] operation “workshop.run” chosen 7 time(s) (records: dec-0000000157, dec-0000000315, dec-0000000380, dec-0000000447, dec-0000000515, dec-0000000662, … +1 more)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000238)

## 3. What succeeded
- [FACT] 10 executed action(s) finished with status ok: workshop.ledger 7/10, workshop.run 2/10, workshop.inspect 1/10 (records: ev-0000000070, ev-0000000160, ev-0000000241, ev-0000000586, ev-0000000731, ev-0000000811, … +4 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000085)
- [FACT] 3 delayed outcome(s) matured for “workshop.run” actions: total 6, mean 2, range 0–3 (0 measured by the verifier) (records: ev-0000000174, ev-0000000180, ev-0000000828)

## 4. What failed
- [FACT] 5 action(s) did not complete: denied/resource_limit 5/5 (records: ev-0000000317, ev-0000000383, ev-0000000450, ev-0000000518, ev-0000000664)
- [FACT] 5 obstacle record(s): resource 5/5 (records: ob-0000000388, ob-0000000456, ob-0000000523, ob-0000000592, ob-0000000737)
- [FACT] Obstacle on action acce5f5000033_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 57 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000388)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.21428571428571427): “resource_limit” (basis: ob-0000000388)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.14285714285714285): “unknown” (basis: ob-0000000388)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “invalid_arguments” (basis: ob-0000000388)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000000388)
- [FACT] Obstacle on action acce5f5000034_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 49 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000456)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.26666666666666666): “resource_limit” (basis: ob-0000000456)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.13333333333333333): “unknown” (basis: ob-0000000456)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “invalid_arguments” (basis: ob-0000000456)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “stale_observation” (basis: ob-0000000456)
- [FACT] Obstacle on action acce5f5000035_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 40 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000523)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3125): “resource_limit” (basis: ob-0000000523)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.125): “unknown” (basis: ob-0000000523)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “invalid_arguments” (basis: ob-0000000523)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “stale_observation” (basis: ob-0000000523)
- [FACT] Obstacle on action acce5f5000036_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 30 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000592)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.35294117647058826): “resource_limit” (basis: ob-0000000592)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.11764705882352941): “unknown” (basis: ob-0000000592)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “invalid_arguments” (basis: ob-0000000592)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “stale_observation” (basis: ob-0000000592)
- [FACT] Obstacle on action acce5f5000038_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 6 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000737)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3888888888888889): “resource_limit” (basis: ob-0000000737)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.1111111111111111): “unknown” (basis: ob-0000000737)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “invalid_arguments” (basis: ob-0000000737)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “stale_observation” (basis: ob-0000000737)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 4 registered prediction(s) have been resolved; mean absolute error 2.24; 25% within one and 50% within two predictive standard deviations (n=4) (records: pred-0000000086, pred-0000000175, pred-0000000181, pred-0000000829)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.ledger 1/7, workshop.inspect 1/7; second half: workshop.ledger 6/8, workshop.run 2/8 (total-variation distance 0.61) (records: dec-0000000067, dec-0000000515, dec-0000000582, dec-0000001119)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.61 ≥ 0.25); the records do not say why (basis: dec-0000000067, dec-0000000515, dec-0000000582, dec-0000001119)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000592, ob-0000000737)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/16, heads 8/16 (records: lu-0000000074, lu-0000000163, lu-0000000164, lu-0000000244, lu-0000000320, lu-0000000321, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.01477267298422794}, weight change {}, losses {'surprise': 0.4455233411780496} (records: lu-0000001142)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 9/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/15); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000165, mu-0000000245, mu-0000000323, mu-0000000389, mu-0000000458, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001143)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 4, learning updates 25, meta updates 15, obstacles 5 (records: run directory)
