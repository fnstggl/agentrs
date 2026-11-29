# CAM Live research journal — run obj05

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-5` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001173)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001167)
- [FACT] Resources used: duration_s 1788.4 of 2.592e+06; money 0 (no limit set); compute_s 187.317 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001138)
- [FACT] operation “workshop.ledger” chosen 8 time(s) (records: dec-0000000066, dec-0000000519, dec-0000000682, dec-0000000761, dec-0000000836, dec-0000000912, … +2 more)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000243, dec-0000000323, dec-0000000385, dec-0000000454, dec-0000000597, dec-0000001138)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000154)
- [FACT] 4 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000004, exp-0000000400, exp-0000000628, exp-0000001169)

## 3. What succeeded
- [FACT] 12 executed action(s) finished with status ok: workshop.ledger 8/12, workshop.run 3/12, workshop.inspect 1/12 (records: ev-0000000069, ev-0000000157, ev-0000000246, ev-0000000523, ev-0000000600, ev-0000000685, … +6 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000174)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000084)
- [FACT] 4 delayed outcome(s) matured for “workshop.run” actions: total 11, mean 2.75, range 0–5 (0 measured by the verifier) (records: ev-0000000263, ev-0000000265, ev-0000000623, ev-0000001164)

## 4. What failed
- [FACT] 3 action(s) did not complete: denied/resource_limit 3/3 (records: ev-0000000325, ev-0000000388, ev-0000000457)
- [FACT] 3 obstacle record(s): resource 3/3 (records: ob-0000000395, ob-0000000462, ob-0000000528)
- [FACT] Obstacle on action acce5f5000078_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 82 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000395)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.36363636363636365): “resource_limit” (basis: ob-0000000395)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.22727272727272727): “unknown” (basis: ob-0000000395)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “invalid_arguments” (basis: ob-0000000395)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “stale_observation” (basis: ob-0000000395)
- [FACT] Obstacle on action acce5f5000079_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 72 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000462)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.391304347826087): “resource_limit” (basis: ob-0000000462)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.21739130434782608): “unknown” (basis: ob-0000000462)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “invalid_arguments” (basis: ob-0000000462)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “stale_observation” (basis: ob-0000000462)
- [FACT] Obstacle on action acce5f5000080_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 60 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000528)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4166666666666667): “resource_limit” (basis: ob-0000000528)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.20833333333333334): “unknown” (basis: ob-0000000528)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “invalid_arguments” (basis: ob-0000000528)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “stale_observation” (basis: ob-0000000528)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 6 registered prediction(s) have been resolved; mean absolute error 2.77; 50% within one and 67% within two predictive standard deviations (n=6) (records: pred-0000000085, pred-0000000175, pred-0000000264, pred-0000000266, pred-0000000624, pred-0000001165)
- [FACT] 4 experiment(s) have no assessment by the learner yet (records: exp-0000000004, exp-0000000400, exp-0000000628, exp-0000001169)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 6/8, workshop.run 2/8 (total-variation distance 0.46) (records: dec-0000000066, dec-0000000519, dec-0000000597, dec-0000001138)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.46 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000519, dec-0000000597, dec-0000001138)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000528)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000073, lu-0000000160, lu-0000000161, lu-0000000249, lu-0000000328, lu-0000000392, … +18 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.3830125814206711}, weight change {}, losses {'surprise': 2.70403742658141} (records: lu-0000001171)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 15/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000162, mu-0000000250, mu-0000000329, mu-0000000397, mu-0000000463, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000001172)
- [FACT] Record counts — decisions 15, experiments 4, resolved predictions 6, learning updates 25, meta updates 15, obstacles 3 (records: run directory)
