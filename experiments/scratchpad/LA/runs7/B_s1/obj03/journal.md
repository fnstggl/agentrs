# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-1-1-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 76 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001185)
- [FACT] Latest independently verified result: status pending, value 2 against target 76, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001180)
- [FACT] Resources used: duration_s 306.004 of 2.592e+06; money 0 (no limit set); compute_s 149.64 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 7/15, workshop.run 5/15, workshop.inspect 3/15 (records: dec-0000000066, dec-0000001159)
- [FACT] operation “workshop.ledger” chosen 7 time(s) (records: dec-0000000066, dec-0000000153, dec-0000000239, dec-0000000326, dec-0000000497, dec-0000000873, … +1 more)
- [FACT] operation “workshop.run” chosen 5 time(s) (records: dec-0000000583, dec-0000000665, dec-0000000727, dec-0000000951, dec-0000001014)
- [FACT] operation “workshop.inspect” chosen 3 time(s) (records: dec-0000000413, dec-0000000792, dec-0000001079)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: workshop.ledger 7/11, workshop.inspect 3/11, workshop.run 1/11 (records: ev-0000000069, ev-0000000156, ev-0000000242, ev-0000000329, ev-0000000416, ev-0000000500, … +5 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000427)
- [FACT] 5 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000084, ev-0000000169, ev-0000000260, ev-0000000341, ev-0000000515)
- [FACT] 2 delayed outcome(s) matured for “workshop.run” actions: total 4, mean 2, range 2–2 (0 measured by the verifier) (records: ev-0000000603, ev-0000000607)

## 4. What failed
- [FACT] 4 action(s) did not complete: denied/resource_limit 4/4 (records: ev-0000000667, ev-0000000730, ev-0000000953, ev-0000001017)
- [FACT] 4 obstacle record(s): resource 4/4 (records: ob-0000000735, ob-0000000802, ob-0000001022, ob-0000001089)
- [FACT] Obstacle on action a44f987000052_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 80 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000735)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5): “resource_limit” (basis: ob-0000000735)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “invalid_arguments” (basis: ob-0000000735)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “stale_observation” (basis: ob-0000000735)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “visual_grounding” (basis: ob-0000000735)
- [FACT] Obstacle on action a44f987000053_55669b1f184ce9f7: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 71 s”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000802)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5238095238095238): “resource_limit” (basis: ob-0000000802)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “invalid_arguments” (basis: ob-0000000802)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “stale_observation” (basis: ob-0000000802)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “visual_grounding” (basis: ob-0000000802)
- [FACT] Obstacle on action a44f987000056_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 18 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000001022)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5454545454545454): “resource_limit” (basis: ob-0000001022)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “invalid_arguments” (basis: ob-0000001022)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “stale_observation” (basis: ob-0000001022)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “visual_grounding” (basis: ob-0000001022)
- [FACT] Obstacle on action a44f987000057_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 9 s”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000001089)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5652173913043478): “resource_limit” (basis: ob-0000001089)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “invalid_arguments” (basis: ob-0000001089)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “stale_observation” (basis: ob-0000001089)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “visual_grounding” (basis: ob-0000001089)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 0.919; 75% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000085, pred-0000000170, pred-0000000261, pred-0000000342, pred-0000000428, pred-0000000516, … +2 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 5/7, workshop.inspect 1/7, workshop.run 1/7; second half: workshop.run 4/8, workshop.inspect 2/8, workshop.ledger 2/8 (total-variation distance 0.46) (records: dec-0000000066, dec-0000000583, dec-0000000665, dec-0000001159)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.46 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000583, dec-0000000665, dec-0000001159)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000802, ob-0000001089)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 9/18, heads 9/18 (records: lu-0000000073, lu-0000000159, lu-0000000245, lu-0000000246, lu-0000000332, lu-0000000333, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.009995396538942034}, weight change {}, losses {'surprise': 0.27027397973612016} (records: lu-0000001183)
- [FACT] Mean absolute error of resolved predictions: 0.895 over the earlier half, 0.942 over the later half (records: pred-0000000085, pred-0000000170, pred-0000000261, pred-0000000428, pred-0000000516, pred-0000000604)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 8/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 7/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000160, mu-0000000247, mu-0000000334, mu-0000000420, mu-0000000504, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001184)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 8, learning updates 25, meta updates 15, obstacles 4 (records: run directory)
