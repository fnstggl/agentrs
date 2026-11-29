# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001176)
- [FACT] Latest independently verified result: status pending, value 33 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001170)
- [FACT] Resources used: duration_s 617.335 of 2.592e+06; money 0 (no limit set); compute_s 155.859 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 10/15, workshop.ledger 4/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001143)
- [FACT] operation “workshop.run” chosen 10 time(s) (records: dec-0000000240, dec-0000000321, dec-0000000399, dec-0000000478, dec-0000000633, dec-0000000712, … +4 more)
- [FACT] operation “workshop.ledger” chosen 4 time(s) (records: dec-0000000066, dec-0000000154, dec-0000000855, dec-0000000935)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000555)

## 3. What succeeded
- [FACT] 12 executed action(s) finished with status ok: workshop.run 7/12, workshop.ledger 4/12, workshop.inspect 1/12 (records: ev-0000000069, ev-0000000157, ev-0000000243, ev-0000000324, ev-0000000402, ev-0000000481, … +6 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000086, ev-0000000170)
- [FACT] 8 delayed outcome(s) matured for “workshop.run” actions: total 37, mean 4.62, range 0–11 (0 measured by the verifier) (records: ev-0000000260, ev-0000000262, ev-0000000342, ev-0000000420, ev-0000000498, ev-0000000653, … +2 more)

## 4. What failed
- [FACT] 3 action(s) did not complete: denied/resource_limit 3/3 (records: ev-0000000792, ev-0000001015, ev-0000001081)
- [FACT] 3 obstacle record(s): resource 3/3 (records: ob-0000000865, ob-0000001086, ob-0000001154)
- [FACT] Obstacle on action acce5f5000024_41b5e2abc50ae231: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 83 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000865)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3333333333333333): “resource_limit” (basis: ob-0000000865)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “invalid_arguments” (basis: ob-0000000865)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “stale_observation” (basis: ob-0000000865)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “visual_grounding” (basis: ob-0000000865)
- [FACT] Obstacle on action acce5f5000027_41b5e2abc50ae231: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 46 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000001086)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.375): “resource_limit” (basis: ob-0000001086)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “invalid_arguments” (basis: ob-0000001086)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “stale_observation” (basis: ob-0000001086)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “visual_grounding” (basis: ob-0000001086)
- [FACT] Obstacle on action acce5f5000028_41b5e2abc50ae231: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 37 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000001154)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4117647058823529): “resource_limit” (basis: ob-0000001154)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “invalid_arguments” (basis: ob-0000001154)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “stale_observation” (basis: ob-0000001154)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “visual_grounding” (basis: ob-0000001154)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 10 registered prediction(s) have been resolved; mean absolute error 2.62; 60% within one and 80% within two predictive standard deviations (n=10) (records: pred-0000000087, pred-0000000171, pred-0000000261, pred-0000000263, pred-0000000343, pred-0000000421, … +4 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.run 6/8, workshop.ledger 2/8 (total-variation distance 0.18) (records: dec-0000000066, dec-0000000555, dec-0000000633, dec-0000001143)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000865)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/16, experiential 8/16 (records: lu-0000000073, lu-0000000160, lu-0000000246, lu-0000000327, lu-0000000328, lu-0000000405, … +17 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.4467231927051961}, weight change {}, losses {'surprise': 3.2243528525588614} (records: lu-0000001173)
- [FACT] Mean absolute error of resolved predictions: 1.88 over the earlier half, 3.36 over the later half (records: pred-0000000087, pred-0000000171, pred-0000000261, pred-0000000421, pred-0000000499, pred-0000000654)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 16 skipped (insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 6/16, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 3/16, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/16, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/16, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/16, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/16); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000161, mu-0000000247, mu-0000000329, mu-0000000407, mu-0000000485, … +10 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001175)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 10, learning updates 25, meta updates 16, obstacles 3 (records: run directory)
