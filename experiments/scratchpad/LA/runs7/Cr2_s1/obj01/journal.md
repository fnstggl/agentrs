# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-1-1-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 76 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001192)
- [FACT] Latest independently verified result: status pending, value 3 against target 76, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001187)
- [FACT] Resources used: duration_s 443.057 of 2.592e+06; money 0 (no limit set); compute_s 136.71 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 9/15, workshop.run 5/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001167)
- [FACT] operation “workshop.ledger” chosen 9 time(s) (records: dec-0000000066, dec-0000000153, dec-0000000543, dec-0000000623, dec-0000000859, dec-0000000935, … +3 more)
- [FACT] operation “workshop.run” chosen 5 time(s) (records: dec-0000000239, dec-0000000397, dec-0000000476, dec-0000000700, dec-0000000780)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000321)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.ledger 9/14, workshop.run 4/14, workshop.inspect 1/14 (records: ev-0000000069, ev-0000000156, ev-0000000242, ev-0000000324, ev-0000000400, ev-0000000547, … +8 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000086, ev-0000000169)
- [FACT] 5 delayed outcome(s) matured for “workshop.run” actions: total 5, mean 1, range 0–2 (0 measured by the verifier) (records: ev-0000000260, ev-0000000262, ev-0000000418, ev-0000000721, ev-0000000801)

## 4. What failed
- [FACT] 1 action(s) did not complete: denied/resource_limit 1/1 (records: ev-0000000478)
- [FACT] 1 obstacle record(s): resource 1/1 (records: ob-0000000552)
- [FACT] Obstacle on action a44f987000020_8ef8f995b822b289: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 83 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000552)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3333333333333333): “resource_limit” (basis: ob-0000000552)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “invalid_arguments” (basis: ob-0000000552)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “stale_observation” (basis: ob-0000000552)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “visual_grounding” (basis: ob-0000000552)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 1.07; 100% within one and 100% within two predictive standard deviations (n=7) (records: pred-0000000087, pred-0000000170, pred-0000000261, pred-0000000263, pred-0000000419, pred-0000000722, … +1 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.ledger 6/8, workshop.run 2/8 (total-variation distance 0.32) (records: dec-0000000066, dec-0000000543, dec-0000000623, dec-0000001167)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.32 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000543, dec-0000000623, dec-0000001167)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000552)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/16, experiential 8/16 (records: lu-0000000073, lu-0000000159, lu-0000000245, lu-0000000246, lu-0000000327, lu-0000000403, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.0051301047118798605}, weight change {}, losses {'surprise': 0.20471045603522692} (records: lu-0000001190)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 4/14, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 3/14, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 3/14, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000160, mu-0000000247, mu-0000000328, mu-0000000405, mu-0000000484, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001191)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 7, learning updates 25, meta updates 15, obstacles 1 (records: run directory)
