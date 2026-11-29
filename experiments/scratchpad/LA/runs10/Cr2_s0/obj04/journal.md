# CAM Live research journal — run obj04

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-4` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001198)
- [FACT] Latest independently verified result: status pending, value 12 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001192)
- [FACT] Resources used: duration_s 565.762 of 2.592e+06; money 0 (no limit set); compute_s 194.176 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 7/15, workshop.ledger 6/15, workshop.inspect 2/15 (records: dec-0000000066, dec-0000001166)
- [FACT] operation “workshop.run” chosen 7 time(s) (records: dec-0000000240, dec-0000000320, dec-0000000394, dec-0000000485, dec-0000001023, dec-0000001101, … +1 more)
- [FACT] operation “workshop.ledger” chosen 6 time(s) (records: dec-0000000066, dec-0000000153, dec-0000000640, dec-0000000716, dec-0000000870, dec-0000000946)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000562, dec-0000000792)

## 3. What succeeded
- [FACT] 13 executed action(s) finished with status ok: workshop.ledger 6/13, workshop.run 5/13, workshop.inspect 2/13 (records: ev-0000000069, ev-0000000156, ev-0000000243, ev-0000000398, ev-0000000488, ev-0000000565, … +7 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000087, ev-0000000172)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 14, mean 2, range 0–5 (0 measured by the verifier) (records: ev-0000000260, ev-0000000262, ev-0000000412, ev-0000000426, ev-0000000505, ev-0000001043, … +1 more)

## 4. What failed
- [FACT] 2 action(s) did not complete: failed/unknown 1/2, denied/resource_limit 1/2 (records: ev-0000000324, ev-0000001103)
- [FACT] 2 obstacle record(s): informational 1/2, resource 1/2 (records: ob-0000000404, ob-0000001176)
- [FACT] Obstacle on action acce5f5000063_8ef8f995b822b289: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status ok” (records: ob-0000000404)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.43478260869565216): “resource_limit” (basis: ob-0000000404)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.17391304347826086): “unknown” (basis: ob-0000000404)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “invalid_arguments” (basis: ob-0000000404)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “stale_observation” (basis: ob-0000000404)
- [FACT] Obstacle on action acce5f5000073_66e69602f289a9a0: “workshop.run: resource: rate limit: station S5 accepts one run per 150 s; retry in 79 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000001176)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4583333333333333): “resource_limit” (basis: ob-0000001176)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “unknown” (basis: ob-0000001176)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “invalid_arguments” (basis: ob-0000001176)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “stale_observation” (basis: ob-0000001176)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 1.31; 100% within one and 100% within two predictive standard deviations (n=9) (records: pred-0000000088, pred-0000000173, pred-0000000261, pred-0000000263, pred-0000000413, pred-0000000427, … +3 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 4/8, workshop.run 3/8, workshop.inspect 1/8 (total-variation distance 0.21) (records: dec-0000000066, dec-0000000562, dec-0000000640, dec-0000001166)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/16, heads 8/16 (records: lu-0000000159, lu-0000000160, lu-0000000246, lu-0000000327, lu-0000000328, lu-0000000402, … +17 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.05003441033277619}, weight change {}, losses {'surprise': 1.8114728495180188} (records: lu-0000001195)
- [FACT] Mean absolute error of resolved predictions: 0.732 over the earlier half, 1.77 over the later half (records: pred-0000000088, pred-0000000173, pred-0000000261, pred-0000000413, pred-0000000427, pred-0000000506)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 15 skipped (insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 6/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000161, mu-0000000247, mu-0000000330, mu-0000000405, mu-0000000492, … +10 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001197)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 9, learning updates 24, meta updates 16, obstacles 2 (records: run directory)
