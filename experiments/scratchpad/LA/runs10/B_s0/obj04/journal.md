# CAM Live research journal — run obj04

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-4` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001218)
- [FACT] Latest independently verified result: status pending, value 9 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001213)
- [FACT] Resources used: duration_s 468.11 of 2.592e+06; money 0 (no limit set); compute_s 161.666 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 9/15, workshop.run 5/15, workshop.inspect 1/15 (records: dec-0000000067, dec-0000001192)
- [FACT] operation “workshop.ledger” chosen 9 time(s) (records: dec-0000000067, dec-0000000155, dec-0000000562, dec-0000000721, dec-0000000883, dec-0000000961, … +3 more)
- [FACT] operation “workshop.run” chosen 5 time(s) (records: dec-0000000241, dec-0000000400, dec-0000000472, dec-0000000639, dec-0000000798)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000321)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000004, exp-0000000829)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.ledger 9/14, workshop.run 4/14, workshop.inspect 1/14 (records: ev-0000000070, ev-0000000158, ev-0000000244, ev-0000000324, ev-0000000476, ev-0000000565, … +8 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000087, ev-0000000175)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 13, mean 2.17, range 0–4 (0 measured by the verifier) (records: ev-0000000261, ev-0000000263, ev-0000000489, ev-0000000503, ev-0000000661, ev-0000000824)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/unknown 1/1 (records: ev-0000000404)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000000481)
- [FACT] Obstacle on action acce5f5000064_ceb181b02860b703: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status ok” (records: ob-0000000481)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4166666666666667): “resource_limit” (basis: ob-0000000481)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.20833333333333334): “unknown” (basis: ob-0000000481)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “invalid_arguments” (basis: ob-0000000481)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “stale_observation” (basis: ob-0000000481)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 2.01; 75% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000088, pred-0000000176, pred-0000000262, pred-0000000264, pred-0000000490, pred-0000000504, … +2 more)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000004, exp-0000000829)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.ledger 6/8, workshop.run 2/8 (total-variation distance 0.32) (records: dec-0000000067, dec-0000000562, dec-0000000639, dec-0000001192)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.32 ≥ 0.25); the records do not say why (basis: dec-0000000067, dec-0000000562, dec-0000000639, dec-0000001192)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/16, heads 8/16 (records: lu-0000000074, lu-0000000161, lu-0000000247, lu-0000000327, lu-0000000328, lu-0000000329, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.0050739923159400305}, weight change {}, losses {'surprise': 0.19006504580967712} (records: lu-0000001216)
- [FACT] Mean absolute error of resolved predictions: 2.14 over the earlier half, 1.88 over the later half (records: pred-0000000088, pred-0000000176, pred-0000000262, pred-0000000490, pred-0000000504, pred-0000000662)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000074, lu-0000000161, lu-0000000247, lu-0000000327, pred-0000000490, pred-0000000504)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 4/15, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000162, mu-0000000248, mu-0000000330, mu-0000000408, mu-0000000482, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001217)
- [FACT] Record counts — decisions 15, experiments 2, resolved predictions 8, learning updates 24, meta updates 15, obstacles 1 (records: run directory)
