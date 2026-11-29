# CAM Live research journal — run obj05

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-5` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001189)
- [FACT] Latest independently verified result: status pending, value 31 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001183)
- [FACT] Resources used: duration_s 591.874 of 2.592e+06; money 0 (no limit set); compute_s 175.456 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 7/15, workshop.ledger 7/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001160)
- [FACT] operation “workshop.run” chosen 7 time(s) (records: dec-0000000066, dec-0000000302, dec-0000000381, dec-0000000460, dec-0000000539, dec-0000000769, … +1 more)
- [FACT] operation “workshop.ledger” chosen 7 time(s) (records: dec-0000000148, dec-0000000614, dec-0000000692, dec-0000000854, dec-0000000931, dec-0000001007, … +1 more)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000226)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.ledger 7/14, workshop.run 6/14, workshop.inspect 1/14 (records: ev-0000000069, ev-0000000151, ev-0000000229, ev-0000000305, ev-0000000384, ev-0000000463, … +8 more)
- [FACT] 8 delayed outcome(s) matured for “workshop.run” actions: total 34, mean 4.25, range 0–11 (0 measured by the verifier) (records: ev-0000000087, ev-0000000091, ev-0000000323, ev-0000000402, ev-0000000480, ev-0000000783, … +2 more)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/unknown 1/1 (records: ev-0000000543)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000000623)
- [FACT] Obstacle on action acce5f5000081_868fe2e7ca6af04a: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000623)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.39285714285714285): “unknown” (basis: ob-0000000623)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2857142857142857): “resource_limit” (basis: ob-0000000623)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03571428571428571): “invalid_arguments” (basis: ob-0000000623)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03571428571428571): “stale_observation” (basis: ob-0000000623)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 3.39; 62% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000088, pred-0000000092, pred-0000000324, pred-0000000403, pred-0000000481, pred-0000000784, … +2 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.ledger 1/7, workshop.inspect 1/7; second half: workshop.ledger 6/8, workshop.run 2/8 (total-variation distance 0.61) (records: dec-0000000066, dec-0000000539, dec-0000000614, dec-0000001160)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.61 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000539, dec-0000000614, dec-0000001160)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000623)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 26 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 9/18, heads 9/18 (records: lu-0000000073, lu-0000000074, lu-0000000154, lu-0000000232, lu-0000000308, lu-0000000309, … +18 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.17353820676218037}, weight change {}, losses {'surprise': 2.0113060775954423} (records: lu-0000001186)
- [FACT] Mean absolute error of resolved predictions: 3.15 over the earlier half, 3.62 over the later half (records: pred-0000000088, pred-0000000092, pred-0000000324, pred-0000000481, pred-0000000784, pred-0000000798)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 15 skipped (insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000155, mu-0000000233, mu-0000000310, mu-0000000389, mu-0000000467, … +10 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001188)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 8, learning updates 26, meta updates 16, obstacles 1 (records: run directory)
