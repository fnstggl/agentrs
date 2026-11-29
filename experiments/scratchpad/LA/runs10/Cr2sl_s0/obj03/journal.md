# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001203)
- [FACT] Latest independently verified result: status pending, value 15 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001198)
- [FACT] Resources used: duration_s 507.266 of 2.592e+06; money 0 (no limit set); compute_s 150.776 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 7/15, workshop.run 7/15, workshop.inspect 1/15 (records: dec-0000000067, dec-0000001177)
- [FACT] operation “workshop.ledger” chosen 7 time(s) (records: dec-0000000067, dec-0000000537, dec-0000000713, dec-0000000949, dec-0000001025, dec-0000001102, … +1 more)
- [FACT] operation “workshop.run” chosen 7 time(s) (records: dec-0000000156, dec-0000000237, dec-0000000392, dec-0000000463, dec-0000000618, dec-0000000791, … +1 more)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000315)

## 3. What succeeded
- [FACT] 13 executed action(s) finished with status ok: workshop.ledger 7/13, workshop.run 5/13, workshop.inspect 1/13 (records: ev-0000000070, ev-0000000159, ev-0000000240, ev-0000000318, ev-0000000541, ev-0000000621, … +7 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000086)
- [FACT] 8 delayed outcome(s) matured for “workshop.run” actions: total 19, mean 2.38, range 0–5 (0 measured by the verifier) (records: ev-0000000170, ev-0000000178, ev-0000000258, ev-0000000633, ev-0000000641, ev-0000000655, … +2 more)

## 4. What failed
- [FACT] 2 action(s) did not complete: failed/unknown 2/2 (records: ev-0000000396, ev-0000000468)
- [FACT] 2 obstacle record(s): informational 2/2 (records: ob-0000000473, ob-0000000547)
- [FACT] Obstacle on action acce5f5000049_cf0825b160b2542e: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status failed (unknown)” (records: ob-0000000473)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.56): “resource_limit” (basis: ob-0000000473)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08): “unknown” (basis: ob-0000000473)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “invalid_arguments” (basis: ob-0000000473)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “stale_observation” (basis: ob-0000000473)
- [FACT] Obstacle on action acce5f5000050_cf0825b160b2542e: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000547)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5384615384615384): “resource_limit” (basis: ob-0000000547)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.11538461538461539): “unknown” (basis: ob-0000000547)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “invalid_arguments” (basis: ob-0000000547)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “stale_observation” (basis: ob-0000000547)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 2.67; 67% within one and 100% within two predictive standard deviations (n=9) (records: pred-0000000087, pred-0000000171, pred-0000000179, pred-0000000259, pred-0000000634, pred-0000000642, … +3 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 5/8, workshop.run 3/8 (total-variation distance 0.34) (records: dec-0000000067, dec-0000000537, dec-0000000618, dec-0000001177)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.34 ≥ 0.25); the records do not say why (basis: dec-0000000067, dec-0000000537, dec-0000000618, dec-0000001177)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000547)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/16, experiential 8/16 (records: lu-0000000162, lu-0000000243, lu-0000000244, lu-0000000321, lu-0000000322, lu-0000000399, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.0074243349186476}, weight change {}, losses {'surprise': 0.2275721076678821} (records: lu-0000001201)
- [FACT] Mean absolute error of resolved predictions: 1.76 over the earlier half, 3.4 over the later half (records: pred-0000000087, pred-0000000171, pred-0000000179, pred-0000000634, pred-0000000642, pred-0000000656)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 5/15, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 4/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000163, mu-0000000245, mu-0000000323, mu-0000000400, mu-0000000474, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001202)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 9, learning updates 24, meta updates 15, obstacles 2 (records: run directory)
