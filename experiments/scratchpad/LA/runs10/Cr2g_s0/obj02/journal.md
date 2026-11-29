# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001201)
- [FACT] Latest independently verified result: status pending, value 29 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001195)
- [FACT] Resources used: duration_s 648.465 of 2.592e+06; money 0 (no limit set); compute_s 152.147 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 9/15, workshop.ledger 3/15, workshop.inspect 3/15 (records: dec-0000000068, dec-0000001172)
- [FACT] operation “workshop.run” chosen 9 time(s) (records: dec-0000000068, dec-0000000149, dec-0000000382, dec-0000000462, dec-0000000541, dec-0000000620, … +3 more)
- [FACT] operation “workshop.ledger” chosen 3 time(s) (records: dec-0000000229, dec-0000000691, dec-0000000772)
- [FACT] operation “workshop.inspect” chosen 3 time(s) (records: dec-0000000305, dec-0000000921, dec-0000001096)

## 3. What succeeded
- [FACT] 13 executed action(s) finished with status ok: workshop.run 7/13, workshop.ledger 3/13, workshop.inspect 3/13 (records: ev-0000000071, ev-0000000152, ev-0000000232, ev-0000000308, ev-0000000385, ev-0000000465, … +7 more)
- [FACT] 10 delayed outcome(s) matured for “workshop.run” actions: total 34, mean 3.4, range 0–5 (0 measured by the verifier) (records: ev-0000000085, ev-0000000091, ev-0000000170, ev-0000000402, ev-0000000483, ev-0000000562, … +4 more)

## 4. What failed
- [FACT] 2 action(s) did not complete: failed/unknown 2/2 (records: ev-0000000624, ev-0000000853)
- [FACT] 2 obstacle record(s): informational 2/2 (records: ob-0000000700, ob-0000000930)
- [FACT] Obstacle on action acce5f5000037_a5f9bafa760f4e38: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000700)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5): “resource_limit” (basis: ob-0000000700)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.09090909090909091): “unknown” (basis: ob-0000000700)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “invalid_arguments” (basis: ob-0000000700)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “stale_observation” (basis: ob-0000000700)
- [FACT] Obstacle on action acce5f5000040_a5f9bafa760f4e38: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000930)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4782608695652174): “resource_limit” (basis: ob-0000000930)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.13043478260869565): “unknown” (basis: ob-0000000930)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “invalid_arguments” (basis: ob-0000000930)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “stale_observation” (basis: ob-0000000930)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 10 registered prediction(s) have been resolved; mean absolute error 2.62; 60% within one and 100% within two predictive standard deviations (n=10) (records: pred-0000000086, pred-0000000092, pred-0000000171, pred-0000000403, pred-0000000484, pred-0000000563, … +4 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.ledger 1/7, workshop.inspect 1/7; second half: workshop.run 4/8, workshop.ledger 2/8, workshop.inspect 2/8 (total-variation distance 0.21) (records: dec-0000000068, dec-0000000541, dec-0000000620, dec-0000001172)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000700, ob-0000000930)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 25 of 26 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 9/19, experiential 9/19, semantic_adapters 1/19 (records: lu-0000000155, lu-0000000156, lu-0000000235, lu-0000000236, lu-0000000311, lu-0000000388, … +19 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.10303987633716985}, weight change {}, losses {'surprise': 2.3721664354329723} (records: lu-0000001198)
- [FACT] Mean absolute error of resolved predictions: 2.18 over the earlier half, 3.06 over the later half (records: pred-0000000086, pred-0000000092, pred-0000000171, pred-0000000563, pred-0000000939, pred-0000001025)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 15 skipped (insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 4/15, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000157, mu-0000000237, mu-0000000312, mu-0000000389, mu-0000000470, … +10 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001200)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 10, learning updates 26, meta updates 16, obstacles 2 (records: run directory)
