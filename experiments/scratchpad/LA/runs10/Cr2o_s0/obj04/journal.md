# CAM Live research journal — run obj04

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-4` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001218)
- [FACT] Latest independently verified result: status pending, value 11 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001212)
- [FACT] Resources used: duration_s 440.551 of 2.592e+06; money 0 (no limit set); compute_s 154.206 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 9/15, workshop.ledger 5/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001174)
- [FACT] operation “workshop.run” chosen 9 time(s) (records: dec-0000000153, dec-0000000234, dec-0000000388, dec-0000000462, dec-0000000552, dec-0000000623, … +3 more)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000066, dec-0000000700, dec-0000000851, dec-0000000931, dec-0000001094)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000311)

## 3. What succeeded
- [FACT] 10 executed action(s) finished with status ok: workshop.ledger 5/10, workshop.run 4/10, workshop.inspect 1/10 (records: ev-0000000069, ev-0000000156, ev-0000000237, ev-0000000314, ev-0000000466, ev-0000000704, … +4 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000087)
- [FACT] 10 delayed outcome(s) matured for “workshop.run” actions: total 16, mean 1.6, range 0–5 (0 measured by the verifier) (records: ev-0000000174, ev-0000000176, ev-0000000254, ev-0000000479, ev-0000000493, ev-0000000947, … +4 more)

## 4. What failed
- [FACT] 5 action(s) did not complete: failed/unknown 5/5 (records: ev-0000000392, ev-0000000556, ev-0000000628, ev-0000000783, ev-0000001021)
- [FACT] 5 obstacle record(s): informational 5/5 (records: ob-0000000471, ob-0000000635, ob-0000000709, ob-0000000860, ob-0000001104)
- [FACT] Obstacle on action acce5f5000064_5687601747230d6a: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status ok” (records: ob-0000000471)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.34782608695652173): “resource_limit” (basis: ob-0000000471)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2608695652173913): “unknown” (basis: ob-0000000471)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “invalid_arguments” (basis: ob-0000000471)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “stale_observation” (basis: ob-0000000471)
- [FACT] Obstacle on action acce5f5000066_5687601747230d6a: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status failed (unknown)” (records: ob-0000000635)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3333333333333333): “resource_limit” (basis: ob-0000000635)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2916666666666667): “unknown” (basis: ob-0000000635)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “invalid_arguments” (basis: ob-0000000635)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “stale_observation” (basis: ob-0000000635)
- [FACT] Obstacle on action acce5f5000067_5687601747230d6a: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000709)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.32): “resource_limit” (basis: ob-0000000709)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.32): “unknown” (basis: ob-0000000709)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “invalid_arguments” (basis: ob-0000000709)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “stale_observation” (basis: ob-0000000709)
- [FACT] Obstacle on action acce5f5000069_5687601747230d6a: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000860)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.34615384615384615): “unknown” (basis: ob-0000000860)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3076923076923077): “resource_limit” (basis: ob-0000000860)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “invalid_arguments” (basis: ob-0000000860)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “stale_observation” (basis: ob-0000000860)
- [FACT] Obstacle on action acce5f5000072_5687601747230d6a: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001104)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.37037037037037035): “unknown” (basis: ob-0000001104)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2962962962962963): “resource_limit” (basis: ob-0000001104)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “invalid_arguments” (basis: ob-0000001104)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “stale_observation” (basis: ob-0000001104)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 11 registered prediction(s) have been resolved; mean absolute error 2.33; 55% within one and 100% within two predictive standard deviations (n=11) (records: pred-0000000088, pred-0000000175, pred-0000000177, pred-0000000255, pred-0000000480, pred-0000000494, … +5 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.ledger 1/7, workshop.inspect 1/7; second half: workshop.run 4/8, workshop.ledger 4/8 (total-variation distance 0.36) (records: dec-0000000066, dec-0000000552, dec-0000000623, dec-0000001174)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.36 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000552, dec-0000000623, dec-0000001174)
- [FACT] After 3 obstacle(s) the next chosen action used a different operation (records: ob-0000000709, ob-0000000860, ob-0000001104)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/16, heads 8/16 (records: lu-0000000159, lu-0000000160, lu-0000000240, lu-0000000317, lu-0000000318, lu-0000000395, … +17 more)
- [FACT] Latest such update (fast; trigger: “4 matured outcome(s)”): prediction change {'belief_kl': 0.69664331336396}, weight change {}, losses {'surprise': 5.07743153362208} (records: lu-0000001215)
- [FACT] Mean absolute error of resolved predictions: 2.96 over the earlier half, 1.81 over the later half (records: pred-0000000088, pred-0000000175, pred-0000000177, pred-0000000494, pred-0000000948, pred-0000001027)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000159, lu-0000000160, lu-0000000240, lu-0000000317, pred-0000000494, pred-0000000948)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 16 skipped (insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 8/16, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 3/16, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/16, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/16, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/16, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/16); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000161, mu-0000000241, mu-0000000319, mu-0000000398, mu-0000000472, … +10 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001217)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 11, learning updates 24, meta updates 16, obstacles 5 (records: run directory)
