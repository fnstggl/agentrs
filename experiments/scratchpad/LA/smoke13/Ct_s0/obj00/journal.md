# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 67 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000494)
- [FACT] Latest independently verified result: status pending, value 16 against target 67, uncertainty 0; excluded: none. 12 signed verifications so far (records: ev-0000000489)
- [FACT] Resources used: duration_s 493.458 of 2.592e+06; money 0 (no limit set); compute_s 161.838 (no limit set); max_external_actions 0 (no limit set); max_decisions 10 of 10 (records: state.json)

## 2. What it has attempted
- [FACT] 10 decisions recorded (by data provenance: staging 10); chosen operations: workshop.run 7/10, workshop.ledger 2/10, workshop.inspect 1/10 (records: dec-0000000021, dec-0000000463)
- [FACT] operation “workshop.run” chosen 7 time(s) (records: dec-0000000021, dec-0000000104, dec-0000000148, dec-0000000209, dec-0000000252, dec-0000000358, … +1 more)
- [FACT] operation “workshop.ledger” chosen 2 time(s) (records: dec-0000000058, dec-0000000309)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000408)

## 3. What succeeded
- [FACT] 8 executed action(s) finished with status ok: workshop.run 5/8, workshop.ledger 2/8, workshop.inspect 1/8 (records: ev-0000000024, ev-0000000061, ev-0000000152, ev-0000000256, ev-0000000312, ev-0000000361, … +2 more)
- [FACT] 8 delayed outcome(s) matured for “workshop.run” actions: total 18, mean 2.25, range 0–8 (0 measured by the verifier) (records: ev-0000000031, ev-0000000066, ev-0000000167, ev-0000000173, ev-0000000270, ev-0000000317, … +2 more)

## 4. What failed
- [FACT] 2 action(s) did not complete: failed/unknown 2/2 (records: ev-0000000108, ev-0000000213)
- [FACT] 2 obstacle record(s): informational 2/2 (records: ob-0000000159, ob-0000000262)
- [FACT] Obstacle on action acce5f5000002_ceb181b02860b703: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status ok” (records: ob-0000000159)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “unknown” (basis: ob-0000000159)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000159)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000159)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000159)
- [FACT] Obstacle on action acce5f5000004_c9650b7cc2488d7d: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status ok” (records: ob-0000000262)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “unknown” (basis: ob-0000000262)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000000262)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000262)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000262)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 2.15; 71% within one and 86% within two predictive standard deviations (n=7) (records: pred-0000000032, pred-0000000168, pred-0000000174, pred-0000000271, pred-0000000318, pred-0000000375, … +1 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/5, workshop.ledger 1/5; second half: workshop.run 3/5, workshop.ledger 1/5, workshop.inspect 1/5 (total-variation distance 0.20) (records: dec-0000000021, dec-0000000209, dec-0000000252, dec-0000000463)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 16 of 16 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 5/10, heads 5/10 (records: lu-0000000064, lu-0000000111, lu-0000000156, lu-0000000157, lu-0000000158, lu-0000000216, … +10 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 3.13398477941225}, weight change {}, losses {'surprise': 6.2802287553275145} (records: lu-0000000492)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 11 skipped (no_policy_update_recorded 3/11, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 3/11, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/11, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/11, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/11, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/11); latest bootstrap mix 1.0 (records: mu-0000000027, mu-0000000065, mu-0000000112, mu-0000000160, mu-0000000217, mu-0000000263, … +5 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000000493)
- [FACT] Record counts — decisions 10, experiments 0, resolved predictions 7, learning updates 16, meta updates 11, obstacles 2 (records: run directory)
