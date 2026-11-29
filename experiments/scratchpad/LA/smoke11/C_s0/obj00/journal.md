# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 80 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000902)
- [FACT] Latest independently verified result: status pending, value 5 against target 80, uncertainty 0; excluded: none. 13 signed verifications so far (records: ev-0000000897)
- [FACT] Resources used: duration_s 502.474 of 2.592e+06; money 0 (no limit set); compute_s 176.553 (no limit set); max_external_actions 0 (no limit set); max_decisions 12 of 12 (records: state.json)

## 2. What it has attempted
- [FACT] 12 decisions recorded (by data provenance: staging 12); chosen operations: workshop.run 7/12, workshop.inspect 4/12, workshop.ledger 1/12 (records: dec-0000000037, dec-0000000874)
- [FACT] operation “workshop.run” chosen 7 time(s) (records: dec-0000000097, dec-0000000241, dec-0000000321, dec-0000000391, dec-0000000464, dec-0000000719, … +1 more)
- [FACT] operation “workshop.inspect” chosen 4 time(s) (records: dec-0000000165, dec-0000000540, dec-0000000627, dec-0000000874)
- [FACT] operation “workshop.ledger” chosen 1 time(s) (records: dec-0000000037)

## 3. What succeeded
- [FACT] 9 executed action(s) finished with status ok: workshop.run 4/9, workshop.inspect 4/9, workshop.ledger 1/9 (records: ev-0000000040, ev-0000000100, ev-0000000168, ev-0000000244, ev-0000000544, ev-0000000630, … +3 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000052)
- [FACT] 8 delayed outcome(s) matured for “workshop.run” actions: total 5, mean 0.625, range 0–3 (0 measured by the verifier) (records: ev-0000000111, ev-0000000173, ev-0000000263, ev-0000000564, ev-0000000641, ev-0000000649, … +2 more)

## 4. What failed
- [FACT] 3 action(s) did not complete: failed/unknown 3/3 (records: ev-0000000325, ev-0000000396, ev-0000000469)
- [FACT] 3 obstacle record(s): informational 3/3 (records: ob-0000000401, ob-0000000475, ob-0000000550)
- [FACT] Obstacle on action acce5f5000004_ceb181b02860b703: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status failed (unknown)” (records: ob-0000000401)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “unknown” (basis: ob-0000000401)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000401)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000401)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000401)
- [FACT] Obstacle on action acce5f5000005_ceb181b02860b703: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status failed (unknown)” (records: ob-0000000475)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “unknown” (basis: ob-0000000475)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000000475)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000475)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000475)
- [FACT] Obstacle on action acce5f5000006_ceb181b02860b703: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000550)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2857142857142857): “unknown” (basis: ob-0000000550)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “invalid_arguments” (basis: ob-0000000550)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000000550)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “visual_grounding” (basis: ob-0000000550)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 1.26; 88% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000053, pred-0000000112, pred-0000000264, pred-0000000565, pred-0000000642, pred-0000000650, … +2 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/6, workshop.ledger 1/6, workshop.inspect 1/6; second half: workshop.run 3/6, workshop.inspect 3/6 (total-variation distance 0.33) (records: dec-0000000037, dec-0000000391, dec-0000000464, dec-0000000874)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.33 ≥ 0.25); the records do not say why (basis: dec-0000000037, dec-0000000391, dec-0000000464, dec-0000000874)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000550)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 18 of 18 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 6/12, heads 6/12 (records: lu-0000000103, lu-0000000171, lu-0000000247, lu-0000000248, lu-0000000249, lu-0000000328, … +12 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.1735033557677086}, weight change {}, losses {'surprise': 1.5007491632095777} (records: lu-0000000900)
- [FACT] Mean absolute error of resolved predictions: 1.43 over the earlier half, 1.09 over the later half (records: pred-0000000053, pred-0000000112, pred-0000000264, pred-0000000642, pred-0000000650, pred-0000000741)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000103, lu-0000000171, lu-0000000247, lu-0000000248, pred-0000000642, pred-0000000650)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 12 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 7/12, no_policy_update_recorded 3/12, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/12, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/12); latest bootstrap mix 1.0 (records: mu-0000000043, mu-0000000104, mu-0000000172, mu-0000000250, mu-0000000329, mu-0000000402, … +6 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000901)
- [FACT] Record counts — decisions 12, experiments 0, resolved predictions 8, learning updates 18, meta updates 12, obstacles 3 (records: run directory)
