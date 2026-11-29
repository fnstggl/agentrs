# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001096)
- [FACT] Latest independently verified result: status pending, value 2 against target 100, uncertainty 0; excluded: none. 18 signed verifications so far (records: ev-0000001092)
- [FACT] Resources used: duration_s 1868.09 of 2.592e+06; money 0 (no limit set); compute_s 96.6446 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 9/15, workshop.run 5/15, workshop.inspect 1/15 (records: dec-0000000037, dec-0000001042)
- [FACT] operation “workshop.ledger” chosen 9 time(s) (records: dec-0000000037, dec-0000000096, dec-0000000429, dec-0000000575, dec-0000000654, dec-0000000731, … +3 more)
- [FACT] operation “workshop.run” chosen 5 time(s) (records: dec-0000000157, dec-0000000299, dec-0000000363, dec-0000000508, dec-0000000806)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000223)
- [FACT] 1 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000001078)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: workshop.ledger 9/11, workshop.run 1/11, workshop.inspect 1/11 (records: ev-0000000040, ev-0000000099, ev-0000000160, ev-0000000226, ev-0000000433, ev-0000000579, … +5 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000051, ev-0000000112)
- [FACT] 3 delayed outcome(s) matured for “workshop.run” actions: total 4, mean 1.33, range 0–2 (0 measured by the verifier) (records: ev-0000000173, ev-0000000175, ev-0000001073)

## 4. What failed
- [FACT] 4 action(s) did not complete: denied/resource_limit 3/4, failed/unknown 1/4 (records: ev-0000000301, ev-0000000366, ev-0000000510, ev-0000000810)
- [FACT] 4 obstacle record(s): resource 3/4, informational 1/4 (records: ob-0000000371, ob-0000000438, ob-0000000584, ob-0000000893)
- [FACT] Obstacle on action acce5f5000004_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 58 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000371)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “resource_limit” (basis: ob-0000000371)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000371)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000371)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000371)
- [FACT] Obstacle on action acce5f5000005_55669b1f184ce9f7: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 52 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000438)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “resource_limit” (basis: ob-0000000438)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000000438)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000438)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000438)
- [FACT] Obstacle on action acce5f5000007_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 36 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000584)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2857142857142857): “resource_limit” (basis: ob-0000000584)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “invalid_arguments” (basis: ob-0000000584)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000000584)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “visual_grounding” (basis: ob-0000000584)
- [FACT] Obstacle on action acce5f5000011_ceb181b02860b703: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000893)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.26666666666666666): “resource_limit” (basis: ob-0000000893)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.13333333333333333): “unknown” (basis: ob-0000000893)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “invalid_arguments” (basis: ob-0000000893)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “stale_observation” (basis: ob-0000000893)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 4 registered prediction(s) have been resolved; mean absolute error 1.31; 100% within one and 100% within two predictive standard deviations (n=4) (records: pred-0000000052, pred-0000000113, pred-0000000174, pred-0000001074)
- [FACT] 1 experiment(s) have no assessment by the learner yet (records: exp-0000001078)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.ledger 6/8, workshop.run 2/8 (total-variation distance 0.32) (records: dec-0000000037, dec-0000000429, dec-0000000508, dec-0000001042)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.32 ≥ 0.25); the records do not say why (basis: dec-0000000037, dec-0000000429, dec-0000000508, dec-0000001042)
- [FACT] After 3 obstacle(s) the next chosen action used a different operation (records: ob-0000000438, ob-0000000584, ob-0000000893)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 23 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000102, lu-0000000163, lu-0000000229, lu-0000000230, lu-0000000231, lu-0000000304, … +17 more)
- [FACT] Latest such update (frequent; trigger: “matured_outcomes:4_independent/4_rows”): prediction change {'latent_b': 0.07546771317720413, 'latent_z': 0.08871427923440933, 'max_abs': 0.08871427923440933, 'policy_probs': 0.0025471379049122334}, weight change {'experiential': 0.2099629044532776, 'heads': 0.19004181027412415}, losses {'consequence': 0.17640823125839233, 'content': 1.0, 'fast_prior': 1.6654397249221802, 'world_model': 2.4459352493286133} (records: lu-0000001081)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 12/15, no_policy_update_recorded 3/15); latest bootstrap mix 1.0 (records: mu-0000000043, mu-0000000103, mu-0000000164, mu-0000000232, mu-0000000305, mu-0000000372, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000001095)
- [FACT] Record counts — decisions 15, experiments 1, resolved predictions 4, learning updates 23, meta updates 15, obstacles 4 (records: run directory)
