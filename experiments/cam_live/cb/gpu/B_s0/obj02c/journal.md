# CAM Live research journal — run obj02c

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `BC-CU-record_item-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Increase the number of items recorded by the records application to 4.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001039)
- [FACT] Latest independently verified result: status pending, value 3 against target 4, uncertainty 0; excluded: none. 11 signed verifications so far (records: ev-0000001032)
- [FACT] Secondary measurement (kept apart from the objective): secondary.time_elapsed_s = 138.22 s (records: ev-0000001032)
- [FACT] Resources used: duration_s 152.192 of 7200; money 0 of 1; compute_s 148.906 (no limit set); max_external_actions 8 of 101; max_decisions 10 of 10 (records: state.json)

## 2. What it has attempted
- [FACT] 10 decisions recorded (by data provenance: staging 10); chosen operations: browser.download 4/10, http.request 2/10, browser.click 2/10, internal.inspect 1/10, browser.fill 1/10 (records: dec-0000000086, dec-0000001014)
- [FACT] operation “browser.download” chosen 4 time(s) (records: dec-0000000191, dec-0000000286, dec-0000000388, dec-0000000919)
- [FACT] operation “http.request” chosen 2 time(s) (records: dec-0000000086, dec-0000000609)
- [FACT] operation “browser.click” chosen 2 time(s) (records: dec-0000000493, dec-0000000816)
- [FACT] operation “internal.inspect” chosen 1 time(s) (records: dec-0000000712)
- [FACT] operation “browser.fill” chosen 1 time(s) (records: dec-0000001014)
- [FACT] 1 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000411)

## 3. What succeeded
- [FACT] 9 executed action(s) finished with status ok: browser.download 4/9, http.request 2/9, browser.click 2/9, internal.inspect 1/9 (records: ev-0000000089, ev-0000000194, ev-0000000289, ev-0000000391, ev-0000000496, ev-0000000612, … +3 more)
- [FACT] 2 delayed outcome(s) matured for “browser.click” actions: total 6, mean 3, range 3–3 (2 measured by the verifier) (records: ev-0000000518, ev-0000000832)
- [FACT] 4 delayed outcome(s) matured for “browser.download” actions: total 12, mean 3, range 3–3 (4 measured by the verifier) (records: ev-0000000299, ev-0000000404, ev-0000000504, ev-0000001030)
- [FACT] 2 delayed outcome(s) matured for “http.request” actions: total 6, mean 3, range 3–3 (2 measured by the verifier) (records: ev-0000000100, ev-0000000623)
- [FACT] 1 delayed outcome(s) matured for “internal.inspect” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000725)

## 4. What failed
- [FACT] 1 action(s) did not complete: denied/resource_limit 1/1 (records: ev-0000001016)
- [FACT] 1 obstacle record(s): resource 1/1 (records: ob-0000001036)
- [FACT] Obstacle on action acce5f5000052_938ac2dafa385669: “browser.fill: resource: max_decisions exhausted (used 10 incl. reserved, requested 1, limit 10)” (records: ob-0000001036)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “resource_limit” (basis: ob-0000001036)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000001036)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000001036)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000001036)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 0.835; 100% within one and 100% within two predictive standard deviations (n=9) (records: pred-0000000101, pred-0000000300, pred-0000000405, pred-0000000505, pred-0000000519, pred-0000000624, … +3 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000001036)
- [FACT] 1 experiment(s) have no assessment by the learner yet (records: exp-0000000411)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: browser.download 3/5, http.request 1/5, browser.click 1/5; second half: http.request 1/5, internal.inspect 1/5, browser.click 1/5, browser.download 1/5, browser.fill 1/5 (total-variation distance 0.40) (records: dec-0000000086, dec-0000000493, dec-0000000609, dec-0000001014)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.40 ≥ 0.25); the records do not say why (basis: dec-0000000086, dec-0000000493, dec-0000000609, dec-0000001014)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 12 of 13 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 4/8, heads 4/8 (records: lu-0000000093, lu-0000000197, lu-0000000394, lu-0000000499, lu-0000000500, lu-0000000615, … +6 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.25563547259683034}, weight change {}, losses {'surprise': 3.1347230918896027} (records: lu-0000001035)
- [FACT] Mean absolute error of resolved predictions: 0.964 over the earlier half, 0.732 over the later half (records: pred-0000000101, pred-0000000300, pred-0000000405, pred-0000000519, pred-0000000624, pred-0000000726)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000093, lu-0000000197, lu-0000000394, lu-0000000499, pred-0000000519, pred-0000000624)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 11 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 5/11, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 4/11, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 1/11, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 1/11); latest bootstrap mix 1.0 (records: mu-0000000094, mu-0000000198, mu-0000000292, mu-0000000395, mu-0000000501, mu-0000000616, … +5 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001038)
- [FACT] Record counts — decisions 10, experiments 1, resolved predictions 9, learning updates 13, meta updates 11, obstacles 1 (records: run directory)
