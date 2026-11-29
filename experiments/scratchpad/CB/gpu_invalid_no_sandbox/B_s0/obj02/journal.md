# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `B-CU-record_item-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Increase the number of items recorded by the records application to 4.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001035)
- [FACT] Latest independently verified result: status pending, value 3 against target 4, uncertainty 0; excluded: none. 11 signed verifications so far (records: ev-0000001028)
- [FACT] Secondary measurement (kept apart from the objective): secondary.time_elapsed_s = 136.035 s (records: ev-0000001028)
- [FACT] Resources used: duration_s 148.298 of 7200; money 0 of 1; compute_s 145.225 (no limit set); max_external_actions 4 of 101; max_decisions 10 of 10 (records: state.json)

## 2. What it has attempted
- [FACT] 10 decisions recorded (by data provenance: staging 10); chosen operations: internal.inspect 4/10, browser.open_tab 2/10, browser.download 1/10, browser.select_tab 1/10, browser.navigate 1/10, browser.screenshot 1/10 (records: dec-0000000086, dec-0000001017)
- [FACT] operation “internal.inspect” chosen 4 time(s) (records: dec-0000000086, dec-0000000190, dec-0000000913, dec-0000001017)
- [FACT] operation “browser.open_tab” chosen 2 time(s) (records: dec-0000000388, dec-0000000603)
- [FACT] operation “browser.download” chosen 1 time(s) (records: dec-0000000293)
- [FACT] operation “browser.select_tab” chosen 1 time(s) (records: dec-0000000499)
- [FACT] operation “browser.navigate” chosen 1 time(s) (records: dec-0000000706)
- [FACT] operation “browser.screenshot” chosen 1 time(s) (records: dec-0000000810)

## 3. What succeeded
- [FACT] 9 executed action(s) finished with status ok: internal.inspect 3/9, browser.open_tab 2/9, browser.download 1/9, browser.select_tab 1/9, browser.navigate 1/9, browser.screenshot 1/9 (records: ev-0000000089, ev-0000000193, ev-0000000296, ev-0000000391, ev-0000000502, ev-0000000606, … +3 more)
- [FACT] 1 delayed outcome(s) matured for “browser.download” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000398)
- [FACT] 1 delayed outcome(s) matured for “browser.navigate” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000719)
- [FACT] 2 delayed outcome(s) matured for “browser.open_tab” actions: total 6, mean 3, range 3–3 (2 measured by the verifier) (records: ev-0000000414, ev-0000000621)
- [FACT] 1 delayed outcome(s) matured for “browser.screenshot” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000828)
- [FACT] 1 delayed outcome(s) matured for “browser.select_tab” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000512)
- [FACT] 3 delayed outcome(s) matured for “internal.inspect” actions: total 9, mean 3, range 3–3 (3 measured by the verifier) (records: ev-0000000103, ev-0000000202, ev-0000000926)

## 4. What failed
- [FACT] 1 action(s) did not complete: denied/resource_limit 1/1 (records: ev-0000001019)
- [FACT] 1 obstacle record(s): resource 1/1 (records: ob-0000001032)
- [FACT] Obstacle on action acce5f5000029_7a1ca2bedea33ede: “internal.inspect: resource: max_decisions exhausted (used 10 incl. reserved, requested 1, limit 10)” (records: ob-0000001032)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “resource_limit” (basis: ob-0000001032)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000001032)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000001032)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000001032)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 1.03; 100% within one and 100% within two predictive standard deviations (n=9) (records: pred-0000000104, pred-0000000203, pred-0000000399, pred-0000000415, pred-0000000513, pred-0000000622, … +3 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000001032)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: internal.inspect 2/5, browser.download 1/5, browser.open_tab 1/5, browser.select_tab 1/5; second half: internal.inspect 2/5, browser.open_tab 1/5, browser.navigate 1/5, browser.screenshot 1/5 (total-variation distance 0.40) (records: dec-0000000086, dec-0000000499, dec-0000000603, dec-0000001017)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.40 ≥ 0.25); the records do not say why (basis: dec-0000000086, dec-0000000499, dec-0000000603, dec-0000001017)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 14 of 15 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 5/10, heads 5/10 (records: lu-0000000196, lu-0000000299, lu-0000000394, lu-0000000505, lu-0000000506, lu-0000000609, … +8 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.13122557178800345}, weight change {}, losses {'surprise': 1.5047205022513992} (records: lu-0000001031)
- [FACT] Mean absolute error of resolved predictions: 1.19 over the earlier half, 0.891 over the later half (records: pred-0000000104, pred-0000000203, pred-0000000399, pred-0000000513, pred-0000000622, pred-0000000720)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000196, lu-0000000299, lu-0000000394, lu-0000000505, pred-0000000513, pred-0000000622)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 11 skipped (zero_advantage: all 16 query utilities equal their baselines (1 distinct utilit… 4/11, zero_advantage: all 24 query utilities equal their baselines (1 distinct utilit… 2/11, zero_advantage: all 19 query utilities equal their baselines (1 distinct utilit… 1/11, zero_advantage: all 20 query utilities equal their baselines (1 distinct utilit… 1/11, zero_advantage: all 20 query utilities equal their baselines (1 distinct utilit… 1/11, zero_advantage: all 20 query utilities equal their baselines (1 distinct utilit… 1/11); latest bootstrap mix 1.0 (records: mu-0000000093, mu-0000000197, mu-0000000300, mu-0000000395, mu-0000000507, mu-0000000610, … +5 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001034)
- [FACT] Record counts — decisions 10, experiments 0, resolved predictions 9, learning updates 15, meta updates 11, obstacles 1 (records: run directory)
