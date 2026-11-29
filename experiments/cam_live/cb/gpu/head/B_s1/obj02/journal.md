# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `B-CU-record_item-1-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Increase the number of items recorded by the records application to 4.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001063)
- [FACT] Latest independently verified result: status pending, value 3 against target 4, uncertainty 0; excluded: none. 11 signed verifications so far (records: ev-0000001056)
- [FACT] Secondary measurement (kept apart from the objective): secondary.time_elapsed_s = 196.068 s (records: ev-0000001056)
- [FACT] Resources used: duration_s 207.309 of 7200; money 0 of 1; compute_s 203.51 (no limit set); max_external_actions 6 of 101; max_decisions 10 of 10 (records: state.json)

## 2. What it has attempted
- [FACT] 10 decisions recorded (by data provenance: staging 10); chosen operations: http.request 3/10, browser.click 2/10, http.get 1/10, internal.note 1/10, browser.read 1/10, wait 1/10 (records: dec-0000000086, dec-0000001032)
- [FACT] operation “http.request” chosen 3 time(s) (records: dec-0000000192, dec-0000000295, dec-0000000816)
- [FACT] operation “browser.click” chosen 2 time(s) (records: dec-0000000701, dec-0000000919)
- [FACT] operation “http.get” chosen 1 time(s) (records: dec-0000000086)
- [FACT] operation “internal.note” chosen 1 time(s) (records: dec-0000000399)
- [FACT] operation “browser.read” chosen 1 time(s) (records: dec-0000000506)
- [FACT] operation “wait” chosen 1 time(s) (records: dec-0000000610)
- [FACT] operation “browser.select_tab” chosen 1 time(s) (records: dec-0000001032)
- [FACT] 1 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000950)

## 3. What succeeded
- [FACT] 6 executed action(s) finished with status ok: http.request 2/6, http.get 1/6, internal.note 1/6, browser.read 1/6, browser.click 1/6 (records: ev-0000000089, ev-0000000195, ev-0000000403, ev-0000000509, ev-0000000704, ev-0000000819)
- [FACT] 2 delayed outcome(s) matured for “browser.click” actions: total 6, mean 3, range 3–3 (2 measured by the verifier) (records: ev-0000000729, ev-0000000939)
- [FACT] 1 delayed outcome(s) matured for “browser.read” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000521)
- [FACT] 1 delayed outcome(s) matured for “browser.select_tab” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000001052)
- [FACT] 1 delayed outcome(s) matured for “http.get” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000105)
- [FACT] 3 delayed outcome(s) matured for “http.request” actions: total 9, mean 3, range 3–3 (3 measured by the verifier) (records: ev-0000000206, ev-0000000312, ev-0000000832)
- [FACT] 1 delayed outcome(s) matured for “internal.note” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000417)
- [FACT] 1 delayed outcome(s) matured for “wait” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000715)

## 4. What failed
- [FACT] 3 action(s) did not complete: failed/invalid_arguments 2/3, failed/missing_permission 1/3 (records: ev-0000000298, ev-0000000922, ev-0000001036)
- [FACT] 3 obstacle record(s): technical 2/3, permission 1/3 (records: ob-0000000409, ob-0000001042, ob-0000001060)
- [FACT] Obstacle on action a44f987000017_e3f68e8cd58a1f01: “http.request: PermissionError: secret 'secret:[REDACTED:secret]' is not available to this executor”; next: “alternative internal.note finished with status ok” (records: ob-0000000409)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.21428571428571427): “wrong_site_assumption” (basis: ob-0000000409)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.14285714285714285): “missing_permission” (basis: ob-0000000409)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “invalid_arguments” (basis: ob-0000000409)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000000409)
- [FACT] Obstacle on action a44f987000023_af889fa0ebd84633: “browser.click: no such tab 'current'”; next: “alternative browser.select_tab finished with status failed (invalid_arguments)” (records: ob-0000001042)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “invalid_arguments” (basis: ob-0000001042)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000001042)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000001042)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “page_changed” (basis: ob-0000001042)
- [FACT] Obstacle on action a44f987000024_9227cab264b84102: “browser.select_tab: no such tab 'current'” (records: ob-0000001060)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “invalid_arguments” (basis: ob-0000001060)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000001060)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000001060)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “page_changed” (basis: ob-0000001060)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 10 registered prediction(s) have been resolved; mean absolute error 0.494; 100% within one and 100% within two predictive standard deviations (n=10) (records: pred-0000000106, pred-0000000207, pred-0000000313, pred-0000000418, pred-0000000522, pred-0000000716, … +4 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000001060)
- [FACT] 1 experiment(s) have no assessment by the learner yet (records: exp-0000000950)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: http.request 2/5, http.get 1/5, internal.note 1/5, browser.read 1/5; second half: browser.click 2/5, wait 1/5, http.request 1/5, browser.select_tab 1/5 (total-variation distance 0.80) (records: dec-0000000086, dec-0000000506, dec-0000000610, dec-0000001032)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.80 ≥ 0.25); the records do not say why (basis: dec-0000000086, dec-0000000506, dec-0000000610, dec-0000001032)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000409, ob-0000001042)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 17 of 19 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000093, lu-0000000094, lu-0000000198, lu-0000000302, lu-0000000407, lu-0000000408, … +11 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.16456987459862685}, weight change {}, losses {'surprise': 2.856611420456014} (records: lu-0000001059)
- [FACT] Mean absolute error of resolved predictions: 0.552 over the earlier half, 0.435 over the later half (records: pred-0000000106, pred-0000000207, pred-0000000313, pred-0000000716, pred-0000000730, pred-0000000833)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000093, lu-0000000094, lu-0000000198, lu-0000000302, pred-0000000716, pred-0000000730)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 11 skipped (zero_advantage: all 8 query utilities equal their baselines (1 distinct utility… 4/11, zero_advantage: all 8 query utilities equal their baselines (1 distinct utility… 2/11, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/11, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/11, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/11, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 1/11); latest bootstrap mix 1.0 (records: mu-0000000095, mu-0000000199, mu-0000000303, mu-0000000410, mu-0000000514, mu-0000000612, … +5 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001062)
- [FACT] Record counts — decisions 10, experiments 1, resolved predictions 10, learning updates 19, meta updates 11, obstacles 3 (records: run directory)
