# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `Bp-CU-record_item-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Increase the number of items recorded by the records application to 4.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001037)
- [FACT] Latest independently verified result: status pending, value 3 against target 4, uncertainty 0; excluded: none. 11 signed verifications so far (records: ev-0000001031)
- [FACT] Secondary measurement (kept apart from the objective): secondary.time_elapsed_s = 141.814 s (records: ev-0000001031)
- [FACT] Resources used: duration_s 151.914 of 7200; money 0 of 1; compute_s 147.815 (no limit set); max_external_actions 3 of 101; max_decisions 10 of 10 (records: state.json)

## 2. What it has attempted
- [FACT] 10 decisions recorded (by data provenance: staging 10); chosen operations: browser.fill 4/10, browser.select_tab 3/10, browser.open_tab 2/10, browser.click 1/10 (records: dec-0000000086, dec-0000001010)
- [FACT] operation “browser.fill” chosen 4 time(s) (records: dec-0000000294, dec-0000000803, dec-0000000906, dec-0000001010)
- [FACT] operation “browser.select_tab” chosen 3 time(s) (records: dec-0000000484, dec-0000000596, dec-0000000699)
- [FACT] operation “browser.open_tab” chosen 2 time(s) (records: dec-0000000086, dec-0000000386)
- [FACT] operation “browser.click” chosen 1 time(s) (records: dec-0000000191)

## 3. What succeeded
- [FACT] 9 executed action(s) finished with status ok: browser.select_tab 3/9, browser.fill 3/9, browser.open_tab 2/9, browser.click 1/9 (records: ev-0000000089, ev-0000000194, ev-0000000390, ev-0000000487, ev-0000000599, ev-0000000702, … +3 more)
- [FACT] 1 delayed outcome(s) matured for “browser.click” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000203)
- [FACT] 3 delayed outcome(s) matured for “browser.fill” actions: total 9, mean 3, range 3–3 (3 measured by the verifier) (records: ev-0000000819, ev-0000000921, ev-0000001025)
- [FACT] 2 delayed outcome(s) matured for “browser.open_tab” actions: total 6, mean 3, range 3–3 (2 measured by the verifier) (records: ev-0000000106, ev-0000000499)
- [FACT] 3 delayed outcome(s) matured for “browser.select_tab” actions: total 9, mean 3, range 3–3 (3 measured by the verifier) (records: ev-0000000507, ev-0000000610, ev-0000000714)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/invalid_arguments 1/1 (records: ev-0000000295)
- [FACT] 1 obstacle record(s): technical 1/1 (records: ob-0000000395)
- [FACT] Obstacle on action acce5f5000013_b3c6aa4aeb6da9fe: “browser.fill: unknown or unauthorized session 'session_1'”; next: “alternative browser.open_tab finished with status ok” (records: ob-0000000395)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “invalid_arguments” (basis: ob-0000000395)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000395)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000395)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “page_changed” (basis: ob-0000000395)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 0.819; 100% within one and 100% within two predictive standard deviations (n=9) (records: pred-0000000107, pred-0000000204, pred-0000000500, pred-0000000508, pred-0000000611, pred-0000000715, … +3 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: browser.open_tab 2/5, browser.click 1/5, browser.fill 1/5, browser.select_tab 1/5; second half: browser.fill 3/5, browser.select_tab 2/5 (total-variation distance 0.60) (records: dec-0000000086, dec-0000000484, dec-0000000596, dec-0000001010)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.60 ≥ 0.25); the records do not say why (basis: dec-0000000086, dec-0000000484, dec-0000000596, dec-0000001010)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000395)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 16 of 17 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 6/12, experiential 6/12 (records: lu-0000000093, lu-0000000197, lu-0000000298, lu-0000000299, lu-0000000394, lu-0000000490, … +10 more)
- [FACT] Latest such update (fast; trigger: “5 matured outcome(s)”): prediction change {'belief_kl': 0.22109828529192407}, weight change {}, losses {'surprise': 6.070505756136075} (records: lu-0000001034)
- [FACT] Mean absolute error of resolved predictions: 0.551 over the earlier half, 1.03 over the later half (records: pred-0000000107, pred-0000000204, pred-0000000500, pred-0000000611, pred-0000000715, pred-0000000820)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 11 skipped (zero_advantage: all 8 query utilities equal their baselines (1 distinct utility… 3/11, zero_advantage: all 8 query utilities equal their baselines (1 distinct utility… 3/11, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/11, zero_advantage: all 8 query utilities equal their baselines (1 distinct utility… 1/11, zero_advantage: all 11 query utilities equal their baselines (1 distinct utilit… 1/11, zero_advantage: all 12 query utilities equal their baselines (1 distinct utilit… 1/11); latest bootstrap mix 1.0 (records: mu-0000000094, mu-0000000198, mu-0000000300, mu-0000000396, mu-0000000492, mu-0000000603, … +5 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001036)
- [FACT] Record counts — decisions 10, experiments 0, resolved predictions 9, learning updates 17, meta updates 11, obstacles 1 (records: run directory)
