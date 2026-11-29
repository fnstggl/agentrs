# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-CU-record_item-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Increase the number of items recorded by the records application to 4.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000839)
- [FACT] Latest independently verified result: status pending, value 3 against target 4, uncertainty 0; excluded: none. 9 signed verifications so far (records: ev-0000000832)
- [FACT] Secondary measurement (kept apart from the objective): secondary.time_elapsed_s = 116.299 s (records: ev-0000000832)
- [FACT] Resources used: duration_s 125.59 of 7200; money 0 of 1; compute_s 122.149 (no limit set); max_external_actions 5 of 81; max_decisions 8 of 8 (records: state.json)

## 2. What it has attempted
- [FACT] 8 decisions recorded (by data provenance: staging 8); chosen operations: browser.click 4/8, browser.fill 2/8, browser.navigate 1/8, internal.inspect 1/8 (records: dec-0000000087, dec-0000000809)
- [FACT] operation “browser.click” chosen 4 time(s) (records: dec-0000000389, dec-0000000493, dec-0000000706, dec-0000000809)
- [FACT] operation “browser.fill” chosen 2 time(s) (records: dec-0000000191, dec-0000000283)
- [FACT] operation “browser.navigate” chosen 1 time(s) (records: dec-0000000087)
- [FACT] operation “internal.inspect” chosen 1 time(s) (records: dec-0000000596)
- [FACT] 1 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000624)

## 3. What succeeded
- [FACT] 6 executed action(s) finished with status ok: browser.click 3/6, browser.navigate 1/6, browser.fill 1/6, internal.inspect 1/6 (records: ev-0000000090, ev-0000000287, ev-0000000392, ev-0000000496, ev-0000000599, ev-0000000709)
- [FACT] 4 delayed outcome(s) matured for “browser.click” actions: total 12, mean 3, range 3–3 (4 measured by the verifier) (records: ev-0000000408, ev-0000000505, ev-0000000722, ev-0000000828)
- [FACT] 1 delayed outcome(s) matured for “browser.fill” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000300)
- [FACT] 1 delayed outcome(s) matured for “browser.navigate” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000104)
- [FACT] 1 delayed outcome(s) matured for “internal.inspect” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000616)

## 4. What failed
- [FACT] 2 action(s) did not complete: failed/invalid_arguments 1/2, failed/stale_observation 1/2 (records: ev-0000000192, ev-0000000812)
- [FACT] 2 obstacle record(s): technical 2/2 (records: ob-0000000292, ob-0000000836)
- [FACT] Obstacle on action acce5f5000009_b231cd2734adf1e0: “browser.fill: obs_id is required with ref (the observation the ref was read from)”; next: “alternative browser.fill finished with status ok” (records: ob-0000000292)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “invalid_arguments” (basis: ob-0000000292)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000292)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000292)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “page_changed” (basis: ob-0000000292)
- [FACT] Obstacle on action acce5f5000015_6c5ffaf3e0ff40f9: “browser.click: observation obs_4d57e62100b04408 describes an earlier state of browser:default:t1” (records: ob-0000000836)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “stale_observation” (basis: ob-0000000836)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000836)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000836)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “page_changed” (basis: ob-0000000836)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 0.504; 100% within one and 100% within two predictive standard deviations (n=7) (records: pred-0000000105, pred-0000000301, pred-0000000409, pred-0000000506, pred-0000000617, pred-0000000723, … +1 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000000836)
- [FACT] 1 experiment(s) have no assessment by the learner yet (records: exp-0000000624)

## 6. How its approach changed
- [FACT] Only 8 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 12 of 13 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 4/8, heads 4/8 (records: lu-0000000195, lu-0000000196, lu-0000000291, lu-0000000395, lu-0000000396, lu-0000000499, … +6 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.17139082595508467}, weight change {}, losses {'surprise': 2.983722800553302} (records: lu-0000000835)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 9 skipped (insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 2/9, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/9, zero_advantage: all 7 query utilities equal their baselines (1 distinct utility… 1/9, zero_advantage: all 7 query utilities equal their baselines (1 distinct utility… 1/9); latest bootstrap mix 1.0 (records: mu-0000000094, mu-0000000197, mu-0000000293, mu-0000000397, mu-0000000500, mu-0000000604, … +3 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000838)
- [FACT] Record counts — decisions 8, experiments 1, resolved predictions 7, learning updates 13, meta updates 9, obstacles 2 (records: run directory)
