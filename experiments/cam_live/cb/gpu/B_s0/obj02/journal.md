# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `B-CU-record_item-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Increase the number of items recorded by the records application to 4.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001047)
- [FACT] Latest independently verified result: status pending, value 3 against target 4, uncertainty 0; excluded: none. 11 signed verifications so far (records: ev-0000001039)
- [FACT] Secondary measurement (kept apart from the objective): secondary.time_elapsed_s = 146.477 s (records: ev-0000001039)
- [FACT] Resources used: duration_s 156.391 of 7200; money 0 of 1; compute_s 143.457 (no limit set); max_external_actions 5 of 101; max_decisions 10 of 10 (records: state.json)

## 2. What it has attempted
- [FACT] 10 decisions recorded (by data provenance: staging 10); chosen operations: http.request 2/10, browser.click 1/10, http.get 1/10, browser.select_tab 1/10, browser.open_tab 1/10, browser.screenshot 1/10 (records: dec-0000000087, dec-0000001030)
- [FACT] operation “http.request” chosen 2 time(s) (records: dec-0000000820, dec-0000000926)
- [FACT] operation “browser.click” chosen 1 time(s) (records: dec-0000000087)
- [FACT] operation “http.get” chosen 1 time(s) (records: dec-0000000191)
- [FACT] operation “browser.select_tab” chosen 1 time(s) (records: dec-0000000294)
- [FACT] operation “browser.open_tab” chosen 1 time(s) (records: dec-0000000401)
- [FACT] operation “browser.screenshot” chosen 1 time(s) (records: dec-0000000499)
- [FACT] operation “browser.scroll” chosen 1 time(s) (records: dec-0000000610)
- [FACT] operation “browser.wait_for” chosen 1 time(s) (records: dec-0000000714)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000005, exp-0000001041)

## 3. What succeeded
- [FACT] 7 executed action(s) finished with status ok: http.request 2/7, browser.click 1/7, http.get 1/7, browser.open_tab 1/7, browser.screenshot 1/7, browser.scroll 1/7 (records: ev-0000000090, ev-0000000194, ev-0000000405, ev-0000000502, ev-0000000613, ev-0000000824, … +1 more)
- [FACT] 1 delayed outcome(s) matured for “browser.click” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000102)
- [FACT] 1 delayed outcome(s) matured for “browser.open_tab” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000513)
- [FACT] 1 delayed outcome(s) matured for “browser.screenshot” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000519)
- [FACT] 1 delayed outcome(s) matured for “browser.scroll” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000623)
- [FACT] 1 delayed outcome(s) matured for “browser.select_tab” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000314)
- [FACT] 1 delayed outcome(s) matured for “browser.wait_for” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000735)
- [FACT] 1 delayed outcome(s) matured for “http.get” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000209)
- [FACT] 2 delayed outcome(s) matured for “http.request” actions: total 6, mean 3, range 3–3 (2 measured by the verifier) (records: ev-0000000835, ev-0000000939)

## 4. What failed
- [FACT] 3 action(s) did not complete: failed/invalid_arguments 1/3, timeout/wrong_site_assumption 1/3, denied/resource_limit 1/3 (records: ev-0000000297, ev-0000000717, ev-0000001032)
- [FACT] 3 obstacle record(s): technical 1/3, informational 1/3, resource 1/3 (records: ob-0000000410, ob-0000000829, ob-0000001044)
- [FACT] Obstacle on action acce5f5000015_0674e8fc36ea8018: “browser.select_tab: no such tab 'obs_2571a188303546c6'”; next: “alternative browser.open_tab finished with status ok” (records: ob-0000000410)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “invalid_arguments” (basis: ob-0000000410)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000410)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000410)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “page_changed” (basis: ob-0000000410)
- [FACT] Obstacle on action acce5f5000019_88229f0781a3b2fc: “browser.wait_for: the awaited state was not reached within 10.0 s”; next: “alternative http.request finished with status ok” (records: ob-0000000829)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “wrong_site_assumption” (basis: ob-0000000829)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000829)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000829)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000829)
- [FACT] Obstacle on action acce5f5000022_3d9b4dfaf4e13126: “browser.read: resource: max_decisions exhausted (used 10 incl. reserved, requested 1, limit 10)” (records: ob-0000001044)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “resource_limit” (basis: ob-0000001044)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000001044)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000001044)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000001044)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 0.929; 100% within one and 100% within two predictive standard deviations (n=9) (records: pred-0000000103, pred-0000000210, pred-0000000315, pred-0000000514, pred-0000000520, pred-0000000624, … +3 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000001044)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000005, exp-0000001041)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: browser.click 1/5, http.get 1/5, browser.select_tab 1/5, browser.open_tab 1/5, browser.screenshot 1/5; second half: http.request 2/5, browser.scroll 1/5, browser.wait_for 1/5, browser.read 1/5 (total-variation distance 1.00) (records: dec-0000000087, dec-0000000499, dec-0000000610, dec-0000001030)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 1.00 ≥ 0.25); the records do not say why (basis: dec-0000000087, dec-0000000499, dec-0000000610, dec-0000001030)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000410, ob-0000000829)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 15 of 16 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 5/10, heads 5/10 (records: lu-0000000197, lu-0000000301, lu-0000000302, lu-0000000303, lu-0000000409, lu-0000000505, … +9 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.08343498642591474}, weight change {}, losses {'surprise': 1.0825699510125164} (records: lu-0000001043)
- [FACT] Mean absolute error of resolved predictions: 0.735 over the earlier half, 1.08 over the later half (records: pred-0000000103, pred-0000000210, pred-0000000315, pred-0000000520, pred-0000000624, pred-0000000736)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 11 skipped (zero_advantage: all 8 query utilities equal their baselines (1 distinct utility… 2/11, zero_advantage: all 12 query utilities equal their baselines (1 distinct utilit… 2/11, zero_advantage: all 16 query utilities equal their baselines (1 distinct utilit… 2/11, zero_advantage: all 11 query utilities equal their baselines (1 distinct utilit… 1/11, zero_advantage: all 12 query utilities equal their baselines (1 distinct utilit… 1/11, zero_advantage: all 15 query utilities equal their baselines (1 distinct utilit… 1/11); latest bootstrap mix 1.0 (records: mu-0000000094, mu-0000000198, mu-0000000305, mu-0000000411, mu-0000000506, mu-0000000618, … +5 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001046)
- [FACT] Record counts — decisions 10, experiments 2, resolved predictions 9, learning updates 16, meta updates 11, obstacles 3 (records: run directory)
