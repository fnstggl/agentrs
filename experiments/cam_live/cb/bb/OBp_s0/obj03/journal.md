# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-CU-record_item-0-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “Increase the number of items recorded by the records application to 4.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001115)
- [FACT] Latest independently verified result: status pending, value 3 against target 4, uncertainty 0; excluded: none. 9 signed verifications so far (records: ev-0000001108)
- [FACT] Secondary measurement (kept apart from the objective): secondary.time_elapsed_s = 157.859 s (records: ev-0000001108)
- [FACT] Resources used: duration_s 170.598 of 7200; money 0 of 1; compute_s 166.789 (no limit set); max_external_actions 4 of 81; max_decisions 8 of 8 (records: state.json)

## 2. What it has attempted
- [FACT] 8 decisions recorded (by data provenance: staging 8); chosen operations: browser.click 4/8, browser.fill 3/8, browser.download 1/8 (records: dec-0000000121, dec-0000001099)
- [FACT] operation “browser.click” chosen 4 time(s) (records: dec-0000000261, dec-0000000541, dec-0000000819, dec-0000001099)
- [FACT] operation “browser.fill” chosen 3 time(s) (records: dec-0000000400, dec-0000000680, dec-0000000959)
- [FACT] operation “browser.download” chosen 1 time(s) (records: dec-0000000121)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000006, exp-0000000007)

## 3. What succeeded
- [FACT] 7 executed action(s) finished with status ok: browser.click 3/7, browser.fill 3/7, browser.download 1/7 (records: ev-0000000124, ev-0000000264, ev-0000000403, ev-0000000544, ev-0000000683, ev-0000000822, … +1 more)
- [FACT] 3 delayed outcome(s) matured for “browser.click” actions: total 9, mean 3, range 3–3 (3 measured by the verifier) (records: ev-0000000283, ev-0000000557, ev-0000000838)
- [FACT] 1 delayed outcome(s) matured for “browser.download” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000142)
- [FACT] 3 delayed outcome(s) matured for “browser.fill” actions: total 9, mean 3, range 3–3 (3 measured by the verifier) (records: ev-0000000420, ev-0000000696, ev-0000000980)

## 4. What failed
- [FACT] 1 action(s) did not complete: denied/resource_limit 1/1 (records: ev-0000001101)
- [FACT] 1 obstacle record(s): resource 1/1 (records: ob-0000001112)
- [FACT] Obstacle on action acce5f5000021_ec22dbecfa82e926: “browser.click: resource: max_decisions exhausted (used 8 incl. reserved, requested 1, limit 8)” (records: ob-0000001112)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “resource_limit” (basis: ob-0000001112)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000001112)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000001112)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000001112)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 0.472; 100% within one and 100% within two predictive standard deviations (n=7) (records: pred-0000000143, pred-0000000284, pred-0000000421, pred-0000000558, pred-0000000697, pred-0000000839, … +1 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000001112)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000006, exp-0000000007)

## 6. How its approach changed
- [FACT] Only 8 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 12 of 13 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 4/8, heads 4/8 (records: lu-0000000267, lu-0000000406, lu-0000000407, lu-0000000408, lu-0000000547, lu-0000000686, … +6 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.1410351341723932}, weight change {}, losses {'surprise': 1.5038218158196004} (records: lu-0000001111)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 9 skipped (insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/9, zero_advantage: all 8 query utilities equal their baselines (1 distinct utility… 2/9, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 1/9); latest bootstrap mix 1.0 (records: mu-0000000128, mu-0000000268, mu-0000000409, mu-0000000548, mu-0000000687, mu-0000000827, … +3 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001114)
- [FACT] Record counts — decisions 8, experiments 2, resolved predictions 7, learning updates 13, meta updates 9, obstacles 1 (records: run directory)
