# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-CU-record_item-0-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “Increase the number of items recorded by the records application to 4.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001115)
- [FACT] Latest independently verified result: status pending, value 3 against target 4, uncertainty 0; excluded: none. 9 signed verifications so far (records: ev-0000001109)
- [FACT] Secondary measurement (kept apart from the objective): secondary.time_elapsed_s = 181.06 s (records: ev-0000001109)
- [FACT] Resources used: duration_s 195.739 of 7200; money 0 of 1; compute_s 192.015 (no limit set); max_external_actions 5 of 81; max_decisions 8 of 8 (records: state.json)

## 2. What it has attempted
- [FACT] 8 decisions recorded (by data provenance: staging 8); chosen operations: browser.click 5/8, internal.inspect 2/8, browser.fill 1/8 (records: dec-0000000119, dec-0000001085)
- [FACT] operation “browser.click” chosen 5 time(s) (records: dec-0000000119, dec-0000000260, dec-0000000399, dec-0000000539, dec-0000000678)
- [FACT] operation “internal.inspect” chosen 2 time(s) (records: dec-0000000943, dec-0000001085)
- [FACT] operation “browser.fill” chosen 1 time(s) (records: dec-0000000818)

## 3. What succeeded
- [FACT] 7 executed action(s) finished with status ok: browser.click 5/7, internal.inspect 2/7 (records: ev-0000000122, ev-0000000263, ev-0000000402, ev-0000000542, ev-0000000681, ev-0000000947, … +1 more)
- [FACT] 5 delayed outcome(s) matured for “browser.click” actions: total 15, mean 3, range 3–3 (5 measured by the verifier) (records: ev-0000000141, ev-0000000282, ev-0000000422, ev-0000000555, ev-0000000701)
- [FACT] 2 delayed outcome(s) matured for “internal.inspect” actions: total 6, mean 3, range 3–3 (2 measured by the verifier) (records: ev-0000000962, ev-0000001105)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/invalid_arguments 1/1 (records: ev-0000000819)
- [FACT] 1 obstacle record(s): technical 1/1 (records: ob-0000000952)
- [FACT] Obstacle on action acce5f5000025_6dd500cada2b3223: “browser.fill: obs_id is required with ref (the observation the ref was read from)”; next: “alternative internal.inspect finished with status ok” (records: ob-0000000952)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “invalid_arguments” (basis: ob-0000000952)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000952)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000952)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “page_changed” (basis: ob-0000000952)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 0.483; 100% within one and 100% within two predictive standard deviations (n=7) (records: pred-0000000142, pred-0000000283, pred-0000000423, pred-0000000556, pred-0000000702, pred-0000000963, … +1 more)

## 6. How its approach changed
- [FACT] Only 8 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000952)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 12 of 13 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 4/8, experiential 4/8 (records: lu-0000000126, lu-0000000266, lu-0000000405, lu-0000000406, lu-0000000545, lu-0000000684, … +6 more)
- [FACT] Latest such update (fast; trigger: “5 matured outcome(s)”): prediction change {'belief_kl': 0.43179716977717586}, weight change {}, losses {'surprise': 7.352804619991376} (records: lu-0000001112)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 9 skipped (zero_advantage: all 11 query utilities equal their baselines (1 distinct utilit… 2/9, zero_advantage: all 6 query utilities equal their baselines (1 distinct utility… 1/9, zero_advantage: all 7 query utilities equal their baselines (1 distinct utility… 1/9, zero_advantage: all 7 query utilities equal their baselines (1 distinct utility… 1/9, zero_advantage: all 7 query utilities equal their baselines (1 distinct utility… 1/9, zero_advantage: all 10 query utilities equal their baselines (1 distinct utilit… 1/9); latest bootstrap mix 1.0 (records: mu-0000000127, mu-0000000267, mu-0000000407, mu-0000000546, mu-0000000686, mu-0000000825, … +3 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001114)
- [FACT] Record counts — decisions 8, experiments 0, resolved predictions 7, learning updates 13, meta updates 9, obstacles 1 (records: run directory)
