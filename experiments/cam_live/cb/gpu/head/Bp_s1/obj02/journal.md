# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `Bp-CU-record_item-1-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Increase the number of items recorded by the records application to 4.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001052)
- [FACT] Latest independently verified result: status pending, value 3 against target 4, uncertainty 0; excluded: none. 11 signed verifications so far (records: ev-0000001045)
- [FACT] Secondary measurement (kept apart from the objective): secondary.time_elapsed_s = 216.197 s (records: ev-0000001045)
- [FACT] Resources used: duration_s 227.803 of 7200; money 0 of 1; compute_s 224.733 (no limit set); max_external_actions 7 of 101; max_decisions 10 of 10 (records: state.json)

## 2. What it has attempted
- [FACT] 10 decisions recorded (by data provenance: staging 10); chosen operations: browser.open_tab 7/10, browser.select_tab 3/10 (records: dec-0000000090, dec-0000001036)
- [FACT] operation “browser.open_tab” chosen 7 time(s) (records: dec-0000000197, dec-0000000409, dec-0000000507, dec-0000000620, dec-0000000715, dec-0000000827, … +1 more)
- [FACT] operation “browser.select_tab” chosen 3 time(s) (records: dec-0000000090, dec-0000000295, dec-0000001036)
- [FACT] 4 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000005, exp-0000000006, exp-0000000007, exp-0000000008)

## 3. What succeeded
- [FACT] 7 executed action(s) finished with status ok: browser.open_tab 7/7 (records: ev-0000000201, ev-0000000413, ev-0000000510, ev-0000000623, ev-0000000718, ev-0000000830, … +1 more)
- [FACT] 7 delayed outcome(s) matured for “browser.open_tab” actions: total 21, mean 3, range 3–3 (7 measured by the verifier) (records: ev-0000000310, ev-0000000521, ev-0000000535, ev-0000000728, ev-0000000738, ev-0000000941, … +1 more)
- [FACT] 2 delayed outcome(s) matured for “browser.select_tab” actions: total 6, mean 3, range 3–3 (2 measured by the verifier) (records: ev-0000000106, ev-0000000322)

## 4. What failed
- [FACT] 3 action(s) did not complete: failed/invalid_arguments 2/3, denied/resource_limit 1/3 (records: ev-0000000093, ev-0000000298, ev-0000001038)
- [FACT] 3 obstacle record(s): technical 2/3, resource 1/3 (records: ob-0000000206, ob-0000000418, ob-0000001049)
- [FACT] Obstacle on action a44f987000011_f1b9a61600d158d2: “browser.select_tab: no such tab 'obs_95b76d9371344924'”; next: “alternative browser.open_tab finished with status ok” (records: ob-0000000206)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “invalid_arguments” (basis: ob-0000000206)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000206)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000206)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “page_changed” (basis: ob-0000000206)
- [FACT] Obstacle on action a44f987000013_ee64f91a5f0ffbd7: “browser.select_tab: no such tab 'http://127.0.0.1:41581/'”; next: “alternative browser.open_tab finished with status ok” (records: ob-0000000418)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “invalid_arguments” (basis: ob-0000000418)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000418)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000418)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “page_changed” (basis: ob-0000000418)
- [FACT] Obstacle on action a44f987000020_ee64f91a5f0ffbd7: “browser.select_tab: resource: max_decisions exhausted (used 10 incl. reserved, requested 1, limit 10)” (records: ob-0000001049)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.21428571428571427): “invalid_arguments” (basis: ob-0000001049)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.14285714285714285): “resource_limit” (basis: ob-0000001049)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000001049)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “visual_grounding” (basis: ob-0000001049)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 0.637; 100% within one and 100% within two predictive standard deviations (n=9) (records: pred-0000000107, pred-0000000311, pred-0000000323, pred-0000000522, pred-0000000536, pred-0000000729, … +3 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000001049)
- [FACT] 4 experiment(s) have no assessment by the learner yet (records: exp-0000000005, exp-0000000006, exp-0000000007, exp-0000000008)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: browser.open_tab 3/5, browser.select_tab 2/5; second half: browser.open_tab 4/5, browser.select_tab 1/5 (total-variation distance 0.20) (records: dec-0000000090, dec-0000000507, dec-0000000620, dec-0000001036)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000206, ob-0000000418)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 18 of 19 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 7/15, experiential 7/15, semantic_adapters 1/15 (records: lu-0000000098, lu-0000000205, lu-0000000302, lu-0000000303, lu-0000000417, lu-0000000513, … +12 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.10318835675021469}, weight change {}, losses {'surprise': 1.0457900095459158} (records: lu-0000001048)
- [FACT] Mean absolute error of resolved predictions: 0.971 over the earlier half, 0.369 over the later half (records: pred-0000000107, pred-0000000311, pred-0000000323, pred-0000000536, pred-0000000729, pred-0000000739)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000098, lu-0000000205, lu-0000000302, lu-0000000303, pred-0000000536, pred-0000000729)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 11 skipped (zero_advantage: all 8 query utilities equal their baselines (1 distinct utility… 3/11, zero_advantage: all 12 query utilities equal their baselines (1 distinct utilit… 3/11, zero_advantage: all 16 query utilities equal their baselines (1 distinct utilit… 2/11, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/11, zero_advantage: all 8 query utilities equal their baselines (1 distinct utility… 1/11, zero_advantage: all 12 query utilities equal their baselines (1 distinct utilit… 1/11); latest bootstrap mix 1.0 (records: mu-0000000100, mu-0000000207, mu-0000000305, mu-0000000419, mu-0000000516, mu-0000000627, … +5 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001051)
- [FACT] Record counts — decisions 10, experiments 4, resolved predictions 9, learning updates 19, meta updates 11, obstacles 3 (records: run directory)
