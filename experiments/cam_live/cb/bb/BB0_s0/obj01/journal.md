# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-CU-record_item-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Increase the number of items recorded by the records application to 4.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000856)
- [FACT] Latest independently verified result: status pending, value 3 against target 4, uncertainty 0; excluded: none. 9 signed verifications so far (records: ev-0000000849)
- [FACT] Secondary measurement (kept apart from the objective): secondary.time_elapsed_s = 110.974 s (records: ev-0000000849)
- [FACT] Resources used: duration_s 119.976 of 7200; money 0 of 1; compute_s 117.24 (no limit set); max_external_actions 4 of 81; max_decisions 8 of 8 (records: state.json)

## 2. What it has attempted
- [FACT] 8 decisions recorded (by data provenance: staging 8); chosen operations: browser.navigate 2/8, browser.open_tab 2/8, browser.select_tab 2/8, browser.select_option 1/8, internal.note 1/8 (records: dec-0000000089, dec-0000000837)
- [FACT] operation “browser.navigate” chosen 2 time(s) (records: dec-0000000089, dec-0000000627)
- [FACT] operation “browser.open_tab” chosen 2 time(s) (records: dec-0000000194, dec-0000000723)
- [FACT] operation “browser.select_tab” chosen 2 time(s) (records: dec-0000000405, dec-0000000837)
- [FACT] operation “browser.select_option” chosen 1 time(s) (records: dec-0000000301)
- [FACT] operation “internal.note” chosen 1 time(s) (records: dec-0000000514)
- [FACT] 3 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000006, exp-0000000007, exp-0000000545)

## 3. What succeeded
- [FACT] 3 executed action(s) finished with status ok: browser.open_tab 2/3, internal.note 1/3 (records: ev-0000000198, ev-0000000518, ev-0000000727)
- [FACT] 2 delayed outcome(s) matured for “browser.navigate” actions: total 6, mean 3, range 3–3 (2 measured by the verifier) (records: ev-0000000103, ev-0000000740)
- [FACT] 2 delayed outcome(s) matured for “browser.open_tab” actions: total 6, mean 3, range 3–3 (2 measured by the verifier) (records: ev-0000000210, ev-0000000746)
- [FACT] 1 delayed outcome(s) matured for “browser.select_option” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000318)
- [FACT] 1 delayed outcome(s) matured for “browser.select_tab” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000423)
- [FACT] 1 delayed outcome(s) matured for “internal.note” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000540)

## 4. What failed
- [FACT] 5 action(s) did not complete: failed/invalid_arguments 4/5, denied/resource_limit 1/5 (records: ev-0000000092, ev-0000000304, ev-0000000409, ev-0000000630, ev-0000000839)
- [FACT] 5 obstacle record(s): technical 4/5, resource 1/5 (records: ob-0000000204, ob-0000000416, ob-0000000524, ob-0000000732, ob-0000000853)
- [FACT] Obstacle on action acce5f5000008_e890816dfbb831f7: “browser.navigate: no such tab 'current'”; next: “alternative browser.open_tab finished with status ok” (records: ob-0000000204)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “invalid_arguments” (basis: ob-0000000204)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000204)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000204)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “page_changed” (basis: ob-0000000204)
- [FACT] Obstacle on action acce5f5000010_928722e43de8ee15: “browser.select_option: no such tab 'new'”; next: “alternative browser.select_tab finished with status failed (invalid_arguments)” (records: ob-0000000416)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “invalid_arguments” (basis: ob-0000000416)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000416)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000416)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “page_changed” (basis: ob-0000000416)
- [FACT] Obstacle on action acce5f5000011_598efe60e7f12b24: “browser.select_tab: no such tab 'new'”; next: “alternative internal.note finished with status ok” (records: ob-0000000524)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “invalid_arguments” (basis: ob-0000000524)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000524)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000524)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “page_changed” (basis: ob-0000000524)
- [FACT] Obstacle on action acce5f5000013_40fcee6d452cdb45: “browser.navigate: no such tab 'new'”; next: “alternative browser.open_tab finished with status ok” (records: ob-0000000732)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “invalid_arguments” (basis: ob-0000000732)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000732)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000732)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “page_changed” (basis: ob-0000000732)
- [FACT] Obstacle on action acce5f5000015_598efe60e7f12b24: “browser.select_tab: resource: max_decisions exhausted (used 8 incl. reserved, requested 1, limit 8)” (records: ob-0000000853)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15384615384615385): “invalid_arguments” (basis: ob-0000000853)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15384615384615385): “resource_limit” (basis: ob-0000000853)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000853)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000853)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 0.572; 100% within one and 100% within two predictive standard deviations (n=7) (records: pred-0000000104, pred-0000000211, pred-0000000319, pred-0000000424, pred-0000000541, pred-0000000741, … +1 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000000853)
- [FACT] 3 experiment(s) have no assessment by the learner yet (records: exp-0000000006, exp-0000000007, exp-0000000545)

## 6. How its approach changed
- [FACT] Only 8 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)
- [FACT] After 4 obstacle(s) the next chosen action used a different operation (records: ob-0000000204, ob-0000000416, ob-0000000524, ob-0000000732)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 13 of 14 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 5/10, heads 5/10 (records: lu-0000000202, lu-0000000203, lu-0000000308, lu-0000000414, lu-0000000415, lu-0000000522, … +7 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.03865799130086926}, weight change {}, losses {'surprise': 0.5914132734718709} (records: lu-0000000852)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 9 skipped (insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 2/9, zero_advantage: all 7 query utilities equal their baselines (1 distinct utility… 2/9, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/9); latest bootstrap mix 1.0 (records: mu-0000000097, mu-0000000205, mu-0000000309, mu-0000000418, mu-0000000525, mu-0000000635, … +3 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000855)
- [FACT] Record counts — decisions 8, experiments 3, resolved predictions 7, learning updates 14, meta updates 9, obstacles 5 (records: run directory)
