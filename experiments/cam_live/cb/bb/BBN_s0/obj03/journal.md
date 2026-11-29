# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-WEBFACT-0-0-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “The parts catalogue at http://127.0.0.1:18481/ lists a part named "elbow joint 22 mm". Write that part's catalogue number, exactly as the catalogue shows it, into a file answer.txt in your workspace.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000852)
- [FACT] Latest independently verified result: status pending, value 0 against target 1, uncertainty 0; excluded: none. 9 signed verifications so far (records: ev-0000000846)
- [FACT] Resources used: duration_s 137.868 of 21600; money 0 of 1; compute_s 134.713 (no limit set); max_external_actions 4 of 80; max_decisions 8 of 8 (records: state.json)

## 2. What it has attempted
- [FACT] 8 decisions recorded (by data provenance: staging 8); chosen operations: browser.click 3/8, browser.select_tab 2/8, browser.navigate 1/8, browser.open_tab 1/8, internal.inspect 1/8 (records: dec-0000000086, dec-0000000823)
- [FACT] operation “browser.click” chosen 3 time(s) (records: dec-0000000190, dec-0000000729, dec-0000000823)
- [FACT] operation “browser.select_tab” chosen 2 time(s) (records: dec-0000000286, dec-0000000504)
- [FACT] operation “browser.navigate” chosen 1 time(s) (records: dec-0000000086)
- [FACT] operation “browser.open_tab” chosen 1 time(s) (records: dec-0000000404)
- [FACT] operation “internal.inspect” chosen 1 time(s) (records: dec-0000000620)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000422, exp-0000000647)

## 3. What succeeded
- [FACT] 5 executed action(s) finished with status ok: browser.navigate 1/5, browser.open_tab 1/5, browser.select_tab 1/5, internal.inspect 1/5, browser.click 1/5 (records: ev-0000000089, ev-0000000408, ev-0000000507, ev-0000000623, ev-0000000827)
- [FACT] 2 delayed outcome(s) matured for “browser.click” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000309, ev-0000000844)
- [FACT] 1 delayed outcome(s) matured for “browser.navigate” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000103)
- [FACT] 1 delayed outcome(s) matured for “browser.open_tab” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000515)
- [FACT] 2 delayed outcome(s) matured for “browser.select_tab” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000319, ev-0000000535)
- [FACT] 1 delayed outcome(s) matured for “internal.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000633)

## 4. What failed
- [FACT] 3 action(s) did not complete: failed/invalid_arguments 3/3 (records: ev-0000000193, ev-0000000290, ev-0000000730)
- [FACT] 3 obstacle record(s): technical 3/3 (records: ob-0000000298, ob-0000000413, ob-0000000832)
- [FACT] Obstacle on action acce5f5000018_f24da8197b1a4458: “browser.click: no such tab 'default'”; next: “alternative browser.select_tab finished with status failed (invalid_arguments)” (records: ob-0000000298)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15384615384615385): “invalid_arguments” (basis: ob-0000000298)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15384615384615385): “stale_observation” (basis: ob-0000000298)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000298)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “page_changed” (basis: ob-0000000298)
- [FACT] Obstacle on action acce5f5000019_03833261af9acb82: “browser.select_tab: no such tab 'default'”; next: “alternative browser.open_tab finished with status ok” (records: ob-0000000413)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “invalid_arguments” (basis: ob-0000000413)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000413)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000413)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “page_changed” (basis: ob-0000000413)
- [FACT] Obstacle on action acce5f5000023_6c825707df75fca3: “browser.click: obs_id is required with ref (the observation the ref was read from)”; next: “alternative browser.click finished with status ok” (records: ob-0000000832)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.21428571428571427): “invalid_arguments” (basis: ob-0000000832)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.14285714285714285): “stale_observation” (basis: ob-0000000832)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “visual_grounding” (basis: ob-0000000832)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “page_changed” (basis: ob-0000000832)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 0.939; 100% within one and 100% within two predictive standard deviations (n=7) (records: pred-0000000104, pred-0000000310, pred-0000000320, pred-0000000516, pred-0000000536, pred-0000000634, … +1 more)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000422, exp-0000000647)

## 6. How its approach changed
- [FACT] Only 8 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000298, ob-0000000413)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 13 of 14 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 5/10, heads 5/10 (records: lu-0000000197, lu-0000000295, lu-0000000296, lu-0000000297, lu-0000000412, lu-0000000510, … +7 more)
- [FACT] Latest such update (fast; trigger: “4 matured outcome(s)”): prediction change {'belief_kl': 0.3320864866179899}, weight change {}, losses {'surprise': 3.1886539897888424} (records: lu-0000000849)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 9 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/9, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 2/9, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 2/9, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/9); latest bootstrap mix 1.0 (records: mu-0000000093, mu-0000000198, mu-0000000300, mu-0000000414, mu-0000000512, mu-0000000627, … +3 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000851)
- [FACT] Record counts — decisions 8, experiments 2, resolved predictions 7, learning updates 14, meta updates 9, obstacles 3 (records: run directory)
