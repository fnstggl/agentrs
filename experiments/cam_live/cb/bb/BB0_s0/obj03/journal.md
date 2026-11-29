# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-WEBFACT-0-0-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “The parts catalogue at http://127.0.0.1:18481/ lists a part named "elbow joint 22 mm". Write that part's catalogue number, exactly as the catalogue shows it, into a file answer.txt in your workspace.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000863)
- [FACT] Latest independently verified result: status pending, value 0 against target 1, uncertainty 0; excluded: none. 9 signed verifications so far (records: ev-0000000857)
- [FACT] Resources used: duration_s 125.488 of 21600; money 0 of 1; compute_s 122.77 (no limit set); max_external_actions 4 of 80; max_decisions 8 of 8 (records: state.json)

## 2. What it has attempted
- [FACT] 8 decisions recorded (by data provenance: staging 8); chosen operations: browser.select_tab 3/8, internal.inspect 1/8, http.request 1/8, browser.navigate 1/8, browser.open_tab 1/8, browser.click 1/8 (records: dec-0000000086, dec-0000000837)
- [FACT] operation “browser.select_tab” chosen 3 time(s) (records: dec-0000000622, dec-0000000729, dec-0000000837)
- [FACT] operation “internal.inspect” chosen 1 time(s) (records: dec-0000000086)
- [FACT] operation “http.request” chosen 1 time(s) (records: dec-0000000195)
- [FACT] operation “browser.navigate” chosen 1 time(s) (records: dec-0000000291)
- [FACT] operation “browser.open_tab” chosen 1 time(s) (records: dec-0000000410)
- [FACT] operation “browser.click” chosen 1 time(s) (records: dec-0000000508)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000113, exp-0000000209)

## 3. What succeeded
- [FACT] 5 executed action(s) finished with status ok: browser.select_tab 2/5, internal.inspect 1/5, http.request 1/5, browser.open_tab 1/5 (records: ev-0000000089, ev-0000000198, ev-0000000414, ev-0000000733, ev-0000000840)
- [FACT] 1 delayed outcome(s) matured for “browser.click” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000531)
- [FACT] 1 delayed outcome(s) matured for “browser.navigate” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000323)
- [FACT] 1 delayed outcome(s) matured for “browser.open_tab” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000525)
- [FACT] 3 delayed outcome(s) matured for “browser.select_tab” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000644, ev-0000000746, ev-0000000853)
- [FACT] 1 delayed outcome(s) matured for “http.request” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000305)
- [FACT] 1 delayed outcome(s) matured for “internal.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000105)

## 4. What failed
- [FACT] 3 action(s) did not complete: failed/invalid_arguments 3/3 (records: ev-0000000294, ev-0000000511, ev-0000000626)
- [FACT] 3 obstacle record(s): technical 3/3 (records: ob-0000000419, ob-0000000632, ob-0000000740)
- [FACT] Obstacle on action acce5f5000019_7fb40ee7dfac341a: “browser.navigate: no such tab 'default'”; next: “alternative browser.open_tab finished with status ok” (records: ob-0000000419)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2857142857142857): “invalid_arguments” (basis: ob-0000000419)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000000419)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “visual_grounding” (basis: ob-0000000419)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “page_changed” (basis: ob-0000000419)
- [FACT] Obstacle on action acce5f5000021_46ab697bc183b659: “browser.click: no such tab 'default'”; next: “alternative browser.select_tab finished with status failed (invalid_arguments)” (records: ob-0000000632)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “invalid_arguments” (basis: ob-0000000632)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000632)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000632)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “page_changed” (basis: ob-0000000632)
- [FACT] Obstacle on action acce5f5000022_03833261af9acb82: “browser.select_tab: no such tab 'default'”; next: “alternative browser.select_tab finished with status ok” (records: ob-0000000740)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.21428571428571427): “invalid_arguments” (basis: ob-0000000740)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.14285714285714285): “resource_limit” (basis: ob-0000000740)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000000740)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “visual_grounding” (basis: ob-0000000740)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 0.797; 100% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000106, pred-0000000306, pred-0000000324, pred-0000000526, pred-0000000532, pred-0000000645, … +2 more)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000113, exp-0000000209)

## 6. How its approach changed
- [FACT] Only 8 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000419, ob-0000000632)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 13 of 14 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 5/10, heads 5/10 (records: lu-0000000201, lu-0000000298, lu-0000000299, lu-0000000300, lu-0000000418, lu-0000000515, … +7 more)
- [FACT] Latest such update (fast; trigger: “4 matured outcome(s)”): prediction change {'belief_kl': 0.43342613147428566}, weight change {}, losses {'surprise': 4.951739073318113} (records: lu-0000000860)
- [FACT] Mean absolute error of resolved predictions: 0.991 over the earlier half, 0.603 over the later half (records: pred-0000000106, pred-0000000306, pred-0000000324, pred-0000000532, pred-0000000645, pred-0000000747)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000201, lu-0000000298, lu-0000000299, lu-0000000300, pred-0000000532, pred-0000000645)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 9 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/9, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 2/9, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/9); latest bootstrap mix 1.0 (records: mu-0000000093, mu-0000000202, mu-0000000302, mu-0000000420, mu-0000000518, mu-0000000633, … +3 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000862)
- [FACT] Record counts — decisions 8, experiments 2, resolved predictions 8, learning updates 14, meta updates 9, obstacles 3 (records: run directory)
