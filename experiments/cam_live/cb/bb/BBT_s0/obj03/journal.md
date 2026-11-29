# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-WEBFACT-0-0-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “The parts catalogue at http://127.0.0.1:18481/ lists a part named "elbow joint 22 mm". Write that part's catalogue number, exactly as the catalogue shows it, into a file answer.txt in your workspace.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000857)
- [FACT] Latest independently verified result: status pending, value 0 against target 1, uncertainty 0; excluded: none. 9 signed verifications so far (records: ev-0000000850)
- [FACT] Resources used: duration_s 147.553 of 21600; money 0 of 1; compute_s 144.119 (no limit set); max_external_actions 4 of 80; max_decisions 8 of 8 (records: state.json)

## 2. What it has attempted
- [FACT] 8 decisions recorded (by data provenance: staging 8); chosen operations: browser.click 2/8, browser.read 2/8, browser.navigate 1/8, browser.open_tab 1/8, sandbox.list_files 1/8, browser.select_tab 1/8 (records: dec-0000000087, dec-0000000826)
- [FACT] operation “browser.click” chosen 2 time(s) (records: dec-0000000408, dec-0000000512)
- [FACT] operation “browser.read” chosen 2 time(s) (records: dec-0000000616, dec-0000000826)
- [FACT] operation “browser.navigate” chosen 1 time(s) (records: dec-0000000087)
- [FACT] operation “browser.open_tab” chosen 1 time(s) (records: dec-0000000192)
- [FACT] operation “sandbox.list_files” chosen 1 time(s) (records: dec-0000000299)
- [FACT] operation “browser.select_tab” chosen 1 time(s) (records: dec-0000000720)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000005, exp-0000000326)

## 3. What succeeded
- [FACT] 5 executed action(s) finished with status ok: browser.click 2/5, browser.open_tab 1/5, sandbox.list_files 1/5, browser.select_tab 1/5 (records: ev-0000000196, ev-0000000302, ev-0000000411, ev-0000000515, ev-0000000724)
- [FACT] 2 delayed outcome(s) matured for “browser.click” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000421, ev-0000000527)
- [FACT] 1 delayed outcome(s) matured for “browser.navigate” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000105)
- [FACT] 1 delayed outcome(s) matured for “browser.open_tab” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000212)
- [FACT] 2 delayed outcome(s) matured for “browser.read” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000629, ev-0000000848)
- [FACT] 1 delayed outcome(s) matured for “browser.select_tab” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000741)
- [FACT] 1 delayed outcome(s) matured for “sandbox.list_files” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000321)

## 4. What failed
- [FACT] 3 action(s) did not complete: failed/page_changed 2/3, failed/invalid_arguments 1/3 (records: ev-0000000090, ev-0000000619, ev-0000000829)
- [FACT] 3 obstacle record(s): technical 3/3 (records: ob-0000000202, ob-0000000729, ob-0000000854)
- [FACT] Obstacle on action acce5f5000024_787b88a6e6c95cc9: “browser.navigate: no such tab 'default'”; next: “alternative browser.open_tab finished with status ok” (records: ob-0000000202)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “invalid_arguments” (basis: ob-0000000202)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000202)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000202)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “page_changed” (basis: ob-0000000202)
- [FACT] Obstacle on action acce5f5000029_c2e26485e5cb63ff: “browser.read: no visible element for role=None name=None selector='page text' (tried css)”; next: “alternative browser.select_tab finished with status ok” (records: ob-0000000729)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “page_changed” (basis: ob-0000000729)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000729)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000729)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000729)
- [FACT] Obstacle on action acce5f5000031_c2e26485e5cb63ff: “browser.read: no visible element for role=None name=None selector='page text' (tried css)” (records: ob-0000000854)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “page_changed” (basis: ob-0000000854)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000000854)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000854)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000854)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 1.14; 100% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000106, pred-0000000213, pred-0000000322, pred-0000000422, pred-0000000528, pred-0000000630, … +2 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000000854)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000005, exp-0000000326)

## 6. How its approach changed
- [FACT] Only 8 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000202, ob-0000000729)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 13 of 14 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 5/10, heads 5/10 (records: lu-0000000200, lu-0000000201, lu-0000000305, lu-0000000414, lu-0000000415, lu-0000000518, … +7 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.07767881904367986}, weight change {}, losses {'surprise': 0.9676970414572321} (records: lu-0000000853)
- [FACT] Mean absolute error of resolved predictions: 1.25 over the earlier half, 1.03 over the later half (records: pred-0000000106, pred-0000000213, pred-0000000322, pred-0000000528, pred-0000000630, pred-0000000742)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000200, lu-0000000201, lu-0000000305, lu-0000000414, pred-0000000528, pred-0000000630)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 9 skipped (zero_advantage: all 4 query utilities equal their baselines (1 distinct utility… 2/9, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/9, zero_advantage: all 8 query utilities equal their baselines (1 distinct utility… 1/9, zero_advantage: all 8 query utilities equal their baselines (1 distinct utility… 1/9, zero_advantage: all 8 query utilities equal their baselines (1 distinct utility… 1/9); latest bootstrap mix 1.0 (records: mu-0000000095, mu-0000000203, mu-0000000306, mu-0000000416, mu-0000000520, mu-0000000624, … +3 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000856)
- [FACT] Record counts — decisions 8, experiments 2, resolved predictions 8, learning updates 14, meta updates 9, obstacles 3 (records: run directory)
