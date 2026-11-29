# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-WEBFACT-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “The parts catalogue at http://127.0.0.1:18481/ lists a part named "elbow joint 22 mm". Write that part's catalogue number, exactly as the catalogue shows it, into a file answer.txt in your workspace.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit duration_s exhausted” (records: ev-0000000559)
- [FACT] Latest independently verified result: status pending, value 0 against target 1, uncertainty 0; excluded: none. 9 signed verifications so far (records: ev-0000000554)
- [FACT] Resources used: duration_s 21604.1 of 21600; money 0 of 1; compute_s 120.933 (no limit set); max_external_actions 4 of 80; max_decisions 5 of 8 (records: state.json)

## 2. What it has attempted
- [FACT] 5 decisions recorded (by data provenance: staging 5); chosen operations: http.get 2/5, browser.open_tab 1/5, browser.click 1/5, sandbox.write_file 1/5 (records: dec-0000000085, dec-0000000501)
- [FACT] operation “http.get” chosen 2 time(s) (records: dec-0000000289, dec-0000000501)
- [FACT] operation “browser.open_tab” chosen 1 time(s) (records: dec-0000000085)
- [FACT] operation “browser.click” chosen 1 time(s) (records: dec-0000000189)
- [FACT] operation “sandbox.write_file” chosen 1 time(s) (records: dec-0000000392)
- [FACT] 1 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000419)

## 3. What succeeded
- [FACT] 4 executed action(s) finished with status ok: browser.open_tab 1/4, browser.click 1/4, http.get 1/4, sandbox.write_file 1/4 (records: ev-0000000088, ev-0000000192, ev-0000000292, ev-0000000395)
- [FACT] 1 delayed outcome(s) matured for “browser.click” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000534)
- [FACT] 1 delayed outcome(s) matured for “browser.open_tab” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000104)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/wrong_site_assumption 1/1 (records: ev-0000000504)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000000548)
- [FACT] Obstacle on action acce5f5000008_7b92af3b5dc79587: “http.get: HTTP 404 from GET /: {"error": "unknown path; use /measure?x=&y="}” (records: ob-0000000548)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “wrong_site_assumption” (basis: ob-0000000548)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000548)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000548)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000548)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 2 registered prediction(s) have been resolved; mean absolute error 1.29; 100% within one and 100% within two predictive standard deviations (n=2) (records: pred-0000000105, pred-0000000535)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000000548)
- [FACT] 1 experiment(s) have no assessment by the learner yet (records: exp-0000000419)

## 6. How its approach changed
- [FACT] Only 5 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 8 of 9 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 3/6, heads 3/6 (records: lu-0000000195, lu-0000000295, lu-0000000296, lu-0000000398, lu-0000000399, lu-0000000509, … +2 more)
- [FACT] Latest such update (frequent; trigger: “matured_outcomes:4_independent/4_rows”): prediction change {'latent_b': 0.05059884488582611, 'latent_z': 0.07552636414766312, 'max_abs': 0.07552636414766312, 'policy_probs': 0.0023447852581739426}, weight change {'experiential': 0.1616220474243164, 'heads': 0.12647634744644165}, losses {'content': 0.9999999403953552, 'fast_prior': 2.6937921047210693, 'retention': 0.05546765774488449, 'rudder': 0.9850656986236572, 'world_model': 3.7955822944641113} (records: lu-0000000547)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 8 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 5/8, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/8, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 1/8); latest bootstrap mix 1.0 (records: mu-0000000092, mu-0000000196, mu-0000000297, mu-0000000400, mu-0000000510, mu-0000000529, … +2 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000558)
- [FACT] The process was restarted 1 time(s) and resumed from persisted state (records: ev-0000000204)
- [FACT] Record counts — decisions 5, experiments 1, resolved predictions 2, learning updates 9, meta updates 8, obstacles 1 (records: run directory)
