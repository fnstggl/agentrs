# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `obj_MECH_7_2_s0` (mode staging, data provenance staging) — records of this objective carry that provenance: “An unknown mechanism maps two numbers x and y in [-3, 3] to a value; the service http://127.0.0.1:33065/measure?x=..&y=.. returns the value for one pair. Write a Python file model.py in your workspace that defines predict(x: float, y: float) -> float. It is scored on pairs the service was never asked about (R^2 >= 0.9).” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001500)
- [FACT] Latest independently verified result: status pending, value 0 against target 0.9, uncertainty 0; excluded: none. 21 signed verifications so far (records: ev-0000001494)
- [FACT] Resources used: duration_s 549.869 of 21600; money 0 of 1; compute_s 543.768 (no limit set); max_external_actions 3 of 200; max_decisions 20 of 20 (records: state.json)

## 2. What it has attempted
- [FACT] 20 decisions recorded (by data provenance: staging 20); chosen operations: internal.inspect 8/20, sandbox.list_files 5/20, http.get 3/20, sandbox.write_file 3/20, sandbox.job_status 1/20 (records: dec-0000000056, dec-0000001474)
- [FACT] operation “internal.inspect” chosen 8 time(s) (records: dec-0000000056, dec-0000000357, dec-0000000430, dec-0000000578, dec-0000000952, dec-0000001026, … +2 more)
- [FACT] operation “sandbox.list_files” chosen 5 time(s) (records: dec-0000000283, dec-0000000651, dec-0000000725, dec-0000000872, dec-0000001250)
- [FACT] operation “http.get” chosen 3 time(s) (records: dec-0000000130, dec-0000000504, dec-0000001173)
- [FACT] operation “sandbox.write_file” chosen 3 time(s) (records: dec-0000000206, dec-0000001099, dec-0000001474)
- [FACT] operation “sandbox.job_status” chosen 1 time(s) (records: dec-0000000799)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000004, exp-0000000900)

## 3. What succeeded
- [FACT] 18 executed action(s) finished with status ok: internal.inspect 8/18, sandbox.list_files 5/18, sandbox.write_file 3/18, http.get 1/18, sandbox.job_status 1/18 (records: ev-0000000059, ev-0000000210, ev-0000000286, ev-0000000360, ev-0000000433, ev-0000000507, … +12 more)
- [FACT] 3 delayed outcome(s) matured for “http.get” actions: total 0, mean 0, range 0–0 (3 measured by the verifier) (records: ev-0000000151, ev-0000000521, ev-0000001195)
- [FACT] 8 delayed outcome(s) matured for “internal.inspect” actions: total 0, mean 0, range 0–0 (8 measured by the verifier) (records: ev-0000000075, ev-0000000371, ev-0000000449, ev-0000000590, ev-0000000965, ev-0000001042, … +2 more)
- [FACT] 1 delayed outcome(s) matured for “sandbox.job_status” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000815)
- [FACT] 5 delayed outcome(s) matured for “sandbox.list_files” actions: total 0, mean 0, range 0–0 (5 measured by the verifier) (records: ev-0000000302, ev-0000000666, ev-0000000742, ev-0000000889, ev-0000001271)
- [FACT] 3 delayed outcome(s) matured for “sandbox.write_file” actions: total 0, mean 0, range 0–0 (3 measured by the verifier) (records: ev-0000000228, ev-0000001114, ev-0000001486)

## 4. What failed
- [FACT] 2 action(s) did not complete: failed/wrong_site_assumption 2/2 (records: ev-0000000133, ev-0000001176)
- [FACT] 2 obstacle record(s): informational 2/2 (records: ob-0000000217, ob-0000001260)
- [FACT] Obstacle on action a82b1e4000022_68e7f4a692c6a85f: “http.get: HTTP 404 from GET /: {"error": "unknown path; use /measure?x=&y="}”; next: “alternative sandbox.write_file finished with status ok” (records: ob-0000000217)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “wrong_site_assumption” (basis: ob-0000000217)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000217)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000217)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000217)
- [FACT] Obstacle on action a82b1e4000036_68e7f4a692c6a85f: “http.get: HTTP 404 from GET /: {"error": "unknown path; use /measure?x=&y="}”; next: “alternative sandbox.list_files finished with status ok” (records: ob-0000001260)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “wrong_site_assumption” (basis: ob-0000001260)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000001260)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000001260)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000001260)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 20 registered prediction(s) have been resolved; mean absolute error 0.238; 100% within one and 100% within two predictive standard deviations (n=20) (records: pred-0000000076, pred-0000000152, pred-0000000229, pred-0000000303, pred-0000000372, pred-0000000450, … +14 more)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000004, exp-0000000900)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: internal.inspect 4/10, sandbox.list_files 3/10, http.get 2/10, sandbox.write_file 1/10; second half: internal.inspect 4/10, sandbox.list_files 2/10, sandbox.write_file 2/10, sandbox.job_status 1/10, http.get 1/10 (total-variation distance 0.20) (records: dec-0000000056, dec-0000000725, dec-0000000799, dec-0000001474)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000217, ob-0000001260)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 51 of 52 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 25/56, heads 25/56, semantic_adapters 6/56 (records: lu-0000000138, lu-0000000139, lu-0000000214, lu-0000000215, lu-0000000216, lu-0000000289, … +45 more)
- [FACT] Latest such update (fast; trigger: “5 matured outcome(s)”): prediction change {'belief_kl': 0.14540651985100425}, weight change {}, losses {'surprise': 2.8376617697973123} (records: lu-0000001497)
- [FACT] Mean absolute error of resolved predictions: 0.399 over the earlier half, 0.0759 over the later half (records: pred-0000000076, pred-0000000152, pred-0000000229, pred-0000000816, pred-0000000890, pred-0000000966)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000138, lu-0000000139, lu-0000000214, lu-0000000215, pred-0000000816, pred-0000000890)
- [FACT] Meta-learning of the reward function: 2 update(s) applied, 19 skipped (insufficient_independent_outcomes:1<4 8/19, insufficient_independent_outcomes:2<4 5/19, insufficient_independent_outcomes:3<4 4/19, no_supported_episode:effective_sample_size_too_small 2/19); latest bootstrap mix 1.0 (records: mu-0000000063, mu-0000000141, mu-0000000218, mu-0000000292, mu-0000000365, mu-0000000439, … +15 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001499)
- [FACT] Record counts — decisions 20, experiments 2, resolved predictions 20, learning updates 52, meta updates 21, obstacles 2 (records: run directory)
