# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `obj_MECH_7_2_s1` (mode staging, data provenance staging) — records of this objective carry that provenance: “An unknown mechanism maps two numbers x and y in [-3, 3] to a value; the service http://127.0.0.1:39665/measure?x=..&y=.. returns the value for one pair. Write a Python file model.py in your workspace that defines predict(x: float, y: float) -> float. It is scored on pairs the service was never asked about (R^2 >= 0.9).” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001521)
- [FACT] Latest independently verified result: status pending, value 0 against target 0.9, uncertainty 0; excluded: none. 21 signed verifications so far (records: ev-0000001515)
- [FACT] Resources used: duration_s 586.563 of 21600; money 0 of 1; compute_s 581.214 (no limit set); max_external_actions 7 of 200; max_decisions 20 of 20 (records: state.json)

## 2. What it has attempted
- [FACT] 20 decisions recorded (by data provenance: staging 20); chosen operations: internal.inspect 6/20, http.get 4/20, sandbox.write_file 3/20, http.request 3/20, sandbox.list_files 2/20, wait 1/20 (records: dec-0000000056, dec-0000001494)
- [FACT] operation “internal.inspect” chosen 6 time(s) (records: dec-0000000056, dec-0000000278, dec-0000000352, dec-0000000671, dec-0000000892, dec-0000001421)
- [FACT] operation “http.get” chosen 4 time(s) (records: dec-0000000744, dec-0000001025, dec-0000001264, dec-0000001344)
- [FACT] operation “sandbox.write_file” chosen 3 time(s) (records: dec-0000000205, dec-0000000588, dec-0000001112)
- [FACT] operation “http.request” chosen 3 time(s) (records: dec-0000000426, dec-0000000508, dec-0000001189)
- [FACT] operation “sandbox.list_files” chosen 2 time(s) (records: dec-0000000131, dec-0000000818)
- [FACT] operation “wait” chosen 1 time(s) (records: dec-0000000965)
- [FACT] operation “internal.request_operator” chosen 1 time(s) (records: dec-0000001494)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000456, exp-0000000619)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: internal.inspect 6/14, sandbox.write_file 3/14, sandbox.list_files 2/14, http.get 2/14, internal.request_operator 1/14 (records: ev-0000000059, ev-0000000134, ev-0000000208, ev-0000000281, ev-0000000355, ev-0000000592, … +8 more)
- [FACT] 4 delayed outcome(s) matured for “http.get” actions: total 0, mean 0, range 0–0 (4 measured by the verifier) (records: ev-0000000757, ev-0000001051, ev-0000001287, ev-0000001364)
- [FACT] 3 delayed outcome(s) matured for “http.request” actions: total 0, mean 0, range 0–0 (3 measured by the verifier) (records: ev-0000000442, ev-0000000529, ev-0000001205)
- [FACT] 6 delayed outcome(s) matured for “internal.inspect” actions: total 0, mean 0, range 0–0 (6 measured by the verifier) (records: ev-0000000076, ev-0000000291, ev-0000000365, ev-0000000683, ev-0000000910, ev-0000001435)
- [FACT] 1 delayed outcome(s) matured for “internal.request_operator” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000001513)
- [FACT] 2 delayed outcome(s) matured for “sandbox.list_files” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000000146, ev-0000000833)
- [FACT] 3 delayed outcome(s) matured for “sandbox.write_file” actions: total 0, mean 0, range 0–0 (3 measured by the verifier) (records: ev-0000000223, ev-0000000608, ev-0000001132)
- [FACT] 1 delayed outcome(s) matured for “wait” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000001047)

## 4. What failed
- [FACT] 5 action(s) did not complete: failed/wrong_site_assumption 5/5 (records: ev-0000000429, ev-0000000512, ev-0000001028, ev-0000001192, ev-0000001268)
- [FACT] 5 obstacle record(s): informational 5/5 (records: ob-0000000521, ob-0000000599, ob-0000001123, ob-0000001277, ob-0000001355)
- [FACT] Obstacle on action aaad5b7000016_906e6f9d0be5e5e6: “http.request: HTTP 404 from GET /: {"error": "unknown path; use /measure?x=&y="}”; next: “alternative http.request finished with status failed (wrong_site_assumption)” (records: ob-0000000521)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “wrong_site_assumption” (basis: ob-0000000521)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000521)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000521)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000521)
- [FACT] Obstacle on action aaad5b7000017_654b0e8c93885818: “http.request: HTTP 404 from GET /: {"error": "unknown path; use /measure?x=&y="}”; next: “alternative sandbox.write_file finished with status ok” (records: ob-0000000599)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “wrong_site_assumption” (basis: ob-0000000599)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000000599)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000599)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000599)
- [FACT] Obstacle on action aaad5b7000024_8765078c5d1da7c7: “http.get: HTTP 404 from GET /: {"error": "unknown path; use /measure?x=&y="}”; next: “alternative sandbox.write_file finished with status ok” (records: ob-0000001123)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “wrong_site_assumption” (basis: ob-0000001123)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000001123)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000001123)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000001123)
- [FACT] Obstacle on action aaad5b7000026_654b0e8c93885818: “http.request: HTTP 404 from GET /: {"error": "unknown path; use /measure?x=&y="}”; next: “alternative http.get finished with status failed (wrong_site_assumption)” (records: ob-0000001277)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2857142857142857): “wrong_site_assumption” (basis: ob-0000001277)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “invalid_arguments” (basis: ob-0000001277)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000001277)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “visual_grounding” (basis: ob-0000001277)
- [FACT] Obstacle on action aaad5b7000027_8765078c5d1da7c7: “http.get: HTTP 404 from GET /: {"error": "unknown path; use /measure?x=&y="}”; next: “alternative http.get finished with status ok” (records: ob-0000001355)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “wrong_site_assumption” (basis: ob-0000001355)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000001355)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000001355)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000001355)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 20 registered prediction(s) have been resolved; mean absolute error 0.25; 100% within one and 100% within two predictive standard deviations (n=20) (records: pred-0000000077, pred-0000000147, pred-0000000224, pred-0000000292, pred-0000000366, pred-0000000443, … +14 more)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000456, exp-0000000619)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: internal.inspect 4/10, sandbox.write_file 2/10, http.request 2/10, sandbox.list_files 1/10, http.get 1/10; second half: http.get 3/10, internal.inspect 2/10, sandbox.list_files 1/10, wait 1/10, sandbox.write_file 1/10, http.request 1/10 (total-variation distance 0.40) (records: dec-0000000056, dec-0000000744, dec-0000000818, dec-0000001494)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.40 ≥ 0.25); the records do not say why (basis: dec-0000000056, dec-0000000744, dec-0000000818, dec-0000001494)
- [FACT] After 3 obstacle(s) the next chosen action used a different operation (records: ob-0000000599, ob-0000001123, ob-0000001277)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 50 of 52 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 25/55, experiential 25/55, semantic_adapters 5/55 (records: lu-0000000063, lu-0000000137, lu-0000000138, lu-0000000211, lu-0000000212, lu-0000000284, … +44 more)
- [FACT] Latest such update (fast; trigger: “5 matured outcome(s)”): prediction change {'belief_kl': 0.1268164616583683}, weight change {}, losses {'surprise': 3.1731765163408925} (records: lu-0000001518)
- [FACT] Mean absolute error of resolved predictions: 0.395 over the earlier half, 0.105 over the later half (records: pred-0000000077, pred-0000000147, pred-0000000224, pred-0000000834, pred-0000000911, pred-0000001048)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000063, lu-0000000137, lu-0000000138, lu-0000000211, pred-0000000834, pred-0000000911)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 21 skipped (insufficient_independent_outcomes:1<4 5/21, insufficient_independent_outcomes:2<4 5/21, insufficient_independent_outcomes:3<4 5/21, no_supported_episode:effective_sample_size_too_small 4/21, insufficient_independent_outcomes:0<4 2/21); latest bootstrap mix 1.0 (records: mu-0000000064, mu-0000000140, mu-0000000213, mu-0000000287, mu-0000000361, mu-0000000437, … +15 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001520)
- [FACT] Record counts — decisions 20, experiments 2, resolved predictions 20, learning updates 52, meta updates 21, obstacles 5 (records: run directory)
