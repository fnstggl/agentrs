# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `obj_MECH_7_2_s2` (mode staging, data provenance staging) — records of this objective carry that provenance: “An unknown mechanism maps two numbers x and y in [-3, 3] to a value; the service http://127.0.0.1:45759/measure?x=..&y=.. returns the value for one pair. Write a Python file model.py in your workspace that defines predict(x: float, y: float) -> float. It is scored on pairs the service was never asked about (R^2 >= 0.9).” (records: ev-0000000000)
- [FACT] Run status: stopped — “wall budget 619 s of this lock hold reached” (records: ev-0000001494)
- [FACT] Latest independently verified result: status pending, value 0 against target 0.9, uncertainty 0; excluded: none. 21 signed verifications so far (records: ev-0000001482)
- [FACT] Resources used: duration_s 633.45 of 21600; money 0 of 1; compute_s 628.037 (no limit set); max_external_actions 7 of 200; max_decisions 20 of 20 (records: state.json)

## 2. What it has attempted
- [FACT] 20 decisions recorded (by data provenance: staging 20); chosen operations: http.get 6/20, internal.inspect 5/20, internal.request_operator 2/20, sandbox.list_files 2/20, wait 2/20, sandbox.python 1/20 (records: dec-0000000055, dec-0000001476)
- [FACT] operation “http.get” chosen 6 time(s) (records: dec-0000000128, dec-0000000202, dec-0000000278, dec-0000000745, dec-0000000884, dec-0000001329)
- [FACT] operation “internal.inspect” chosen 5 time(s) (records: dec-0000000055, dec-0000000969, dec-0000001182, dec-0000001255, dec-0000001403)
- [FACT] operation “internal.request_operator” chosen 2 time(s) (records: dec-0000000356, dec-0000000433)
- [FACT] operation “sandbox.list_files” chosen 2 time(s) (records: dec-0000000582, dec-0000001106)
- [FACT] operation “wait” chosen 2 time(s) (records: dec-0000000821, dec-0000001476)
- [FACT] operation “sandbox.python” chosen 1 time(s) (records: dec-0000000507)
- [FACT] operation “http.request” chosen 1 time(s) (records: dec-0000000665)
- [FACT] operation “program” chosen 1 time(s) (records: dec-0000001043)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000613, exp-0000000693)

## 3. What succeeded
- [FACT] 13 executed action(s) finished with status ok: internal.inspect 5/13, http.get 3/13, internal.request_operator 2/13, sandbox.list_files 2/13, http.request 1/13 (records: ev-0000000058, ev-0000000131, ev-0000000360, ev-0000000436, ev-0000000586, ev-0000000668, … +7 more)
- [FACT] 6 delayed outcome(s) matured for “http.get” actions: total 0, mean 0, range 0–0 (6 measured by the verifier) (records: ev-0000000147, ev-0000000221, ev-0000000301, ev-0000000760, ev-0000000914, ev-0000001348)
- [FACT] 1 delayed outcome(s) matured for “http.request” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000682)
- [FACT] 5 delayed outcome(s) matured for “internal.inspect” actions: total 0, mean 0, range 0–0 (5 measured by the verifier) (records: ev-0000000069, ev-0000000986, ev-0000001194, ev-0000001272, ev-0000001415)
- [FACT] 2 delayed outcome(s) matured for “internal.request_operator” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000000378, ev-0000000446)
- [FACT] 2 delayed outcome(s) matured for “sandbox.list_files” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000000599, ev-0000001123)
- [FACT] 1 delayed outcome(s) matured for “sandbox.python” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000525)
- [FACT] 1 delayed outcome(s) matured for “wait” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000900)

## 4. What failed
- [FACT] 5 action(s) did not complete: failed/missing_permission 2/5, failed/unknown 1/5, failed/wrong_site_assumption 1/5, denied/missing_permission 1/5 (records: ev-0000000205, ev-0000000282, ev-0000000510, ev-0000000748, ev-0000001045)
- [FACT] 5 obstacle record(s): permission 3/5, informational 2/5 (records: ob-0000000289, ob-0000000367, ob-0000000593, ob-0000000893, ob-0000001116)
- [FACT] Obstacle on action a16dcc7000006_54edc75c57c578c7: “http.get: PermissionError: secret 'secret:[REDACTED:secret]' is not available to this executor”; next: “alternative http.get finished with status failed (missing_permission)” (records: ob-0000000289)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “missing_permission” (basis: ob-0000000289)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000289)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000289)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000289)
- [FACT] Obstacle on action a16dcc7000007_0828fe8f9d5af4b1: “http.get: PermissionError: secret 'secret:[REDACTED:secret]' is not available to this executor”; next: “alternative internal.request_operator finished with status ok” (records: ob-0000000367)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “missing_permission” (basis: ob-0000000367)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000000367)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000367)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000367)
- [FACT] Obstacle on action a16dcc7000010_8ad035ac94d6d6fd: “sandbox.python: exit code 1”; next: “alternative sandbox.list_files finished with status ok” (records: ob-0000000593)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “unknown” (basis: ob-0000000593)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000593)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000593)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000593)
- [FACT] Obstacle on action a16dcc7000013_8f3d1f4239cff798: “http.get: HTTP 404 from GET /: {"error": "unknown path; use /measure?x=&y="}”; next: “alternative wait finished with status ok” (records: ob-0000000893)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.21428571428571427): “missing_permission” (basis: ob-0000000893)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.14285714285714285): “wrong_site_assumption” (basis: ob-0000000893)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “invalid_arguments” (basis: ob-0000000893)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000000893)
- [FACT] Obstacle on action a16dcc7000017_4d6f529ac0194ec8: “program: a credential field carries a literal value; credentials are referenced by vault name (secret:[REDACTED:secret] and supplied to the executor at use”; next: “alternative sandbox.list_files finished with status ok” (records: ob-0000001116)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “missing_permission” (basis: ob-0000001116)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000001116)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000001116)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000001116)

## 5. What remains uncertain
- [FACT] 5 outcome measurement(s) are still pending (records: state.json)
- [FACT] 18 registered prediction(s) have been resolved; mean absolute error 0.737; 100% within one and 100% within two predictive standard deviations (n=18) (records: pred-0000000070, pred-0000000148, pred-0000000222, pred-0000000302, pred-0000000379, pred-0000000447, … +12 more)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000613, exp-0000000693)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: http.get 4/10, internal.request_operator 2/10, internal.inspect 1/10, sandbox.python 1/10, sandbox.list_files 1/10, http.request 1/10; second half: internal.inspect 4/10, wait 2/10, http.get 2/10, program 1/10, sandbox.list_files 1/10 (total-variation distance 0.60) (records: dec-0000000055, dec-0000000745, dec-0000000821, dec-0000001476)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.60 ≥ 0.25); the records do not say why (basis: dec-0000000055, dec-0000000745, dec-0000000821, dec-0000001476)
- [FACT] After 4 obstacle(s) the next chosen action used a different operation (records: ob-0000000367, ob-0000000593, ob-0000000893, ob-0000001116)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 48 of 50 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 23/51, heads 23/51, semantic_adapters 5/51 (records: lu-0000000134, lu-0000000135, lu-0000000136, lu-0000000209, lu-0000000210, lu-0000000287, … +42 more)
- [FACT] Latest such update (slow_adapters; trigger: “21 frequent updates (adapter_every=3)”): prediction change {'latent_b': 8.03278962848708e-05, 'latent_z': 0.00012000586866633967, 'max_abs': 0.00012000586866633967, 'policy_probs': 5.24735060025705e-06}, weight change {'semantic_adapters': 0.13397617638111115}, losses {'bridge_grounding': 14.10535717010498, 'content': 1.0, 'fast_prior': 2.6278347969055176, 'world_model': 3.641469955444336, 'world_model_adapters': 3.607226848602295} (records: lu-0000001488)
- [FACT] Mean absolute error of resolved predictions: 1.04 over the earlier half, 0.433 over the later half (records: pred-0000000070, pred-0000000148, pred-0000000222, pred-0000000761, pred-0000000901, pred-0000000915)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000134, lu-0000000135, lu-0000000136, lu-0000000209, pred-0000000761, pred-0000000901)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 20 skipped (zero_advantage: all 4 query utilities equal their baselines (1 distinct utility… 4/20, insufficient_independent_outcomes:2<4 | pooled: insufficient_independent_outcom… 2/20, insufficient_independent_outcomes:3<4 | pooled: insufficient_independent_outcom… 2/20, insufficient_independent_outcomes:1<4 | pooled: insufficient_independent_outcom… 2/20, zero_advantage: all 4 query utilities equal their baselines (1 distinct utility… 2/20, zero_advantage: all 7 query utilities equal their baselines (1 distinct utility… 2/20); latest bootstrap mix 1.0 (records: mu-0000000062, mu-0000000137, mu-0000000213, mu-0000000291, mu-0000000368, mu-0000000442, … +15 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000001493)
- [FACT] Record counts — decisions 20, experiments 2, resolved predictions 18, learning updates 50, meta updates 21, obstacles 5 (records: run directory)
