# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `obj_MECH_7_2_s1` (mode staging, data provenance staging) — records of this objective carry that provenance: “An unknown mechanism maps two numbers x and y in [-3, 3] to a value; the service http://127.0.0.1:41981/measure?x=..&y=.. returns the value for one pair. Write a Python file model.py in your workspace that defines predict(x: float, y: float) -> float. It is scored on pairs the service was never asked about (R^2 >= 0.9).” (records: ev-0000000000)
- [FACT] Run status: stopped — “wall budget 617 s of this lock hold reached” (records: ev-0000001419)
- [FACT] Latest independently verified result: status pending, value 0 against target 0.9, uncertainty 0; excluded: none. 19 signed verifications so far (records: ev-0000001349)
- [FACT] Resources used: duration_s 669.599 of 21600; money 0 of 1; compute_s 665.235 (no limit set); max_external_actions 9 of 200; max_decisions 19 of 20 (records: state.json)

## 2. What it has attempted
- [FACT] 19 decisions recorded (by data provenance: staging 19); chosen operations: sandbox.list_files 5/19, internal.inspect 4/19, http.request 4/19, http.get 3/19, program 2/19, sandbox.write_file 1/19 (records: dec-0000000055, dec-0000001402)
- [FACT] operation “sandbox.list_files” chosen 5 time(s) (records: dec-0000000055, dec-0000000128, dec-0000000497, dec-0000000645, dec-0000000940)
- [FACT] operation “internal.inspect” chosen 4 time(s) (records: dec-0000000276, dec-0000000350, dec-0000000793, dec-0000000866)
- [FACT] operation “http.request” chosen 4 time(s) (records: dec-0000001014, dec-0000001090, dec-0000001247, dec-0000001402)
- [FACT] operation “http.get” chosen 3 time(s) (records: dec-0000000719, dec-0000001170, dec-0000001322)
- [FACT] operation “program” chosen 2 time(s) (records: dec-0000000201, dec-0000000571)
- [FACT] operation “sandbox.write_file” chosen 1 time(s) (records: dec-0000000423)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: sandbox.list_files 5/14, internal.inspect 4/14, program 2/14, http.get 2/14, sandbox.write_file 1/14 (records: ev-0000000058, ev-0000000131, ev-0000000204, ev-0000000279, ev-0000000353, ev-0000000426, … +8 more)
- [FACT] 3 delayed outcome(s) matured for “http.get” actions: total 0, mean 0, range 0–0 (3 measured by the verifier) (records: ev-0000000738, ev-0000001186, ev-0000001343)
- [FACT] 3 delayed outcome(s) matured for “http.request” actions: total 0, mean 0, range 0–0 (3 measured by the verifier) (records: ev-0000001035, ev-0000001111, ev-0000001265)
- [FACT] 4 delayed outcome(s) matured for “internal.inspect” actions: total 0, mean 0, range 0–0 (4 measured by the verifier) (records: ev-0000000289, ev-0000000362, ev-0000000811, ev-0000000879)
- [FACT] 2 delayed outcome(s) matured for “program” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000000219, ev-0000000586)
- [FACT] 5 delayed outcome(s) matured for “sandbox.list_files” actions: total 0, mean 0, range 0–0 (5 measured by the verifier) (records: ev-0000000067, ev-0000000146, ev-0000000510, ev-0000000664, ev-0000000957)
- [FACT] 1 delayed outcome(s) matured for “sandbox.write_file” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000438)

## 4. What failed
- [FACT] 5 action(s) did not complete: failed/wrong_site_assumption 4/5, failed/missing_permission 1/5 (records: ev-0000001017, ev-0000001094, ev-0000001250, ev-0000001326, ev-0000001406)
- [FACT] 5 obstacle record(s): informational 4/5, permission 1/5 (records: ob-0000001103, ob-0000001181, ob-0000001335, ob-0000001415, ob-0000001416)
- [FACT] Obstacle on action ad26e7c000032_c5334439f8d9d53f: “http.request: HTTP 404 from GET /: {"error": "unknown path; use /measure?x=&y="}”; next: “alternative http.request finished with status failed (wrong_site_assumption)” (records: ob-0000001103)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “wrong_site_assumption” (basis: ob-0000001103)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000001103)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000001103)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000001103)
- [FACT] Obstacle on action ad26e7c000033_c5334439f8d9d53f: “http.request: HTTP 404 from GET /: {"error": "unknown path; use /measure?x=&y="}”; next: “alternative http.get finished with status ok” (records: ob-0000001181)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “wrong_site_assumption” (basis: ob-0000001181)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000001181)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000001181)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000001181)
- [FACT] Obstacle on action ad26e7c000035_569890ed1bd7204c: “http.request: PermissionError: secret 'secret:[REDACTED:secret]' is not available to this executor”; next: “alternative http.get finished with status failed (wrong_site_assumption)” (records: ob-0000001335)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.21428571428571427): “wrong_site_assumption” (basis: ob-0000001335)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.14285714285714285): “missing_permission” (basis: ob-0000001335)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “invalid_arguments” (basis: ob-0000001335)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000001335)
- [FACT] Obstacle on action ad26e7c000036_4c10e008ca2f669b: “http.get: HTTP 404 from GET /: {"error": "unknown path; use /measure?x=&y="}”; next: “alternative http.request finished with status failed (wrong_site_assumption)” (records: ob-0000001415)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “wrong_site_assumption” (basis: ob-0000001415)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000001415)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000001415)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000001415)
- [FACT] Obstacle on action ad26e7c000037_961a003113170248: “http.request: HTTP 501 from DELETE /: <!DOCTYPE HTML> <html lang="en"> <head> <meta charset="utf-8"> <title>Error response</title> </head> <body> <h1>Error response</h1> <p>Error code: 501</p>” (records: ob-0000001416)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.26666666666666666): “wrong_site_assumption” (basis: ob-0000001416)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.13333333333333333): “missing_permission” (basis: ob-0000001416)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “invalid_arguments” (basis: ob-0000001416)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “stale_observation” (basis: ob-0000001416)

## 5. What remains uncertain
- [FACT] 5 outcome measurement(s) are still pending (records: state.json)
- [FACT] 18 registered prediction(s) have been resolved; mean absolute error 0.307; 94% within one and 100% within two predictive standard deviations (n=18) (records: pred-0000000068, pred-0000000147, pred-0000000220, pred-0000000290, pred-0000000363, pred-0000000439, … +12 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000001416)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: sandbox.list_files 4/9, program 2/9, internal.inspect 2/9, sandbox.write_file 1/9; second half: http.request 4/10, http.get 3/10, internal.inspect 2/10, sandbox.list_files 1/10 (total-variation distance 0.70) (records: dec-0000000055, dec-0000000645, dec-0000000719, dec-0000001402)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.70 ≥ 0.25); the records do not say why (basis: dec-0000000055, dec-0000000645, dec-0000000719, dec-0000001402)
- [FACT] After 3 obstacle(s) the next chosen action used a different operation (records: ob-0000001181, ob-0000001335, ob-0000001415)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 48 of 49 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 24/54, heads 24/54, semantic_adapters 6/54 (records: lu-0000000134, lu-0000000135, lu-0000000208, lu-0000000209, lu-0000000210, lu-0000000282, … +42 more)
- [FACT] Latest such update (slow_adapters; trigger: “30 frequent updates (adapter_every=3)”): prediction change {'latent_b': 8.348133269464597e-05, 'latent_z': 1.2935796803503763e-05, 'max_abs': 8.348133269464597e-05, 'policy_probs': 2.0936131761573051e-07}, weight change {'semantic_adapters': 0.13754324615001678}, losses {'bridge_grounding': 12.84919548034668, 'content': 1.0, 'fast_prior': 2.7594151496887207, 'world_model': 3.4062843322753906, 'world_model_adapters': 3.4121649265289307} (records: lu-0000001414)
- [FACT] Mean absolute error of resolved predictions: 0.526 over the earlier half, 0.0891 over the later half (records: pred-0000000068, pred-0000000147, pred-0000000220, pred-0000000739, pred-0000000812, pred-0000000880)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000134, lu-0000000135, lu-0000000208, lu-0000000209, pred-0000000739, pred-0000000812)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 19 skipped (zero_advantage: all 3 query utilities equal their baselines (1 distinct utility… 3/19, zero_advantage: all 3 query utilities equal their baselines (1 distinct utility… 2/19, zero_advantage: all 6 query utilities equal their baselines (1 distinct utility… 2/19, zero_advantage: all 9 query utilities equal their baselines (1 distinct utility… 2/19, zero_advantage: all 12 query utilities equal their baselines (1 distinct utilit… 2/19, insufficient_independent_outcomes:0<4 | pooled: insufficient_independent_outcom… 1/19); latest bootstrap mix 1.0 (records: mu-0000000062, mu-0000000136, mu-0000000211, mu-0000000285, mu-0000000358, mu-0000000432, … +13 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001418)
- [FACT] Record counts — decisions 19, experiments 0, resolved predictions 18, learning updates 49, meta updates 19, obstacles 5 (records: run directory)
