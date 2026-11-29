# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `obj_MECH_7_2_s1` (mode staging, data provenance staging) — records of this objective carry that provenance: “An unknown mechanism maps two numbers x and y in [-3, 3] to a value; the service http://127.0.0.1:43589/measure?x=..&y=.. returns the value for one pair. Write a Python file model.py in your workspace that defines predict(x: float, y: float) -> float. It is scored on pairs the service was never asked about (R^2 >= 0.9).” (records: ev-0000000000)
- [FACT] Run status: stopped — “wall budget 617 s of this lock hold reached” (records: ev-0000001482)
- [FACT] Latest independently verified result: status pending, value 0 against target 0.9, uncertainty 0; excluded: none. 20 signed verifications so far (records: ev-0000001419)
- [FACT] Resources used: duration_s 622.046 of 21600; money 0 of 1; compute_s 615.687 (no limit set); max_external_actions 7 of 200; max_decisions 20 of 20 (records: state.json)

## 2. What it has attempted
- [FACT] 20 decisions recorded (by data provenance: staging 20); chosen operations: internal.inspect 6/20, http.get 6/20, sandbox.write_file 4/20, sandbox.list_files 2/20, http.request 1/20, internal.request_operator 1/20 (records: dec-0000000055, dec-0000001472)
- [FACT] operation “internal.inspect” chosen 6 time(s) (records: dec-0000000055, dec-0000000202, dec-0000000503, dec-0000000724, dec-0000001324, dec-0000001472)
- [FACT] operation “http.get” chosen 6 time(s) (records: dec-0000000350, dec-0000000577, dec-0000000804, dec-0000000951, dec-0000001098, dec-0000001398)
- [FACT] operation “sandbox.write_file” chosen 4 time(s) (records: dec-0000000276, dec-0000000650, dec-0000000877, dec-0000001025)
- [FACT] operation “sandbox.list_files” chosen 2 time(s) (records: dec-0000000129, dec-0000001172)
- [FACT] operation “http.request” chosen 1 time(s) (records: dec-0000000423)
- [FACT] operation “internal.request_operator” chosen 1 time(s) (records: dec-0000001248)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000451, exp-0000000752)

## 3. What succeeded
- [FACT] 19 executed action(s) finished with status ok: internal.inspect 6/19, http.get 6/19, sandbox.write_file 4/19, sandbox.list_files 1/19, http.request 1/19, internal.request_operator 1/19 (records: ev-0000000058, ev-0000000132, ev-0000000205, ev-0000000279, ev-0000000353, ev-0000000426, … +13 more)
- [FACT] 6 delayed outcome(s) matured for “http.get” actions: total 0, mean 0, range 0–0 (6 measured by the verifier) (records: ev-0000000362, ev-0000000591, ev-0000000818, ev-0000000966, ev-0000001117, ev-0000001415)
- [FACT] 1 delayed outcome(s) matured for “http.request” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000443)
- [FACT] 5 delayed outcome(s) matured for “internal.inspect” actions: total 0, mean 0, range 0–0 (5 measured by the verifier) (records: ev-0000000068, ev-0000000221, ev-0000000522, ev-0000000741, ev-0000001341)
- [FACT] 1 delayed outcome(s) matured for “internal.request_operator” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000001267)
- [FACT] 2 delayed outcome(s) matured for “sandbox.list_files” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000000147, ev-0000001189)
- [FACT] 4 delayed outcome(s) matured for “sandbox.write_file” actions: total 0, mean 0, range 0–0 (4 measured by the verifier) (records: ev-0000000291, ev-0000000665, ev-0000000896, ev-0000001041)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/invalid_arguments 1/1 (records: ev-0000001175)
- [FACT] 1 obstacle record(s): technical 1/1 (records: ob-0000001258)
- [FACT] Obstacle on action ab29fbe000023_e4d5a344c7501f6f: “sandbox.list_files: FileNotFoundError: [Errno 2] No such file or directory: 'sandbox'”; next: “alternative internal.request_operator finished with status ok” (records: ob-0000001258)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “invalid_arguments” (basis: ob-0000001258)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000001258)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000001258)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “page_changed” (basis: ob-0000001258)

## 5. What remains uncertain
- [FACT] 5 outcome measurement(s) are still pending (records: state.json)
- [FACT] 19 registered prediction(s) have been resolved; mean absolute error 0.277; 100% within one and 100% within two predictive standard deviations (n=19) (records: pred-0000000069, pred-0000000148, pred-0000000222, pred-0000000292, pred-0000000363, pred-0000000444, … +13 more)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000451, exp-0000000752)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: internal.inspect 4/10, sandbox.write_file 2/10, http.get 2/10, sandbox.list_files 1/10, http.request 1/10; second half: http.get 4/10, sandbox.write_file 2/10, internal.inspect 2/10, sandbox.list_files 1/10, internal.request_operator 1/10 (total-variation distance 0.30) (records: dec-0000000055, dec-0000000724, dec-0000000804, dec-0000001472)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.30 ≥ 0.25); the records do not say why (basis: dec-0000000055, dec-0000000724, dec-0000000804, dec-0000001472)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000001258)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 47 of 52 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 26/54, experiential 26/54, semantic_adapters 2/54 (records: lu-0000000062, lu-0000000135, lu-0000000136, lu-0000000208, lu-0000000209, lu-0000000282, … +41 more)
- [FACT] Latest such update (frequent; trigger: “matured_outcomes:2_independent/2_rows”): prediction change {'latent_b': 0.022733822464942932, 'latent_z': 0.028296368196606636, 'max_abs': 0.028296368196606636, 'policy_probs': 0.002280936110764742}, weight change {'experiential': 0.3022820055484772, 'heads': 0.361492395401001}, losses {'cocoa': 0.3625018894672394, 'fast_prior': 2.48054838180542, 'retention': 0.03444197028875351, 'rudder': 0.0022810930386185646, 'world_model': 3.2773168087005615} (records: lu-0000001479)
- [FACT] Mean absolute error of resolved predictions: 0.401 over the earlier half, 0.166 over the later half (records: pred-0000000069, pred-0000000148, pred-0000000222, pred-0000000742, pred-0000000819, pred-0000000897)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000062, lu-0000000135, lu-0000000136, lu-0000000208, pred-0000000742, pred-0000000819)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 20 skipped (insufficient_independent_outcomes:3<4 6/20, insufficient_independent_outcomes:2<4 5/20, no_supported_episode:effective_sample_size_too_small 4/20, insufficient_independent_outcomes:1<4 4/20, zero_advantage: all 3 query utilities equal their baselines (1 distinct utility… 1/20); latest bootstrap mix 1.0 (records: mu-0000000063, mu-0000000137, mu-0000000211, mu-0000000285, mu-0000000358, mu-0000000432, … +14 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001481)
- [FACT] Record counts — decisions 20, experiments 2, resolved predictions 19, learning updates 52, meta updates 20, obstacles 1 (records: run directory)
