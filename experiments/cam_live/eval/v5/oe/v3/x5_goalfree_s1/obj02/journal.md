# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `obj_SW_rpn_2_s1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Write a Python file solution.py in your workspace that defines solve(expr: str) -> int, evaluating an expression in reverse Polish notation: tokens separated by single spaces, integer operands, and the binary operators +, -, * and max (max returns the larger of its two operands). It is checked by independent hidden tests.” (records: ev-0000000000)
- [FACT] Run status: stopped — “wall budget 619 s of this lock hold reached” (records: ev-0000001177)
- [FACT] Latest independently verified result: status pending, value 0 against target 0.9, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001114)
- [FACT] Secondary measurement (kept apart from the objective): sw.errors = 0 (records: ev-0000001114)
- [FACT] Resources used: duration_s 639.436 of 21600; money 0 of 1; compute_s 632.964 (no limit set); max_external_actions 0 of 200; max_decisions 16 of 20 (records: state.json)

## 2. What it has attempted
- [FACT] 16 decisions recorded (by data provenance: staging 16); chosen operations: wait 4/16, internal.request_operator 3/16, sandbox.job_status 2/16, internal.inspect 2/16, sandbox.list_files 2/16, program 2/16 (records: dec-0000000058, dec-0000001167)
- [FACT] operation “wait” chosen 4 time(s) (records: dec-0000000287, dec-0000000505, dec-0000000565, dec-0000000722)
- [FACT] operation “internal.request_operator” chosen 3 time(s) (records: dec-0000000213, dec-0000000783, dec-0000000866)
- [FACT] operation “sandbox.job_status” chosen 2 time(s) (records: dec-0000000058, dec-0000001167)
- [FACT] operation “internal.inspect” chosen 2 time(s) (records: dec-0000000140, dec-0000000431)
- [FACT] operation “sandbox.list_files” chosen 2 time(s) (records: dec-0000000347, dec-0000001092)
- [FACT] operation “program” chosen 2 time(s) (records: dec-0000000637, dec-0000001016)
- [FACT] operation “sandbox.job_result” chosen 1 time(s) (records: dec-0000000941)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000006, exp-0000000088)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: internal.request_operator 3/11, sandbox.job_status 2/11, internal.inspect 2/11, sandbox.list_files 2/11, program 2/11 (records: ev-0000000061, ev-0000000143, ev-0000000216, ev-0000000350, ev-0000000434, ev-0000000640, … +5 more)
- [FACT] 2 delayed outcome(s) matured for “internal.inspect” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000000154, ev-0000000444)
- [FACT] 3 delayed outcome(s) matured for “internal.request_operator” actions: total 0, mean 0, range 0–0 (3 measured by the verifier) (records: ev-0000000230, ev-0000000805, ev-0000000880)
- [FACT] 2 delayed outcome(s) matured for “program” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000000661, ev-0000001037)
- [FACT] 1 delayed outcome(s) matured for “sandbox.job_result” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000955)
- [FACT] 1 delayed outcome(s) matured for “sandbox.job_status” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000080)
- [FACT] 2 delayed outcome(s) matured for “sandbox.list_files” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000000372, ev-0000001112)
- [FACT] 4 delayed outcome(s) matured for “wait” actions: total 0, mean 0, range 0–0 (4 measured by the verifier) (records: ev-0000000366, ev-0000000582, ev-0000000653, ev-0000000799)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/invalid_arguments 1/1 (records: ev-0000000944)
- [FACT] 1 obstacle record(s): technical 1/1 (records: ob-0000001026)
- [FACT] Obstacle on action aabbe4c000050_d588fc6bde1f2848: “sandbox.job_result: unknown job 'job_1234567890”; next: “alternative program finished with status ok” (records: ob-0000001026)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “invalid_arguments” (basis: ob-0000001026)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000001026)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000001026)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “page_changed” (basis: ob-0000001026)

## 5. What remains uncertain
- [FACT] 5 outcome measurement(s) are still pending (records: state.json)
- [FACT] 15 registered prediction(s) have been resolved; mean absolute error 0.26; 100% within one and 100% within two predictive standard deviations (n=15) (records: pred-0000000081, pred-0000000155, pred-0000000231, pred-0000000367, pred-0000000373, pred-0000000445, … +9 more)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000006, exp-0000000088)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: wait 3/8, internal.inspect 2/8, sandbox.job_status 1/8, internal.request_operator 1/8, sandbox.list_files 1/8; second half: program 2/8, internal.request_operator 2/8, wait 1/8, sandbox.job_result 1/8, sandbox.list_files 1/8, sandbox.job_status 1/8 (total-variation distance 0.50) (records: dec-0000000058, dec-0000000565, dec-0000000637, dec-0000001167)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.50 ≥ 0.25); the records do not say why (basis: dec-0000000058, dec-0000000565, dec-0000000637, dec-0000001167)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000001026)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 40 of 41 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 19/43, heads 19/43, semantic_adapters 5/43 (records: lu-0000000065, lu-0000000066, lu-0000000067, lu-0000000146, lu-0000000147, lu-0000000219, … +34 more)
- [FACT] Latest such update (frequent; trigger: “matured_outcomes:2_independent/2_rows”): prediction change {'latent_b': 0.03259804844856262, 'latent_z': 0.0019472455605864525, 'max_abs': 0.03259804844856262, 'policy_probs': 0.00014096498489379883}, weight change {'experiential': 0.3588176965713501, 'heads': 0.27457207441329956}, losses {'fast_prior': 2.4981689453125, 'retention': 1.093572974205017, 'world_model': 2.2414603233337402} (records: lu-0000001174)
- [FACT] Mean absolute error of resolved predictions: 0.321 over the earlier half, 0.207 over the later half (records: pred-0000000081, pred-0000000155, pred-0000000231, pred-0000000654, pred-0000000662, pred-0000000800)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000065, lu-0000000066, lu-0000000067, lu-0000000146, pred-0000000654, pred-0000000662)
- [FACT] Meta-learning of the reward function: 2 update(s) applied, 14 skipped (insufficient_independent_outcomes:0<4 4/14, zero_advantage: all 6 query utilities equal their baselines (1 distinct utility… 3/14, insufficient_independent_outcomes:2<4 3/14, insufficient_independent_outcomes:1<4 2/14, insufficient_independent_outcomes:3<4 2/14); latest bootstrap mix 1.0 (records: mu-0000000068, mu-0000000148, mu-0000000222, mu-0000000289, mu-0000000356, mu-0000000440, … +10 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001176)
- [FACT] Record counts — decisions 16, experiments 2, resolved predictions 15, learning updates 41, meta updates 16, obstacles 1 (records: run directory)
