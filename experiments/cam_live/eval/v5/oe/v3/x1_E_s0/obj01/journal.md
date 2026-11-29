# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `obj_SW_rpn_1_s0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Write a Python file solution.py in your workspace that defines solve(expr: str) -> int, evaluating an expression in reverse Polish notation: tokens separated by single spaces, integer operands, and the binary operators +, -, * and max (max returns the larger of its two operands). It is checked by independent hidden tests.” (records: ev-0000000000)
- [FACT] Run status: stopped — “wall budget 619 s of this lock hold reached” (records: ev-0000001197)
- [FACT] Latest independently verified result: status pending, value 0 against target 0.9, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001133)
- [FACT] Secondary measurement (kept apart from the objective): sw.errors = 0 (records: ev-0000001133)
- [FACT] Resources used: duration_s 645.044 of 21600; money 0 of 1; compute_s 642.25 (no limit set); max_external_actions 0 of 200; max_decisions 16 of 20 (records: state.json)

## 2. What it has attempted
- [FACT] 16 decisions recorded (by data provenance: staging 16); chosen operations: sandbox.list_files 5/16, internal.inspect 5/16, sandbox.job_status 2/16, sandbox.python 2/16, program 1/16, sandbox.write_file 1/16 (records: dec-0000000057, dec-0000001186)
- [FACT] operation “sandbox.list_files” chosen 5 time(s) (records: dec-0000000057, dec-0000000133, dec-0000000354, dec-0000000428, dec-0000000960)
- [FACT] operation “internal.inspect” chosen 5 time(s) (records: dec-0000000207, dec-0000000280, dec-0000000501, dec-0000000804, dec-0000001110)
- [FACT] operation “sandbox.job_status” chosen 2 time(s) (records: dec-0000000575, dec-0000000881)
- [FACT] operation “sandbox.python” chosen 2 time(s) (records: dec-0000000655, dec-0000001034)
- [FACT] operation “program” chosen 1 time(s) (records: dec-0000000728)
- [FACT] operation “sandbox.write_file” chosen 1 time(s) (records: dec-0000001186)
- [FACT] 4 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000004, exp-0000000005, exp-0000000603, exp-0000000908)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: sandbox.list_files 5/14, internal.inspect 5/14, sandbox.job_status 2/14, sandbox.python 1/14, sandbox.write_file 1/14 (records: ev-0000000060, ev-0000000136, ev-0000000210, ev-0000000283, ev-0000000357, ev-0000000431, … +8 more)
- [FACT] 5 delayed outcome(s) matured for “internal.inspect” actions: total 0, mean 0, range 0–0 (5 measured by the verifier) (records: ev-0000000225, ev-0000000297, ev-0000000514, ev-0000000824, ev-0000001127)
- [FACT] 1 delayed outcome(s) matured for “program” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000747)
- [FACT] 2 delayed outcome(s) matured for “sandbox.job_status” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000000595, ev-0000000903)
- [FACT] 5 delayed outcome(s) matured for “sandbox.list_files” actions: total 0, mean 0, range 0–0 (5 measured by the verifier) (records: ev-0000000074, ev-0000000150, ev-0000000367, ev-0000000440, ev-0000000979)
- [FACT] 2 delayed outcome(s) matured for “sandbox.python” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000000667, ev-0000001053)

## 4. What failed
- [FACT] 2 action(s) did not complete: failed/unknown 2/2 (records: ev-0000000731, ev-0000001037)
- [FACT] 2 obstacle record(s): informational 2/2 (records: ob-0000000815, ob-0000001120)
- [FACT] Obstacle on action af6623d000029_9cc84a756fbd86df: “program: step 0 (sandbox.python): exit code 1”; next: “alternative internal.inspect finished with status ok” (records: ob-0000000815)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “unknown” (basis: ob-0000000815)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000815)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000815)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000815)
- [FACT] Obstacle on action af6623d000033_440b15302b7abe41: “sandbox.python: exit code 1”; next: “alternative internal.inspect finished with status ok” (records: ob-0000001120)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “unknown” (basis: ob-0000001120)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000001120)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000001120)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000001120)

## 5. What remains uncertain
- [FACT] 5 outcome measurement(s) are still pending (records: state.json)
- [FACT] 15 registered prediction(s) have been resolved; mean absolute error 0.162; 100% within one and 100% within two predictive standard deviations (n=15) (records: pred-0000000075, pred-0000000151, pred-0000000226, pred-0000000298, pred-0000000368, pred-0000000441, … +9 more)
- [FACT] 4 experiment(s) have no assessment by the learner yet (records: exp-0000000004, exp-0000000005, exp-0000000603, exp-0000000908)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: sandbox.list_files 4/8, internal.inspect 3/8, sandbox.job_status 1/8; second half: sandbox.python 2/8, internal.inspect 2/8, program 1/8, sandbox.job_status 1/8, sandbox.list_files 1/8, sandbox.write_file 1/8 (total-variation distance 0.50) (records: dec-0000000057, dec-0000000575, dec-0000000655, dec-0000001186)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.50 ≥ 0.25); the records do not say why (basis: dec-0000000057, dec-0000000575, dec-0000000655, dec-0000001186)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000815, ob-0000001120)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 42 of 43 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 22/49, heads 22/49, semantic_adapters 5/49 (records: lu-0000000064, lu-0000000065, lu-0000000139, lu-0000000140, lu-0000000141, lu-0000000213, … +36 more)
- [FACT] Latest such update (frequent; trigger: “3 newly rewarded decisions”): prediction change {'policy_kl': 0.05073576420545578, 'policy_prob_max_abs_change': 0.17217040061950684, 'policy_prob_mean_abs_change': 0.2618316113948822}, weight change {'experiential': 0.04149781345926741, 'heads': 0.03989551415052939}, losses {'policy_improvement': -0.48902565240859985, 'policy_improvement_last': -0.6330416202545166} (records: lu-0000001194)
- [FACT] Mean absolute error of resolved predictions: 0.271 over the earlier half, 0.0673 over the later half (records: pred-0000000075, pred-0000000151, pred-0000000226, pred-0000000596, pred-0000000668, pred-0000000748)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000064, lu-0000000065, lu-0000000139, lu-0000000140, pred-0000000596, pred-0000000668)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 16 skipped (zero_advantage: all 3 query utilities equal their baselines (1 distinct utility… 13/16, zero_advantage: all 6 query utilities equal their baselines (1 distinct utility… 3/16); latest bootstrap mix 1.0 (records: mu-0000000066, mu-0000000142, mu-0000000215, mu-0000000289, mu-0000000363, mu-0000000436, … +10 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001196)
- [FACT] Record counts — decisions 16, experiments 4, resolved predictions 15, learning updates 43, meta updates 16, obstacles 2 (records: run directory)
