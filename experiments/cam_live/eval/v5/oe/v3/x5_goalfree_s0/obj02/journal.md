# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `obj_SW_rpn_2_s0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Write a Python file solution.py in your workspace that defines solve(expr: str) -> int, evaluating an expression in reverse Polish notation: tokens separated by single spaces, integer operands, and the binary operators +, -, * and max (max returns the larger of its two operands). It is checked by independent hidden tests.” (records: ev-0000000000)
- [FACT] Run status: stopped — “wall budget 619 s of this lock hold reached” (records: ev-0000001095)
- [FACT] Latest independently verified result: status pending, value 0 against target 0.9, uncertainty 0; excluded: none. 15 signed verifications so far (records: ev-0000001031)
- [FACT] Secondary measurement (kept apart from the objective): sw.errors = 0 (records: ev-0000001031)
- [FACT] Resources used: duration_s 663.188 of 21600; money 0 of 1; compute_s 655.793 (no limit set); max_external_actions 0 of 200; max_decisions 15 of 20 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: internal.inspect 8/15, wait 5/15, sandbox.list_files 2/15 (records: dec-0000000059, dec-0000001084)
- [FACT] operation “internal.inspect” chosen 8 time(s) (records: dec-0000000121, dec-0000000204, dec-0000000338, dec-0000000706, dec-0000000790, dec-0000000937, … +2 more)
- [FACT] operation “wait” chosen 5 time(s) (records: dec-0000000059, dec-0000000278, dec-0000000428, dec-0000000573, dec-0000000635)
- [FACT] operation “sandbox.list_files” chosen 2 time(s) (records: dec-0000000489, dec-0000000863)
- [FACT] 4 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000005, exp-0000000006, exp-0000000007, exp-0000000376)

## 3. What succeeded
- [FACT] 10 executed action(s) finished with status ok: internal.inspect 8/10, sandbox.list_files 2/10 (records: ev-0000000124, ev-0000000207, ev-0000000341, ev-0000000492, ev-0000000709, ev-0000000793, … +4 more)
- [FACT] 7 delayed outcome(s) matured for “internal.inspect” actions: total 0, mean 0, range 0–0 (7 measured by the verifier) (records: ev-0000000143, ev-0000000219, ev-0000000368, ev-0000000733, ev-0000000806, ev-0000000954, … +1 more)
- [FACT] 2 delayed outcome(s) matured for “sandbox.list_files” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000000518, ev-0000000878)
- [FACT] 5 delayed outcome(s) matured for “wait” actions: total 0, mean 0, range 0–0 (5 measured by the verifier) (records: ev-0000000139, ev-0000000351, ev-0000000504, ev-0000000645, ev-0000000719)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 5 outcome measurement(s) are still pending (records: state.json)
- [FACT] 14 registered prediction(s) have been resolved; mean absolute error 0.549; 100% within one and 100% within two predictive standard deviations (n=14) (records: pred-0000000140, pred-0000000144, pred-0000000220, pred-0000000352, pred-0000000369, pred-0000000505, … +8 more)
- [FACT] 4 experiment(s) have no assessment by the learner yet (records: exp-0000000005, exp-0000000006, exp-0000000007, exp-0000000376)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: wait 3/7, internal.inspect 3/7, sandbox.list_files 1/7; second half: internal.inspect 5/8, wait 2/8, sandbox.list_files 1/8 (total-variation distance 0.20) (records: dec-0000000059, dec-0000000489, dec-0000000573, dec-0000001084)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 34 of 35 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 16/36, heads 16/36, semantic_adapters 4/36 (records: lu-0000000127, lu-0000000128, lu-0000000210, lu-0000000211, lu-0000000212, lu-0000000279, … +28 more)
- [FACT] Latest such update (slow_adapters; trigger: “39 frequent updates (adapter_every=3)”): prediction change {'latent_b': 2.4304890757775865e-05, 'latent_z': 0.000146589707583189, 'max_abs': 0.000146589707583189, 'policy_probs': 2.6629073545336723e-05}, weight change {'semantic_adapters': 0.10654705762863159}, losses {'bridge_grounding': 4.061281204223633, 'evaluator': 0.9083928465843201, 'evaluator_adapters': 0.9083928465843201, 'fast_prior': 2.277204990386963, 'world_model': 2.2738418579101562, 'world_model_adapters': 2.2709059715270996} (records: lu-0000001092)
- [FACT] Mean absolute error of resolved predictions: 0.876 over the earlier half, 0.222 over the later half (records: pred-0000000140, pred-0000000144, pred-0000000220, pred-0000000646, pred-0000000720, pred-0000000734)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000127, lu-0000000128, lu-0000000210, lu-0000000211, pred-0000000646, pred-0000000720)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (zero_advantage: all 3 query utilities equal their baselines (1 distinct utility… 5/15, insufficient_independent_outcomes:1<4 4/15, insufficient_independent_outcomes:3<4 3/15, insufficient_independent_outcomes:2<4 2/15, no_supported_episode:effective_sample_size_too_small 1/15); latest bootstrap mix 1.0 (records: mu-0000000061, mu-0000000129, mu-0000000213, mu-0000000280, mu-0000000347, mu-0000000431, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001094)
- [FACT] Record counts — decisions 15, experiments 4, resolved predictions 14, learning updates 35, meta updates 15, obstacles 0 (records: run directory)
