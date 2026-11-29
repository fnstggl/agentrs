# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `obj_SW_rpn_1_s1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Write a Python file solution.py in your workspace that defines solve(expr: str) -> int, evaluating an expression in reverse Polish notation: tokens separated by single spaces, integer operands, and the binary operators +, -, * and max (max returns the larger of its two operands). It is checked by independent hidden tests.” (records: ev-0000000000)
- [FACT] Run status: completed — “verifier status achieved: value 1.0 against target 0.9” (records: ev-0000001115)
- [FACT] Latest independently verified result: status achieved, value 1 against target 0.9, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001105)
- [FACT] Secondary measurement (kept apart from the objective): sw.errors = 0 (records: ev-0000001105)
- [FACT] Resources used: duration_s 630.18 of 21600; money 0 of 1; compute_s 626.292 (no limit set); max_external_actions 0 of 200; max_decisions 15 of 20 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: internal.inspect 7/15, sandbox.list_files 4/15, wait 1/15, program 1/15, internal.note 1/15, sandbox.write_file 1/15 (records: dec-0000000056, dec-0000001084)
- [FACT] operation “internal.inspect” chosen 7 time(s) (records: dec-0000000129, dec-0000000204, dec-0000000277, dec-0000000425, dec-0000000716, dec-0000000789, … +1 more)
- [FACT] operation “sandbox.list_files” chosen 4 time(s) (records: dec-0000000056, dec-0000000350, dec-0000000642, dec-0000000937)
- [FACT] operation “wait” chosen 1 time(s) (records: dec-0000000498)
- [FACT] operation “program” chosen 1 time(s) (records: dec-0000000558)
- [FACT] operation “internal.note” chosen 1 time(s) (records: dec-0000000863)
- [FACT] operation “sandbox.write_file” chosen 1 time(s) (records: dec-0000001084)
- [FACT] 1 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000004)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: internal.inspect 7/14, sandbox.list_files 4/14, program 1/14, internal.note 1/14, sandbox.write_file 1/14 (records: ev-0000000059, ev-0000000132, ev-0000000207, ev-0000000280, ev-0000000353, ev-0000000428, … +8 more)
- [FACT] 7 delayed outcome(s) matured for “internal.inspect” actions: total 0, mean 0, range 0–0 (7 measured by the verifier) (records: ev-0000000145, ev-0000000216, ev-0000000289, ev-0000000439, ev-0000000730, ev-0000000806, … +1 more)
- [FACT] 1 delayed outcome(s) matured for “internal.note” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000878)
- [FACT] 1 delayed outcome(s) matured for “program” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000587)
- [FACT] 4 delayed outcome(s) matured for “sandbox.list_files” actions: total 0, mean 0, range 0–0 (4 measured by the verifier) (records: ev-0000000070, ev-0000000366, ev-0000000661, ev-0000000955)
- [FACT] 1 delayed outcome(s) matured for “sandbox.write_file” actions: total 1, mean 1, range 1–1 (1 measured by the verifier) (records: ev-0000001103)
- [FACT] 1 delayed outcome(s) matured for “wait” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000573)
- [FACT] The objective was verified as achieved (records: ev-0000001105)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 15 registered prediction(s) have been resolved; mean absolute error 0.398; 93% within one and 93% within two predictive standard deviations (n=15) (records: pred-0000000071, pred-0000000146, pred-0000000217, pred-0000000290, pred-0000000367, pred-0000000440, … +9 more)
- [FACT] 1 experiment(s) have no assessment by the learner yet (records: exp-0000000004)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: internal.inspect 4/7, sandbox.list_files 2/7, wait 1/7; second half: internal.inspect 3/8, sandbox.list_files 2/8, program 1/8, internal.note 1/8, sandbox.write_file 1/8 (total-variation distance 0.38) (records: dec-0000000056, dec-0000000498, dec-0000000558, dec-0000001084)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.38 ≥ 0.25); the records do not say why (basis: dec-0000000056, dec-0000000498, dec-0000000558, dec-0000001084)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 42 of 43 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 21/48, heads 21/48, semantic_adapters 6/48 (records: lu-0000000135, lu-0000000136, lu-0000000137, lu-0000000138, lu-0000000210, lu-0000000211, … +36 more)
- [FACT] Latest such update (slow_adapters; trigger: “24 frequent updates (adapter_every=3)”): prediction change {'latent_b': 4.902288128505461e-05, 'latent_z': 7.00706077623181e-05, 'max_abs': 7.00706077623181e-05, 'policy_probs': 1.1039292076020502e-05}, weight change {'semantic_adapters': 0.10143478959798813}, losses {'bridge_grounding': 12.757133483886719, 'content': 1.0, 'evaluator': 0.7954059839248657, 'evaluator_adapters': 0.7954059839248657, 'fast_prior': 2.222503662109375, 'world_model': 3.816958427429199, 'world_model_adapters': 3.73753023147583} (records: lu-0000001112)
- [FACT] Mean absolute error of resolved predictions: 0.568 over the earlier half, 0.25 over the later half (records: pred-0000000071, pred-0000000146, pred-0000000217, pred-0000000588, pred-0000000662, pred-0000000731)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000135, lu-0000000136, lu-0000000137, lu-0000000138, pred-0000000588, pred-0000000662)
- [FACT] Meta-learning of the reward function: 2 update(s) applied, 14 skipped (zero_advantage: all 3 query utilities equal their baselines (1 distinct utility… 4/14, zero_advantage: all 3 query utilities equal their baselines (1 distinct utility… 2/14, zero_advantage: all 6 query utilities equal their baselines (1 distinct utility… 2/14, insufficient_independent_outcomes:3<4 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:1<4 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:2<4 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000063, mu-0000000139, mu-0000000212, mu-0000000285, mu-0000000360, mu-0000000433, … +10 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001114)
- [FACT] Record counts — decisions 15, experiments 1, resolved predictions 15, learning updates 43, meta updates 16, obstacles 0 (records: run directory)
