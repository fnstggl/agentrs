# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `obj_SW_merge_2_s1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Write a Python file solution.py in your workspace that defines solve(intervals: list) -> list: the input is a list of [start, end] integer pairs (start <= end); return the union as a list of non-overlapping [start, end] pairs sorted by start, merging pairs that overlap or touch at an endpoint. It is checked by independent hidden tests.” (records: ev-0000000000)
- [FACT] Run status: stopped — “wall budget 619 s of this lock hold reached” (records: ev-0000001023)
- [FACT] Latest independently verified result: status pending, value 0.85 against target 0.9, uncertainty 0; excluded: none. 14 signed verifications so far (records: ev-0000000959)
- [FACT] Secondary measurement (kept apart from the objective): sw.errors = 0 (records: ev-0000000959)
- [FACT] Resources used: duration_s 646.025 of 21600; money 0 of 1; compute_s 643.255 (no limit set); max_external_actions 0 of 200; max_decisions 14 of 20 (records: state.json)

## 2. What it has attempted
- [FACT] 14 decisions recorded (by data provenance: staging 14); chosen operations: internal.inspect 7/14, sandbox.list_files 4/14, internal.request_operator 2/14, sandbox.write_file 1/14 (records: dec-0000000055, dec-0000001012)
- [FACT] operation “internal.inspect” chosen 7 time(s) (records: dec-0000000055, dec-0000000128, dec-0000000202, dec-0000000275, dec-0000000349, dec-0000000496, … +1 more)
- [FACT] operation “sandbox.list_files” chosen 4 time(s) (records: dec-0000000423, dec-0000000644, dec-0000000717, dec-0000000791)
- [FACT] operation “internal.request_operator” chosen 2 time(s) (records: dec-0000000570, dec-0000001012)
- [FACT] operation “sandbox.write_file” chosen 1 time(s) (records: dec-0000000938)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: internal.inspect 7/14, sandbox.list_files 4/14, internal.request_operator 2/14, sandbox.write_file 1/14 (records: ev-0000000058, ev-0000000131, ev-0000000205, ev-0000000278, ev-0000000352, ev-0000000426, … +8 more)
- [FACT] 7 delayed outcome(s) matured for “internal.inspect” actions: total 0, mean 0, range 0–0 (7 measured by the verifier) (records: ev-0000000071, ev-0000000143, ev-0000000216, ev-0000000288, ev-0000000368, ev-0000000509, … +1 more)
- [FACT] 1 delayed outcome(s) matured for “internal.request_operator” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000583)
- [FACT] 4 delayed outcome(s) matured for “sandbox.list_files” actions: total 0, mean 0, range 0–0 (4 measured by the verifier) (records: ev-0000000439, ev-0000000660, ev-0000000732, ev-0000000806)
- [FACT] 1 delayed outcome(s) matured for “sandbox.write_file” actions: total 0.85, mean 0.85, range 0.85–0.85 (1 measured by the verifier) (records: ev-0000000953)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 5 outcome measurement(s) are still pending (records: state.json)
- [FACT] 13 registered prediction(s) have been resolved; mean absolute error 0.404; 92% within one and 100% within two predictive standard deviations (n=13) (records: pred-0000000072, pred-0000000144, pred-0000000217, pred-0000000289, pred-0000000369, pred-0000000440, … +7 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: internal.inspect 6/7, sandbox.list_files 1/7; second half: sandbox.list_files 3/7, internal.request_operator 2/7, internal.inspect 1/7, sandbox.write_file 1/7 (total-variation distance 0.71) (records: dec-0000000055, dec-0000000496, dec-0000000570, dec-0000001012)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.71 ≥ 0.25); the records do not say why (basis: dec-0000000055, dec-0000000496, dec-0000000570, dec-0000001012)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 35 of 36 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 18/40, heads 18/40, semantic_adapters 4/40 (records: lu-0000000134, lu-0000000135, lu-0000000136, lu-0000000208, lu-0000000209, lu-0000000281, … +29 more)
- [FACT] Latest such update (frequent; trigger: “3 newly rewarded decisions”): prediction change {'policy_kl': 0.042574621737003326, 'policy_prob_max_abs_change': 0.12313507497310638, 'policy_prob_mean_abs_change': 0.24925053119659424}, weight change {'experiential': 0.03416083377311253, 'heads': 0.03335944827618085}, losses {'policy_improvement': -0.10028429329395294, 'policy_improvement_last': -0.1941109150648117} (records: lu-0000001020)
- [FACT] Mean absolute error of resolved predictions: 0.56 over the earlier half, 0.271 over the later half (records: pred-0000000072, pred-0000000144, pred-0000000217, pred-0000000510, pred-0000000584, pred-0000000661)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000134, lu-0000000135, lu-0000000136, lu-0000000208, pred-0000000510, pred-0000000584)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 13 skipped (zero_advantage: all 3 query utilities equal their baselines (1 distinct utility… 3/13, insufficient_independent_outcomes:1<4 | pooled: insufficient_independent_outcom… 2/13, zero_advantage: all 3 query utilities equal their baselines (1 distinct utility… 2/13, insufficient_independent_outcomes:0<4 | pooled: insufficient_independent_outcom… 1/13, insufficient_independent_outcomes:2<4 | pooled: insufficient_independent_outcom… 1/13, insufficient_independent_outcomes:3<4 | pooled: insufficient_independent_outcom… 1/13); latest bootstrap mix 1.0 (records: mu-0000000062, mu-0000000137, mu-0000000210, mu-0000000284, mu-0000000358, mu-0000000431, … +8 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001022)
- [FACT] Record counts — decisions 14, experiments 0, resolved predictions 13, learning updates 36, meta updates 14, obstacles 0 (records: run directory)
