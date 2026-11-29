# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `obj_SW_merge_2_s1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Write a Python file solution.py in your workspace that defines solve(intervals: list) -> list: the input is a list of [start, end] integer pairs (start <= end); return the union as a list of non-overlapping [start, end] pairs sorted by start, merging pairs that overlap or touch at an endpoint. It is checked by independent hidden tests.” (records: ev-0000000000)
- [FACT] Run status: stopped — “wall budget 618 s of this lock hold reached” (records: ev-0000001167)
- [FACT] Latest independently verified result: status pending, value 0.85 against target 0.9, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001104)
- [FACT] Secondary measurement (kept apart from the objective): sw.errors = 0 (records: ev-0000001104)
- [FACT] Resources used: duration_s 639.857 of 21600; money 0 of 1; compute_s 634.709 (no limit set); max_external_actions 0 of 200; max_decisions 16 of 20 (records: state.json)

## 2. What it has attempted
- [FACT] 16 decisions recorded (by data provenance: staging 16); chosen operations: internal.inspect 6/16, sandbox.list_files 4/16, program 2/16, wait 2/16, sandbox.write_file 2/16 (records: dec-0000000055, dec-0000001157)
- [FACT] operation “internal.inspect” chosen 6 time(s) (records: dec-0000000055, dec-0000000128, dec-0000000639, dec-0000001009, dec-0000001082, dec-0000001157)
- [FACT] operation “sandbox.list_files” chosen 4 time(s) (records: dec-0000000276, dec-0000000349, dec-0000000556, dec-0000000787)
- [FACT] operation “program” chosen 2 time(s) (records: dec-0000000202, dec-0000000860)
- [FACT] operation “wait” chosen 2 time(s) (records: dec-0000000423, dec-0000000483)
- [FACT] operation “sandbox.write_file” chosen 2 time(s) (records: dec-0000000714, dec-0000000936)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: internal.inspect 6/14, sandbox.list_files 4/14, program 2/14, sandbox.write_file 2/14 (records: ev-0000000058, ev-0000000131, ev-0000000205, ev-0000000279, ev-0000000352, ev-0000000559, … +8 more)
- [FACT] 5 delayed outcome(s) matured for “internal.inspect” actions: total 1.7, mean 0.34, range 0–0.85 (5 measured by the verifier) (records: ev-0000000071, ev-0000000143, ev-0000000653, ev-0000001027, ev-0000001096)
- [FACT] 2 delayed outcome(s) matured for “program” actions: total 0.85, mean 0.425, range 0–0.85 (2 measured by the verifier) (records: ev-0000000217, ev-0000000877)
- [FACT] 4 delayed outcome(s) matured for “sandbox.list_files” actions: total 0.85, mean 0.212, range 0–0.85 (4 measured by the verifier) (records: ev-0000000288, ev-0000000362, ev-0000000582, ev-0000000801)
- [FACT] 2 delayed outcome(s) matured for “sandbox.write_file” actions: total 1.7, mean 0.85, range 0.85–0.85 (2 measured by the verifier) (records: ev-0000000726, ev-0000000954)
- [FACT] 2 delayed outcome(s) matured for “wait” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000000495, ev-0000000568)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 5 outcome measurement(s) are still pending (records: state.json)
- [FACT] 15 registered prediction(s) have been resolved; mean absolute error 0.578; 67% within one and 100% within two predictive standard deviations (n=15) (records: pred-0000000072, pred-0000000144, pred-0000000218, pred-0000000289, pred-0000000363, pred-0000000496, … +9 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: sandbox.list_files 3/8, internal.inspect 2/8, wait 2/8, program 1/8; second half: internal.inspect 4/8, sandbox.write_file 2/8, sandbox.list_files 1/8, program 1/8 (total-variation distance 0.50) (records: dec-0000000055, dec-0000000556, dec-0000000639, dec-0000001157)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.50 ≥ 0.25); the records do not say why (basis: dec-0000000055, dec-0000000556, dec-0000000639, dec-0000001157)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 39 of 40 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 19/43, heads 19/43, semantic_adapters 5/43 (records: lu-0000000134, lu-0000000135, lu-0000000136, lu-0000000208, lu-0000000209, lu-0000000210, … +33 more)
- [FACT] Latest such update (frequent; trigger: “matured_outcomes:2_independent/2_rows”): prediction change {'latent_b': 0.038696471601724625, 'latent_z': 0.003851087763905525, 'max_abs': 0.038696471601724625, 'policy_probs': 5.9630719988490455e-06}, weight change {'experiential': 0.40839922428131104, 'heads': 0.3094901442527771}, losses {'cocoa': 1.3764852285385132, 'content': 1.0, 'evaluator': 0.8459347486495972, 'fast_prior': 2.2105343341827393, 'retention': 1.4203218221664429, 'rudder': 0.1198258325457573, 'world_model': 4.242520332336426} (records: lu-0000001164)
- [FACT] Mean absolute error of resolved predictions: 0.6 over the earlier half, 0.559 over the later half (records: pred-0000000072, pred-0000000144, pred-0000000218, pred-0000000583, pred-0000000654, pred-0000000727)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000134, lu-0000000135, lu-0000000136, lu-0000000208, pred-0000000583, pred-0000000654)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 16 skipped (insufficient_independent_outcomes:1<4 | pooled: insufficient_independent_outcom… 3/16, insufficient_independent_outcomes:2<4 | pooled: insufficient_independent_outcom… 2/16, insufficient_independent_outcomes:3<4 | pooled: insufficient_independent_outcom… 2/16, no_supported_episode:effective_sample_size_too_small | pooled: insufficient_ind… 2/16, zero_advantage: all 3 query utilities equal their baselines (1 distinct utility… 2/16, insufficient_independent_outcomes:2<4 | pooled: insufficient_independent_outcom… 1/16); latest bootstrap mix 1.0 (records: mu-0000000062, mu-0000000137, mu-0000000211, mu-0000000284, mu-0000000358, mu-0000000425, … +10 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001166)
- [FACT] Record counts — decisions 16, experiments 0, resolved predictions 15, learning updates 40, meta updates 16, obstacles 0 (records: run directory)
