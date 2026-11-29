# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `obj_SW_unique_0_s0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Write a Python file solution.py in your workspace that defines solve(s: str) -> int: the length of the longest contiguous substring of s in which no character occurs twice. It is checked by independent hidden tests.” (records: ev-0000000000)
- [FACT] Run status: completed — “verifier status achieved: value 1.0 against target 0.9” (records: ev-0000000452)
- [FACT] Latest independently verified result: status achieved, value 1 against target 0.9, uncertainty 0; excluded: none. 7 signed verifications so far (records: ev-0000000442)
- [FACT] Secondary measurement (kept apart from the objective): sw.errors = 0 (records: ev-0000000442)
- [FACT] Resources used: duration_s 167.137 of 21600; money 0 of 1; compute_s 166.211 (no limit set); max_external_actions 0 of 200; max_decisions 6 of 20 (records: state.json)

## 2. What it has attempted
- [FACT] 6 decisions recorded (by data provenance: staging 6); chosen operations: sandbox.list_files 3/6, internal.inspect 2/6, sandbox.write_file 1/6 (records: dec-0000000055, dec-0000000421)
- [FACT] operation “sandbox.list_files” chosen 3 time(s) (records: dec-0000000127, dec-0000000200, dec-0000000348)
- [FACT] operation “internal.inspect” chosen 2 time(s) (records: dec-0000000055, dec-0000000274)
- [FACT] operation “sandbox.write_file” chosen 1 time(s) (records: dec-0000000421)

## 3. What succeeded
- [FACT] 6 executed action(s) finished with status ok: sandbox.list_files 3/6, internal.inspect 2/6, sandbox.write_file 1/6 (records: ev-0000000058, ev-0000000130, ev-0000000203, ev-0000000277, ev-0000000351, ev-0000000424)
- [FACT] 2 delayed outcome(s) matured for “internal.inspect” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000000070, ev-0000000291)
- [FACT] 3 delayed outcome(s) matured for “sandbox.list_files” actions: total 0, mean 0, range 0–0 (3 measured by the verifier) (records: ev-0000000145, ev-0000000219, ev-0000000364)
- [FACT] 1 delayed outcome(s) matured for “sandbox.write_file” actions: total 1, mean 1, range 1–1 (1 measured by the verifier) (records: ev-0000000436)
- [FACT] The objective was verified as achieved (records: ev-0000000442)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 6 registered prediction(s) have been resolved; mean absolute error 0.852; 100% within one and 100% within two predictive standard deviations (n=6) (records: pred-0000000071, pred-0000000146, pred-0000000220, pred-0000000292, pred-0000000365, pred-0000000437)

## 6. How its approach changed
- [FACT] Only 6 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 18 of 18 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 10/22, heads 10/22, semantic_adapters 2/22 (records: lu-0000000133, lu-0000000134, lu-0000000206, lu-0000000207, lu-0000000208, lu-0000000280, … +12 more)
- [FACT] Latest such update (frequent; trigger: “matured_outcomes:6_independent/6_rows”): prediction change {'latent_b': 0.1411007195711136, 'latent_z': 0.1548573523759842, 'max_abs': 0.1548573523759842, 'policy_probs': 0.006226202938705683}, weight change {'experiential': 0.944894552230835, 'heads': 0.37451431155204773}, losses {'cocoa': 1.8812382221221924, 'evaluator': 1.1416202783584595, 'fast_prior': 2.5113067626953125, 'rudder': 0.8712405562400818, 'world_model': 4.027561664581299} (records: lu-0000000449)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 7 skipped (insufficient_independent_outcomes:0<4 3/7, no_policy_update_recorded 2/7, insufficient_independent_outcomes:1<4 2/7); latest bootstrap mix 1.0 (records: mu-0000000061, mu-0000000135, mu-0000000209, mu-0000000283, mu-0000000356, mu-0000000430, … +1 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000451)
- [FACT] Record counts — decisions 6, experiments 0, resolved predictions 6, learning updates 18, meta updates 7, obstacles 0 (records: run directory)
