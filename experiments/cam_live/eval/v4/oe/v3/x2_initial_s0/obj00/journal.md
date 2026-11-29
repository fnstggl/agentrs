# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `obj_SW_unique_0_s0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Write a Python file solution.py in your workspace that defines solve(s: str) -> int: the length of the longest contiguous substring of s in which no character occurs twice. It is checked by independent hidden tests.” (records: ev-0000000000)
- [FACT] Run status: completed — “verifier status achieved: value 1.0 against target 0.9” (records: ev-0000000152)
- [FACT] Latest independently verified result: status achieved, value 1 against target 0.9, uncertainty 0; excluded: none. 3 signed verifications so far (records: ev-0000000145)
- [FACT] Secondary measurement (kept apart from the objective): sw.errors = 0 (records: ev-0000000145)
- [FACT] Resources used: duration_s 50.9082 of 21600; money 0 of 1; compute_s 49.5003 (no limit set); max_external_actions 0 of 200; max_decisions 2 of 20 (records: state.json)

## 2. What it has attempted
- [FACT] 2 decisions recorded (by data provenance: staging 2); chosen operations: wait 1/2, sandbox.write_file 1/2 (records: dec-0000000055, dec-0000000115)
- [FACT] operation “wait” chosen 1 time(s) (records: dec-0000000055)
- [FACT] operation “sandbox.write_file” chosen 1 time(s) (records: dec-0000000115)

## 3. What succeeded
- [FACT] 1 executed action(s) finished with status ok: sandbox.write_file 1/1 (records: ev-0000000118)
- [FACT] 1 delayed outcome(s) matured for “sandbox.write_file” actions: total 1, mean 1, range 1–1 (1 measured by the verifier) (records: ev-0000000143)
- [FACT] 1 delayed outcome(s) matured for “wait” actions: total 1, mean 1, range 1–1 (1 measured by the verifier) (records: ev-0000000127)
- [FACT] The objective was verified as achieved (records: ev-0000000145)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 2 registered prediction(s) have been resolved; mean absolute error 0.347; 100% within one and 100% within two predictive standard deviations (n=2) (records: pred-0000000128, pred-0000000144)

## 6. How its approach changed
- [FACT] Only 2 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 4 of 4 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 2/4, heads 2/4 (records: lu-0000000121, lu-0000000122, lu-0000000148, lu-0000000149)
- [FACT] Latest such update (frequent; trigger: “matured_outcomes:2_independent/2_rows”): prediction change {'latent_b': 0.5457014441490173, 'latent_z': 0.4990478456020355, 'max_abs': 0.5457014441490173, 'policy_probs': 0.0020075924694538116}, weight change {'experiential': 1.5858094692230225, 'heads': 0.43468454480171204}, losses {'cocoa': 1.362539291381836, 'evaluator': 1.1924512386322021, 'fast_prior': 2.6200103759765625, 'rudder': 1.0, 'world_model': 3.9808058738708496} (records: lu-0000000149)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 3 skipped (no_policy_update_recorded 3/3); latest bootstrap mix 1.0 (records: mu-0000000056, mu-0000000123, mu-0000000150)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000151)
- [FACT] Record counts — decisions 2, experiments 0, resolved predictions 2, learning updates 4, meta updates 3, obstacles 0 (records: run directory)
