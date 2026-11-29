# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `obj_SW_topk_3_s1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Write a Python file solution.py in your workspace that defines solve(text: str, k: int) -> list: words are maximal runs of ASCII letters, compared case-insensitively and returned in lower case; return the k most frequent words, most frequent first, ties broken alphabetically. It is checked by independent hidden tests.” (records: ev-0000000000)
- [FACT] Run status: stopped — “wall budget 616 s of this lock hold reached” (records: ev-0000001024)
- [FACT] Latest independently verified result: status pending, value 0.15 against target 0.9, uncertainty 0; excluded: none. 14 signed verifications so far (records: ev-0000000961)
- [FACT] Secondary measurement (kept apart from the objective): sw.errors = 0 (records: ev-0000000961)
- [FACT] Resources used: duration_s 656.17 of 21600; money 0 of 1; compute_s 651.067 (no limit set); max_external_actions 0 of 200; max_decisions 14 of 20 (records: state.json)

## 2. What it has attempted
- [FACT] 14 decisions recorded (by data provenance: staging 14); chosen operations: internal.inspect 8/14, wait 2/14, sandbox.list_files 1/14, sandbox.python 1/14, sandbox.write_file 1/14, sandbox.job_status 1/14 (records: dec-0000000055, dec-0000001014)
- [FACT] operation “internal.inspect” chosen 8 time(s) (records: dec-0000000055, dec-0000000203, dec-0000000353, dec-0000000429, dec-0000000577, dec-0000000710, … +2 more)
- [FACT] operation “wait” chosen 2 time(s) (records: dec-0000000650, dec-0000000795)
- [FACT] operation “sandbox.list_files” chosen 1 time(s) (records: dec-0000000130)
- [FACT] operation “sandbox.python” chosen 1 time(s) (records: dec-0000000278)
- [FACT] operation “sandbox.write_file” chosen 1 time(s) (records: dec-0000000504)
- [FACT] operation “sandbox.job_status” chosen 1 time(s) (records: dec-0000000856)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: internal.inspect 8/11, sandbox.list_files 1/11, sandbox.write_file 1/11, sandbox.job_status 1/11 (records: ev-0000000058, ev-0000000133, ev-0000000206, ev-0000000357, ev-0000000432, ev-0000000507, … +5 more)
- [FACT] 7 delayed outcome(s) matured for “internal.inspect” actions: total 0.45, mean 0.0643, range 0–0.15 (7 measured by the verifier) (records: ev-0000000069, ev-0000000223, ev-0000000368, ev-0000000449, ev-0000000593, ev-0000000734, … +1 more)
- [FACT] 1 delayed outcome(s) matured for “sandbox.job_status” actions: total 0.15, mean 0.15, range 0.15–0.15 (1 measured by the verifier) (records: ev-0000000882)
- [FACT] 1 delayed outcome(s) matured for “sandbox.list_files” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000142)
- [FACT] 1 delayed outcome(s) matured for “sandbox.python” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000292)
- [FACT] 1 delayed outcome(s) matured for “sandbox.write_file” actions: total 0.15, mean 0.15, range 0.15–0.15 (1 measured by the verifier) (records: ev-0000000518)
- [FACT] 2 delayed outcome(s) matured for “wait” actions: total 0.3, mean 0.15, range 0.15–0.15 (2 measured by the verifier) (records: ev-0000000726, ev-0000000868)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/unknown 1/1 (records: ev-0000000281)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000000363)
- [FACT] Obstacle on action adc0c94000039_1c7fcf97c3701e3e: “sandbox.python: killed by signal 11”; next: “alternative internal.inspect finished with status ok” (records: ob-0000000363)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “unknown” (basis: ob-0000000363)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000363)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000363)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000363)

## 5. What remains uncertain
- [FACT] 5 outcome measurement(s) are still pending (records: state.json)
- [FACT] 13 registered prediction(s) have been resolved; mean absolute error 0.092; 100% within one and 100% within two predictive standard deviations (n=13) (records: pred-0000000070, pred-0000000143, pred-0000000224, pred-0000000293, pred-0000000369, pred-0000000450, … +7 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: internal.inspect 4/7, sandbox.list_files 1/7, sandbox.python 1/7, sandbox.write_file 1/7; second half: internal.inspect 4/7, wait 2/7, sandbox.job_status 1/7 (total-variation distance 0.43) (records: dec-0000000055, dec-0000000504, dec-0000000577, dec-0000001014)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.43 ≥ 0.25); the records do not say why (basis: dec-0000000055, dec-0000000504, dec-0000000577, dec-0000001014)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000363)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 35 of 36 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 17/38, heads 17/38, semantic_adapters 4/38 (records: lu-0000000062, lu-0000000063, lu-0000000136, lu-0000000137, lu-0000000209, lu-0000000210, … +29 more)
- [FACT] Latest such update (frequent; trigger: “matured_outcomes:2_independent/2_rows”): prediction change {'latent_b': 0.03212535008788109, 'latent_z': 0.03449471294879913, 'max_abs': 0.03449471294879913, 'policy_probs': 0.0019026324152946472}, weight change {'experiential': 0.672950029373169, 'heads': 0.36314740777015686}, losses {'cocoa': 1.602988362312317, 'content': 1.0, 'evaluator': 0.4601680636405945, 'fast_prior': 2.3753206729888916, 'retention': 0.032108817249536514, 'rudder': 0.009227704256772995, 'world_model': 3.409619092941284} (records: lu-0000001021)
- [FACT] Mean absolute error of resolved predictions: 0.174 over the earlier half, 0.0214 over the later half (records: pred-0000000070, pred-0000000143, pred-0000000224, pred-0000000519, pred-0000000594, pred-0000000727)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000062, lu-0000000063, lu-0000000136, lu-0000000137, pred-0000000519, pred-0000000594)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 14 skipped (insufficient_independent_outcomes:1<4 | pooled: insufficient_independent_outcom… 4/14, insufficient_independent_outcomes:2<4 | pooled: insufficient_independent_outcom… 3/14, insufficient_independent_outcomes:0<4 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:3<4 | pooled: insufficient_independent_outcom… 2/14, no_supported_episode:effective_sample_size_too_small | pooled: insufficient_ind… 1/14, insufficient_independent_outcomes:3<4 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000064, mu-0000000138, mu-0000000213, mu-0000000288, mu-0000000364, mu-0000000439, … +8 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001023)
- [FACT] Record counts — decisions 14, experiments 0, resolved predictions 13, learning updates 36, meta updates 14, obstacles 1 (records: run directory)
