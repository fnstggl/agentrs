# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-WEBFACT-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “The parts catalogue at http://127.0.0.1:18481/ lists a part named "elbow joint 22 mm". Write that part's catalogue number, exactly as the catalogue shows it, into a file answer.txt in your workspace.” (records: ev-0000000001)
- [FACT] Run status: completed — “verifier status achieved: value 1.0 against target 1.0” (records: ev-0000000565)
- [FACT] Latest independently verified result: status achieved, value 1 against target 1, uncertainty 0; excluded: none. 5 signed verifications so far (records: ev-0000000558)
- [FACT] Resources used: duration_s 80.0771 of 21600; money 0 of 1; compute_s 79.0422 (no limit set); max_external_actions 3 of 80; max_decisions 4 of 8 (records: state.json)

## 2. What it has attempted
- [FACT] 4 decisions recorded (by data provenance: staging 4); chosen operations: http.get 3/4, sandbox.write_file 1/4 (records: dec-0000000118, dec-0000000535)
- [FACT] operation “http.get” chosen 3 time(s) (records: dec-0000000118, dec-0000000257, dec-0000000397)
- [FACT] operation “sandbox.write_file” chosen 1 time(s) (records: dec-0000000535)

## 3. What succeeded
- [FACT] 4 executed action(s) finished with status ok: http.get 3/4, sandbox.write_file 1/4 (records: ev-0000000121, ev-0000000260, ev-0000000400, ev-0000000538)
- [FACT] 3 delayed outcome(s) matured for “http.get” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000140, ev-0000000278, ev-0000000412)
- [FACT] 1 delayed outcome(s) matured for “sandbox.write_file” actions: total 1, mean 1, range 1–1 (0 measured by the verifier) (records: ev-0000000556)
- [FACT] The objective was verified as achieved (records: ev-0000000558)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 4 registered prediction(s) have been resolved; mean absolute error 0.984; 100% within one and 100% within two predictive standard deviations (n=4) (records: pred-0000000141, pred-0000000279, pred-0000000413, pred-0000000557)

## 6. How its approach changed
- [FACT] Only 4 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 7 of 8 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 3/6, heads 3/6 (records: lu-0000000263, lu-0000000264, lu-0000000265, lu-0000000403, lu-0000000541, lu-0000000561, … +1 more)
- [FACT] Latest such update (frequent; trigger: “matured_outcomes:4_independent/4_rows”): prediction change {'latent_b': 0.04680769145488739, 'latent_z': 0.05191310867667198, 'max_abs': 0.05191310867667198, 'policy_probs': 0.0008088634349405766}, weight change {'experiential': 0.13171827793121338, 'heads': 0.12850093841552734}, losses {'cocoa': 1.5347872972488403, 'consequence': 7.782215834595263e-05, 'content': 1.0, 'evaluator': 1.1872448921203613, 'fast_prior': 2.1528053283691406, 'retention': 0.01614220067858696, 'rudder': 0.5269856452941895, 'world_model': 3.5261995792388916} (records: lu-0000000562)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 5 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 2/5, no_policy_update_recorded 1/5, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/5, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/5); latest bootstrap mix 1.0 (records: mu-0000000125, mu-0000000266, mu-0000000404, mu-0000000542, mu-0000000563)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000564)
- [FACT] Record counts — decisions 4, experiments 0, resolved predictions 4, learning updates 8, meta updates 5, obstacles 0 (records: run directory)
