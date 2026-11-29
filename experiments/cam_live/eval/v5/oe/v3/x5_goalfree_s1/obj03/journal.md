# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `obj_SW_merge_3_s1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Write a Python file solution.py in your workspace that defines solve(intervals: list) -> list: the input is a list of [start, end] integer pairs (start <= end); return the union as a list of non-overlapping [start, end] pairs sorted by start, merging pairs that overlap or touch at an endpoint. It is checked by independent hidden tests.” (records: ev-0000000000)
- [FACT] Run status: completed — “verifier status achieved: value 1.0 against target 0.9” (records: ev-0000000596)
- [FACT] Latest independently verified result: status achieved, value 1 against target 0.9, uncertainty 0; excluded: none. 9 signed verifications so far (records: ev-0000000588)
- [FACT] Secondary measurement (kept apart from the objective): sw.errors = 0 (records: ev-0000000588)
- [FACT] Resources used: duration_s 394.533 of 21600; money 0 of 1; compute_s 389.903 (no limit set); max_external_actions 0 of 200; max_decisions 8 of 20 (records: state.json)

## 2. What it has attempted
- [FACT] 8 decisions recorded (by data provenance: staging 8); chosen operations: wait 3/8, sandbox.list_files 3/8, sandbox.write_file 2/8 (records: dec-0000000058, dec-0000000568)
- [FACT] operation “wait” chosen 3 time(s) (records: dec-0000000058, dec-0000000278, dec-0000000338)
- [FACT] operation “sandbox.list_files” chosen 3 time(s) (records: dec-0000000205, dec-0000000410, dec-0000000495)
- [FACT] operation “sandbox.write_file” chosen 2 time(s) (records: dec-0000000120, dec-0000000568)
- [FACT] 1 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000006)

## 3. What succeeded
- [FACT] 5 executed action(s) finished with status ok: sandbox.list_files 3/5, sandbox.write_file 2/5 (records: ev-0000000123, ev-0000000208, ev-0000000413, ev-0000000498, ev-0000000571)
- [FACT] 3 delayed outcome(s) matured for “sandbox.list_files” actions: total 2.55, mean 0.85, range 0.85–0.85 (3 measured by the verifier) (records: ev-0000000221, ev-0000000436, ev-0000000511)
- [FACT] 2 delayed outcome(s) matured for “sandbox.write_file” actions: total 1.85, mean 0.925, range 0.85–1 (2 measured by the verifier) (records: ev-0000000148, ev-0000000582)
- [FACT] 3 delayed outcome(s) matured for “wait” actions: total 2.55, mean 0.85, range 0.85–0.85 (3 measured by the verifier) (records: ev-0000000140, ev-0000000349, ev-0000000424)
- [FACT] The objective was verified as achieved (records: ev-0000000588)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 0.531; 50% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000141, pred-0000000149, pred-0000000222, pred-0000000350, pred-0000000425, pred-0000000437, … +2 more)
- [FACT] 1 experiment(s) have no assessment by the learner yet (records: exp-0000000006)

## 6. How its approach changed
- [FACT] Only 8 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 21 of 22 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 9/21, heads 9/21, semantic_adapters 3/21 (records: lu-0000000060, lu-0000000126, lu-0000000127, lu-0000000128, lu-0000000129, lu-0000000211, … +15 more)
- [FACT] Latest such update (slow_adapters; trigger: “36 frequent updates (adapter_every=3)”): prediction change {'latent_b': 2.6854861062020063e-05, 'latent_z': 2.9921511668362655e-05, 'max_abs': 2.9921511668362655e-05, 'policy_probs': 7.2220959737023804e-06}, weight change {'semantic_adapters': 0.13516972959041595}, losses {'bridge_grounding': 12.241071701049805, 'evaluator': 1.1695284843444824, 'evaluator_adapters': 1.1695284843444824, 'fast_prior': 2.123030662536621, 'world_model': 3.1139931678771973, 'world_model_adapters': 3.074357032775879} (records: lu-0000000593)
- [FACT] Mean absolute error of resolved predictions: 0.403 over the earlier half, 0.659 over the later half (records: pred-0000000141, pred-0000000149, pred-0000000222, pred-0000000425, pred-0000000437, pred-0000000512)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 9 skipped (insufficient_independent_outcomes:3<4 4/9, insufficient_independent_outcomes:2<4 2/9, no_supported_episode:effective_sample_size_too_small 1/9, insufficient_independent_outcomes:0<4 1/9, insufficient_independent_outcomes:1<4 1/9); latest bootstrap mix 1.0 (records: mu-0000000061, mu-0000000130, mu-0000000213, mu-0000000280, mu-0000000342, mu-0000000420, … +3 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000595)
- [FACT] Record counts — decisions 8, experiments 1, resolved predictions 8, learning updates 22, meta updates 9, obstacles 0 (records: run directory)
