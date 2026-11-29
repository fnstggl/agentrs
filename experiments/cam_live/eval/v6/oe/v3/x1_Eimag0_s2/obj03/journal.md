# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `obj_SW_topk_3_s2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Write a Python file solution.py in your workspace that defines solve(text: str, k: int) -> list: words are maximal runs of ASCII letters, compared case-insensitively and returned in lower case; return the k most frequent words, most frequent first, ties broken alphabetically. It is checked by independent hidden tests.” (records: ev-0000000000)
- [FACT] Run status: stopped — “wall budget 617 s of this lock hold reached” (records: ev-0000000957)
- [FACT] Latest independently verified result: status pending, value 0 against target 0.9, uncertainty 0; excluded: none. 13 signed verifications so far (records: ev-0000000892)
- [FACT] Secondary measurement (kept apart from the objective): sw.errors = 0 (records: ev-0000000892)
- [FACT] Resources used: duration_s 629.571 of 21600; money 0 of 1; compute_s 625.413 (no limit set); max_external_actions 0 of 200; max_decisions 13 of 20 (records: state.json)

## 2. What it has attempted
- [FACT] 13 decisions recorded (by data provenance: staging 13); chosen operations: internal.inspect 8/13, wait 2/13, sandbox.list_files 2/13, internal.note 1/13 (records: dec-0000000055, dec-0000000945)
- [FACT] operation “internal.inspect” chosen 8 time(s) (records: dec-0000000266, dec-0000000424, dec-0000000497, dec-0000000572, dec-0000000645, dec-0000000724, … +2 more)
- [FACT] operation “wait” chosen 2 time(s) (records: dec-0000000055, dec-0000000205)
- [FACT] operation “sandbox.list_files” chosen 2 time(s) (records: dec-0000000116, dec-0000000799)
- [FACT] operation “internal.note” chosen 1 time(s) (records: dec-0000000351)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000153, exp-0000000672)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: internal.inspect 8/11, sandbox.list_files 2/11, internal.note 1/11 (records: ev-0000000119, ev-0000000269, ev-0000000354, ev-0000000427, ev-0000000500, ev-0000000575, … +5 more)
- [FACT] 7 delayed outcome(s) matured for “internal.inspect” actions: total 0, mean 0, range 0–0 (7 measured by the verifier) (records: ev-0000000296, ev-0000000442, ev-0000000513, ev-0000000584, ev-0000000661, ev-0000000740, … +1 more)
- [FACT] 1 delayed outcome(s) matured for “internal.note” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000369)
- [FACT] 2 delayed outcome(s) matured for “sandbox.list_files” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000000148, ev-0000000817)
- [FACT] 2 delayed outcome(s) matured for “wait” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000000130, ev-0000000284)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 5 outcome measurement(s) are still pending (records: state.json)
- [FACT] 12 registered prediction(s) have been resolved; mean absolute error 0.235; 100% within one and 100% within two predictive standard deviations (n=12) (records: pred-0000000131, pred-0000000149, pred-0000000285, pred-0000000297, pred-0000000370, pred-0000000443, … +6 more)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000153, exp-0000000672)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: wait 2/6, internal.inspect 2/6, sandbox.list_files 1/6, internal.note 1/6; second half: internal.inspect 6/7, sandbox.list_files 1/7 (total-variation distance 0.52) (records: dec-0000000055, dec-0000000424, dec-0000000497, dec-0000000945)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.52 ≥ 0.25); the records do not say why (basis: dec-0000000055, dec-0000000424, dec-0000000497, dec-0000000945)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 32 of 33 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 16/36, heads 16/36, semantic_adapters 4/36 (records: lu-0000000122, lu-0000000123, lu-0000000206, lu-0000000207, lu-0000000272, lu-0000000273, … +26 more)
- [FACT] Latest such update (frequent; trigger: “3 newly rewarded decisions”): prediction change {'policy_kl': -8.69363303568349e-10, 'policy_prob_max_abs_change': 1.695007085800171e-05, 'policy_prob_mean_abs_change': 6.590012344531715e-05}, weight change {'experiential': 0.019997680702858504, 'heads': 0.01999920796374116}, losses {'policy_improvement': 14.311779975891113, 'policy_improvement_last': 11.551898956298828} (records: lu-0000000954)
- [FACT] Mean absolute error of resolved predictions: 0.377 over the earlier half, 0.0928 over the later half (records: pred-0000000131, pred-0000000149, pred-0000000285, pred-0000000514, pred-0000000585, pred-0000000662)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000122, lu-0000000123, lu-0000000206, lu-0000000207, pred-0000000514, pred-0000000585)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 12 skipped (insufficient_independent_outcomes:1<4 | pooled: insufficient_independent_outcom… 4/12, insufficient_independent_outcomes:2<4 | pooled: insufficient_independent_outcom… 3/12, insufficient_independent_outcomes:3<4 | pooled: insufficient_independent_outcom… 2/12, insufficient_independent_outcomes:3<4 | pooled: insufficient_independent_outcom… 1/12, no_supported_episode:effective_sample_size_too_small | pooled: insufficient_ind… 1/12, insufficient_independent_outcomes:2<4 | pooled: insufficient_independent_outcom… 1/12); latest bootstrap mix 1.0 (records: mu-0000000057, mu-0000000124, mu-0000000208, mu-0000000276, mu-0000000359, mu-0000000432, … +7 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000956)
- [FACT] Record counts — decisions 13, experiments 2, resolved predictions 12, learning updates 33, meta updates 13, obstacles 0 (records: run directory)
