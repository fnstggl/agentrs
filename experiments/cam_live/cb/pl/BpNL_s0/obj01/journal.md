# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `BpNL-MECH-7-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “An unknown mechanism maps two numbers x and y in [-3, 3] to a value; the service http://127.0.0.1:36745/measure?x=..&y=.. returns the value for one pair. Write a Python file model.py in your workspace that defines predict(x: float, y: float) -> float. It is scored on pairs the service was never asked about (R^2 >= 0.9).” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001042)
- [FACT] Latest independently verified result: status pending, value 0 against target 0.9, uncertainty 0; excluded: none. 11 signed verifications so far (records: ev-0000001036)
- [FACT] Resources used: duration_s 215.895 of 21600; money 0 of 1; compute_s 212.471 (no limit set); max_external_actions 5 of 100; max_decisions 10 of 10 (records: state.json)

## 2. What it has attempted
- [FACT] 10 decisions recorded (by data provenance: staging 10); chosen operations: http.get 5/10, sandbox.write_file 4/10, wait 1/10 (records: dec-0000000085, dec-0000001017)
- [FACT] operation “http.get” chosen 5 time(s) (records: dec-0000000188, dec-0000000282, dec-0000000488, dec-0000000691, dec-0000000811)
- [FACT] operation “sandbox.write_file” chosen 4 time(s) (records: dec-0000000085, dec-0000000394, dec-0000000913, dec-0000001017)
- [FACT] operation “wait” chosen 1 time(s) (records: dec-0000000600)
- [FACT] 1 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000729)

## 3. What succeeded
- [FACT] 9 executed action(s) finished with status ok: http.get 5/9, sandbox.write_file 4/9 (records: ev-0000000088, ev-0000000191, ev-0000000285, ev-0000000397, ev-0000000491, ev-0000000694, … +3 more)
- [FACT] 5 delayed outcome(s) matured for “http.get” actions: total 0, mean 0, range 0–0 (5 measured by the verifier) (records: ev-0000000293, ev-0000000309, ev-0000000509, ev-0000000719, ev-0000000828)
- [FACT] 4 delayed outcome(s) matured for “sandbox.write_file” actions: total 0, mean 0, range 0–0 (4 measured by the verifier) (records: ev-0000000099, ev-0000000503, ev-0000000930, ev-0000001032)
- [FACT] 1 delayed outcome(s) matured for “wait” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000711)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 10 registered prediction(s) have been resolved; mean absolute error 1.02; 100% within one and 100% within two predictive standard deviations (n=10) (records: pred-0000000100, pred-0000000294, pred-0000000310, pred-0000000504, pred-0000000510, pred-0000000712, … +4 more)
- [FACT] 1 experiment(s) have no assessment by the learner yet (records: exp-0000000729)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: http.get 3/5, sandbox.write_file 2/5; second half: http.get 2/5, sandbox.write_file 2/5, wait 1/5 (total-variation distance 0.20) (records: dec-0000000085, dec-0000000488, dec-0000000600, dec-0000001017)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 18 of 19 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 6/14, heads 6/14, semantic_adapters 2/14 (records: lu-0000000194, lu-0000000288, lu-0000000289, lu-0000000290, lu-0000000400, lu-0000000494, … +12 more)
- [FACT] Latest such update (fast; trigger: “5 matured outcome(s)”): prediction change {'belief_kl': 0.4278167595691055}, weight change {}, losses {'surprise': 29.614456553870077} (records: lu-0000001039)
- [FACT] Mean absolute error of resolved predictions: 1.31 over the earlier half, 0.72 over the later half (records: pred-0000000100, pred-0000000294, pred-0000000310, pred-0000000712, pred-0000000720, pred-0000000829)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000194, lu-0000000288, lu-0000000289, lu-0000000290, pred-0000000712, pred-0000000720)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 11 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 3/11, no_policy_update_recorded 2/11, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/11, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/11, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/11, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/11); latest bootstrap mix 1.0 (records: mu-0000000092, mu-0000000195, mu-0000000291, mu-0000000401, mu-0000000497, mu-0000000602, … +5 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001041)
- [FACT] Record counts — decisions 10, experiments 1, resolved predictions 10, learning updates 19, meta updates 11, obstacles 0 (records: run directory)
