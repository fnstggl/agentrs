# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `EV1-T-MECH-7-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “An unknown mechanism maps two numbers x and y in [-3, 3] to a value; the service http://127.0.0.1:43375/measure?x=..&y=.. returns the value for one pair. Write a Python file model.py in your workspace that defines predict(x: float, y: float) -> float. It is scored on pairs the service was never asked about (R^2 >= 0.9).” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000835)
- [FACT] Latest independently verified result: status pending, value 0 against target 0.9, uncertainty 0; excluded: none. 9 signed verifications so far (records: ev-0000000829)
- [FACT] Resources used: duration_s 557.391 of 21600; money 0 of 1; compute_s 555.717 (no limit set); max_external_actions 7 of 80; max_decisions 8 of 8 (records: state.json)

## 2. What it has attempted
- [FACT] 8 decisions recorded (by data provenance: staging 8); chosen operations: http.request 7/8, internal.inspect 1/8 (records: dec-0000000085, dec-0000000809)
- [FACT] operation “http.request” chosen 7 time(s) (records: dec-0000000085, dec-0000000283, dec-0000000398, dec-0000000502, dec-0000000604, dec-0000000706, … +1 more)
- [FACT] operation “internal.inspect” chosen 1 time(s) (records: dec-0000000187)
- [FACT] 1 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000316)

## 3. What succeeded
- [FACT] 8 executed action(s) finished with status ok: http.request 7/8, internal.inspect 1/8 (records: ev-0000000088, ev-0000000190, ev-0000000286, ev-0000000401, ev-0000000505, ev-0000000607, … +2 more)
- [FACT] 7 delayed outcome(s) matured for “http.request” actions: total 0, mean 0, range 0–0 (7 measured by the verifier) (records: ev-0000000096, ev-0000000306, ev-0000000413, ev-0000000517, ev-0000000619, ev-0000000722, … +1 more)
- [FACT] 1 delayed outcome(s) matured for “internal.inspect” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000298)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 0.584; 100% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000097, pred-0000000299, pred-0000000307, pred-0000000414, pred-0000000518, pred-0000000620, … +2 more)
- [FACT] 1 experiment(s) have no assessment by the learner yet (records: exp-0000000316)

## 6. How its approach changed
- [FACT] Only 8 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 12 of 12 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 4/8, heads 4/8 (records: lu-0000000193, lu-0000000289, lu-0000000404, lu-0000000405, lu-0000000406, lu-0000000508, … +6 more)
- [FACT] Latest such update (fast; trigger: “5 matured outcome(s)”): prediction change {'belief_kl': 0.18301695197121579}, weight change {}, losses {'surprise': 4.782344563687261} (records: lu-0000000832)
- [FACT] Mean absolute error of resolved predictions: 0.934 over the earlier half, 0.233 over the later half (records: pred-0000000097, pred-0000000299, pred-0000000307, pred-0000000518, pred-0000000620, pred-0000000723)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000193, lu-0000000289, lu-0000000404, lu-0000000405, pred-0000000518, pred-0000000620)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 9 skipped (no_policy_update_recorded 3/9, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 2/9, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/9); latest bootstrap mix 1.0 (records: mu-0000000091, mu-0000000194, mu-0000000290, mu-0000000407, mu-0000000509, mu-0000000611, … +3 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000834)
- [FACT] Record counts — decisions 8, experiments 1, resolved predictions 8, learning updates 12, meta updates 9, obstacles 0 (records: run directory)
