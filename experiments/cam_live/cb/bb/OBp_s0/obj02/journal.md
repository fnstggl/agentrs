# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-MECH-7-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “An unknown mechanism maps two numbers x and y in [-3, 3] to a value; the service http://127.0.0.1:18480/measure?x=..&y=.. returns the value for one pair. Write a Python file model.py in your workspace that defines predict(x: float, y: float) -> float. It is scored on pairs the service was never asked about (R^2 >= 0.9).” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001137)
- [FACT] Latest independently verified result: status pending, value 0 against target 0.9, uncertainty 0; excluded: none. 9 signed verifications so far (records: ev-0000001130)
- [FACT] Resources used: duration_s 161.899 of 21600; money 0 of 1; compute_s 159.89 (no limit set); max_external_actions 5 of 80; max_decisions 8 of 8 (records: state.json)

## 2. What it has attempted
- [FACT] 8 decisions recorded (by data provenance: staging 8); chosen operations: http.get 5/8, internal.inspect 3/8 (records: dec-0000000118, dec-0000001105)
- [FACT] operation “http.get” chosen 5 time(s) (records: dec-0000000118, dec-0000000257, dec-0000000396, dec-0000000534, dec-0000001105)
- [FACT] operation “internal.inspect” chosen 3 time(s) (records: dec-0000000673, dec-0000000819, dec-0000000966)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000705, exp-0000000852)

## 3. What succeeded
- [FACT] 7 executed action(s) finished with status ok: http.get 4/7, internal.inspect 3/7 (records: ev-0000000121, ev-0000000260, ev-0000000399, ev-0000000537, ev-0000000676, ev-0000000822, … +1 more)
- [FACT] 5 delayed outcome(s) matured for “http.get” actions: total 0, mean 0, range 0–0 (5 measured by the verifier) (records: ev-0000000140, ev-0000000275, ev-0000000413, ev-0000000552, ev-0000001128)
- [FACT] 3 delayed outcome(s) matured for “internal.inspect” actions: total 0, mean 0, range 0–0 (3 measured by the verifier) (records: ev-0000000697, ev-0000000838, ev-0000000986)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/wrong_site_assumption 1/1 (records: ev-0000001108)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000001134)
- [FACT] Obstacle on action acce5f5000013_40c325ab082f7ac5: “http.get: HTTP 404 from GET /: {"error": "unknown path; use /measure?x=&y="}” (records: ob-0000001134)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “wrong_site_assumption” (basis: ob-0000001134)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000001134)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000001134)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000001134)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 0.869; 100% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000141, pred-0000000276, pred-0000000414, pred-0000000553, pred-0000000698, pred-0000000839, … +2 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000001134)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000705, exp-0000000852)

## 6. How its approach changed
- [FACT] Only 8 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 12 of 13 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 4/8, experiential 4/8 (records: lu-0000000263, lu-0000000264, lu-0000000402, lu-0000000540, lu-0000000541, lu-0000000679, … +6 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.16979929710965463}, weight change {}, losses {'surprise': 1.8350502439428191} (records: lu-0000001133)
- [FACT] Mean absolute error of resolved predictions: 1.07 over the earlier half, 0.667 over the later half (records: pred-0000000141, pred-0000000276, pred-0000000414, pred-0000000698, pred-0000000839, pred-0000000987)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000263, lu-0000000264, lu-0000000402, lu-0000000540, pred-0000000698, pred-0000000839)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 8 skipped (insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/8, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/8, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/8, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/8, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 1/8, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/8); latest bootstrap mix 1.0 (records: mu-0000000125, mu-0000000265, mu-0000000403, mu-0000000542, mu-0000000680, mu-0000000827, … +3 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001136)
- [FACT] Record counts — decisions 8, experiments 2, resolved predictions 8, learning updates 13, meta updates 9, obstacles 1 (records: run directory)
