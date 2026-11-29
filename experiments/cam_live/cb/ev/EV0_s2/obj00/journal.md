# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `EV0-MECH-9-2-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “An unknown mechanism maps two numbers x and y in [-3, 3] to a value; the service http://127.0.0.1:39297/measure?x=..&y=.. returns the value for one pair. Write a Python file model.py in your workspace that defines predict(x: float, y: float) -> float. It is scored on pairs the service was never asked about (R^2 >= 0.9).” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000837)
- [FACT] Latest independently verified result: status pending, value 0.519787 against target 0.9, uncertainty 0; excluded: none. 9 signed verifications so far (records: ev-0000000830)
- [FACT] Resources used: duration_s 152.063 of 21600; money 0 of 1; compute_s 150.141 (no limit set); max_external_actions 5 of 80; max_decisions 8 of 8 (records: state.json)

## 2. What it has attempted
- [FACT] 8 decisions recorded (by data provenance: staging 8); chosen operations: http.get 5/8, sandbox.write_file 3/8 (records: dec-0000000085, dec-0000000807)
- [FACT] operation “http.get” chosen 5 time(s) (records: dec-0000000085, dec-0000000187, dec-0000000396, dec-0000000500, dec-0000000807)
- [FACT] operation “sandbox.write_file” chosen 3 time(s) (records: dec-0000000283, dec-0000000602, dec-0000000704)

## 3. What succeeded
- [FACT] 6 executed action(s) finished with status ok: http.get 3/6, sandbox.write_file 3/6 (records: ev-0000000088, ev-0000000287, ev-0000000399, ev-0000000503, ev-0000000605, ev-0000000707)
- [FACT] 5 delayed outcome(s) matured for “http.get” actions: total 0.519787, mean 0.104, range 0–0.519787 (5 measured by the verifier) (records: ev-0000000100, ev-0000000299, ev-0000000409, ev-0000000511, ev-0000000828)
- [FACT] 3 delayed outcome(s) matured for “sandbox.write_file” actions: total 1.03957, mean 0.347, range 0–0.519787 (3 measured by the verifier) (records: ev-0000000307, ev-0000000615, ev-0000000716)

## 4. What failed
- [FACT] 2 action(s) did not complete: failed/wrong_site_assumption 2/2 (records: ev-0000000190, ev-0000000810)
- [FACT] 2 obstacle record(s): informational 2/2 (records: ob-0000000292, ob-0000000834)
- [FACT] Obstacle on action aa9ca0c000001_d4374334560d2311: “http.get: HTTP 404 from GET /: {"error": "unknown path; use /measure?x=&y="}”; next: “alternative sandbox.write_file finished with status ok” (records: ob-0000000292)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “wrong_site_assumption” (basis: ob-0000000292)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000292)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000292)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000292)
- [FACT] Obstacle on action aa9ca0c000007_8069c6929400f239: “http.get: HTTP 404 from GET /: {"error": "unknown path; use /measure?x=&y="}” (records: ob-0000000834)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “wrong_site_assumption” (basis: ob-0000000834)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000000834)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000834)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000834)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 0.636; 100% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000101, pred-0000000300, pred-0000000308, pred-0000000410, pred-0000000512, pred-0000000616, … +2 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000000834)

## 6. How its approach changed
- [FACT] Only 8 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000292)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 12 of 12 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 4/8, heads 4/8 (records: lu-0000000195, lu-0000000291, lu-0000000402, lu-0000000403, lu-0000000404, lu-0000000506, … +6 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.10847005515084467}, weight change {}, losses {'surprise': 1.869518141637407} (records: lu-0000000833)
- [FACT] Mean absolute error of resolved predictions: 1.09 over the earlier half, 0.179 over the later half (records: pred-0000000101, pred-0000000300, pred-0000000308, pred-0000000512, pred-0000000616, pred-0000000717)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000195, lu-0000000291, lu-0000000402, lu-0000000403, pred-0000000512, pred-0000000616)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 9 skipped (no_policy_update_recorded 3/9, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 2/9, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/9); latest bootstrap mix 1.0 (records: mu-0000000091, mu-0000000196, mu-0000000293, mu-0000000405, mu-0000000507, mu-0000000609, … +3 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000836)
- [FACT] Record counts — decisions 8, experiments 0, resolved predictions 8, learning updates 12, meta updates 9, obstacles 2 (records: run directory)
