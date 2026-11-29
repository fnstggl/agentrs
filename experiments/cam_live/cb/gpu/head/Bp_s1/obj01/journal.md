# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `Bp-MECH-7-1-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “An unknown mechanism maps two numbers x and y in [-3, 3] to a value; the service http://127.0.0.1:46705/measure?x=..&y=.. returns the value for one pair. Write a Python file model.py in your workspace that defines predict(x: float, y: float) -> float. It is scored on pairs the service was never asked about (R^2 >= 0.9).” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001065)
- [FACT] Latest independently verified result: status pending, value 0 against target 0.9, uncertainty 0; excluded: none. 11 signed verifications so far (records: ev-0000001059)
- [FACT] Resources used: duration_s 147.246 of 21600; money 0 of 1; compute_s 144.677 (no limit set); max_external_actions 5 of 100; max_decisions 10 of 10 (records: state.json)

## 2. What it has attempted
- [FACT] 10 decisions recorded (by data provenance: staging 10); chosen operations: http.get 5/10, sandbox.write_file 3/10, internal.inspect 2/10 (records: dec-0000000085, dec-0000001039)
- [FACT] operation “http.get” chosen 5 time(s) (records: dec-0000000194, dec-0000000288, dec-0000000623, dec-0000000829, dec-0000001039)
- [FACT] operation “sandbox.write_file” chosen 3 time(s) (records: dec-0000000085, dec-0000000409, dec-0000000725)
- [FACT] operation “internal.inspect” chosen 2 time(s) (records: dec-0000000506, dec-0000000931)
- [FACT] 4 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000112, exp-0000000327, exp-0000000541, exp-0000000957)

## 3. What succeeded
- [FACT] 9 executed action(s) finished with status ok: http.get 4/9, sandbox.write_file 3/9, internal.inspect 2/9 (records: ev-0000000088, ev-0000000197, ev-0000000413, ev-0000000509, ev-0000000626, ev-0000000728, … +3 more)
- [FACT] 5 delayed outcome(s) matured for “http.get” actions: total 0, mean 0, range 0–0 (5 measured by the verifier) (records: ev-0000000306, ev-0000000322, ev-0000000636, ev-0000000846, ev-0000001057)
- [FACT] 2 delayed outcome(s) matured for “internal.inspect” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000000533, ev-0000000943)
- [FACT] 3 delayed outcome(s) matured for “sandbox.write_file” actions: total 0, mean 0, range 0–0 (3 measured by the verifier) (records: ev-0000000101, ev-0000000516, ev-0000000740)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/wrong_site_assumption 1/1 (records: ev-0000000291)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000000418)
- [FACT] Obstacle on action a44f987000003_1a92abab9867981a: “http.get: HTTP 404 from GET /: {"error": "unknown path; use /measure?x=&y="}”; next: “alternative sandbox.write_file finished with status ok” (records: ob-0000000418)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “wrong_site_assumption” (basis: ob-0000000418)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000418)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000418)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000418)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 10 registered prediction(s) have been resolved; mean absolute error 0.977; 100% within one and 100% within two predictive standard deviations (n=10) (records: pred-0000000102, pred-0000000307, pred-0000000323, pred-0000000517, pred-0000000534, pred-0000000637, … +4 more)
- [FACT] 4 experiment(s) have no assessment by the learner yet (records: exp-0000000112, exp-0000000327, exp-0000000541, exp-0000000957)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: sandbox.write_file 2/5, http.get 2/5, internal.inspect 1/5; second half: http.get 3/5, sandbox.write_file 1/5, internal.inspect 1/5 (total-variation distance 0.20) (records: dec-0000000085, dec-0000000506, dec-0000000623, dec-0000001039)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000418)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 16 of 17 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 6/12, heads 6/12 (records: lu-0000000200, lu-0000000296, lu-0000000297, lu-0000000298, lu-0000000417, lu-0000000512, … +10 more)
- [FACT] Latest such update (fast; trigger: “5 matured outcome(s)”): prediction change {'belief_kl': 0.35709666602050394}, weight change {}, losses {'surprise': 6.167088055236277} (records: lu-0000001062)
- [FACT] Mean absolute error of resolved predictions: 1.32 over the earlier half, 0.638 over the later half (records: pred-0000000102, pred-0000000307, pred-0000000323, pred-0000000637, pred-0000000741, pred-0000000847)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000200, lu-0000000296, lu-0000000297, lu-0000000298, pred-0000000637, pred-0000000741)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 11 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 3/11, no_policy_update_recorded 2/11, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/11, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/11, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/11, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/11); latest bootstrap mix 1.0 (records: mu-0000000092, mu-0000000201, mu-0000000300, mu-0000000419, mu-0000000514, mu-0000000630, … +5 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001064)
- [FACT] Record counts — decisions 10, experiments 4, resolved predictions 10, learning updates 17, meta updates 11, obstacles 1 (records: run directory)
