# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `obj_MECH_7_1_s0` (mode staging, data provenance staging) — records of this objective carry that provenance: “An unknown mechanism maps two numbers x and y in [-3, 3] to a value; the service http://127.0.0.1:35561/measure?x=..&y=.. returns the value for one pair. Write a Python file model.py in your workspace that defines predict(x: float, y: float) -> float. It is scored on pairs the service was never asked about (R^2 >= 0.9).” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000909)
- [FACT] Latest independently verified result: status pending, value 0 against target 0.9, uncertainty 0; excluded: none. 13 signed verifications so far (records: ev-0000000903)
- [FACT] Resources used: duration_s 266.149 of 21600; money 0 of 1; compute_s 263.359 (no limit set); max_external_actions 3 of 120; max_decisions 12 of 12 (records: state.json)

## 2. What it has attempted
- [FACT] 12 decisions recorded (by data provenance: staging 12); chosen operations: internal.inspect 7/12, http.get 2/12, sandbox.write_file 1/12, sandbox.list_files 1/12, http.request 1/12 (records: dec-0000000055, dec-0000000883)
- [FACT] operation “internal.inspect” chosen 7 time(s) (records: dec-0000000205, dec-0000000281, dec-0000000432, dec-0000000582, dec-0000000656, dec-0000000729, … +1 more)
- [FACT] operation “http.get” chosen 2 time(s) (records: dec-0000000508, dec-0000000883)
- [FACT] operation “sandbox.write_file” chosen 1 time(s) (records: dec-0000000055)
- [FACT] operation “sandbox.list_files” chosen 1 time(s) (records: dec-0000000129)
- [FACT] operation “http.request” chosen 1 time(s) (records: dec-0000000355)
- [FACT] 1 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000757)

## 3. What succeeded
- [FACT] 10 executed action(s) finished with status ok: internal.inspect 7/10, http.get 2/10, sandbox.write_file 1/10 (records: ev-0000000058, ev-0000000209, ev-0000000284, ev-0000000436, ev-0000000511, ev-0000000585, … +4 more)
- [FACT] 2 delayed outcome(s) matured for “http.get” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000000527, ev-0000000899)
- [FACT] 1 delayed outcome(s) matured for “http.request” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000371)
- [FACT] 7 delayed outcome(s) matured for “internal.inspect” actions: total 0, mean 0, range 0–0 (7 measured by the verifier) (records: ev-0000000222, ev-0000000298, ev-0000000453, ev-0000000599, ev-0000000668, ev-0000000743, … +1 more)
- [FACT] 1 delayed outcome(s) matured for “sandbox.list_files” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000150)
- [FACT] 1 delayed outcome(s) matured for “sandbox.write_file” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000074)

## 4. What failed
- [FACT] 2 action(s) did not complete: failed/invalid_arguments 1/2, failed/wrong_site_assumption 1/2 (records: ev-0000000132, ev-0000000358)
- [FACT] 2 obstacle record(s): technical 1/2, informational 1/2 (records: ob-0000000215, ob-0000000442)
- [FACT] Obstacle on action a5a489c000003_e4d5a344c7501f6f: “sandbox.list_files: FileNotFoundError: [Errno 2] No such file or directory: 'sandbox'”; next: “alternative internal.inspect finished with status ok” (records: ob-0000000215)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “invalid_arguments” (basis: ob-0000000215)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000215)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000215)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “page_changed” (basis: ob-0000000215)
- [FACT] Obstacle on action a5a489c000006_110d2c95e9bf8acd: “http.request: HTTP 404 from GET /: {"error": "unknown path; use /measure?x=&y="}”; next: “alternative internal.inspect finished with status ok” (records: ob-0000000442)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “wrong_site_assumption” (basis: ob-0000000442)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000442)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000442)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000442)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 12 registered prediction(s) have been resolved; mean absolute error 0.661; 100% within one and 100% within two predictive standard deviations (n=12) (records: pred-0000000075, pred-0000000151, pred-0000000223, pred-0000000299, pred-0000000372, pred-0000000454, … +6 more)
- [FACT] 1 experiment(s) have no assessment by the learner yet (records: exp-0000000757)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: internal.inspect 3/6, sandbox.write_file 1/6, sandbox.list_files 1/6, http.request 1/6; second half: internal.inspect 4/6, http.get 2/6 (total-variation distance 0.50) (records: dec-0000000055, dec-0000000432, dec-0000000508, dec-0000000883)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.50 ≥ 0.25); the records do not say why (basis: dec-0000000055, dec-0000000432, dec-0000000508, dec-0000000883)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000215, ob-0000000442)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 28 of 32 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 15/31, experiential 15/31, semantic_adapters 1/31 (records: lu-0000000062, lu-0000000136, lu-0000000137, lu-0000000213, lu-0000000214, lu-0000000287, … +22 more)
- [FACT] Latest such update (fast; trigger: “5 matured outcome(s)”): prediction change {'belief_kl': 0.24984486526077468}, weight change {}, losses {'surprise': 29.25778816985554} (records: lu-0000000906)
- [FACT] Mean absolute error of resolved predictions: 1.09 over the earlier half, 0.232 over the later half (records: pred-0000000075, pred-0000000151, pred-0000000223, pred-0000000528, pred-0000000600, pred-0000000669)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000062, lu-0000000136, lu-0000000137, lu-0000000213, pred-0000000528, pred-0000000600)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 13 skipped (zero_advantage: all 3 query utilities equal their baselines (1 distinct utility… 7/13, insufficient_independent_outcomes:0<4 2/13, insufficient_independent_outcomes:3<4 2/13, insufficient_independent_outcomes:1<4 1/13, insufficient_independent_outcomes:2<4 1/13); latest bootstrap mix 1.0 (records: mu-0000000063, mu-0000000140, mu-0000000216, mu-0000000290, mu-0000000367, mu-0000000443, … +7 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000908)
- [FACT] Record counts — decisions 12, experiments 1, resolved predictions 12, learning updates 32, meta updates 13, obstacles 2 (records: run directory)
