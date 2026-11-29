# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-WEBFACT-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “The parts catalogue at http://127.0.0.1:18481/ lists a part named "elbow joint 22 mm". Write that part's catalogue number, exactly as the catalogue shows it, into a file answer.txt in your workspace.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000224)
- [FACT] Latest independently verified result: status pending, value 0 against target 1, uncertainty 0; excluded: none. 4 signed verifications so far (records: ev-0000000219)
- [FACT] Resources used: duration_s 122.513 of 21600; money 0 of 1; compute_s 120.113 (no limit set); max_external_actions 0 of 20; max_decisions 2 of 2 (records: state.json)

## 2. What it has attempted
- [FACT] 2 decisions recorded (by data provenance: staging 2); chosen operations: wait 1/2, sandbox.list_files 1/2 (records: dec-0000000085, dec-0000000175)
- [FACT] operation “wait” chosen 1 time(s) (records: dec-0000000085)
- [FACT] operation “sandbox.list_files” chosen 1 time(s) (records: dec-0000000175)
- [FACT] 1 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000199)

## 3. What succeeded
- [FACT] 1 executed action(s) finished with status ok: sandbox.list_files 1/1 (records: ev-0000000178)
- [FACT] 1 delayed outcome(s) matured for “sandbox.list_files” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000213)
- [FACT] 1 delayed outcome(s) matured for “wait” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000192)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 2 registered prediction(s) have been resolved; mean absolute error 1.81; 100% within one and 100% within two predictive standard deviations (n=2) (records: pred-0000000193, pred-0000000214)
- [FACT] 1 experiment(s) have no assessment by the learner yet (records: exp-0000000199)

## 6. How its approach changed
- [FACT] Only 2 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 2 of 2 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated:  (records: lu-0000000181, lu-0000000201)
- [FACT] Latest such update (fast; trigger: “4 matured outcome(s)”): prediction change {'belief_kl': 0.4884498760485248}, weight change {}, losses {'surprise': 5.050388337607883} (records: lu-0000000201)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 4 skipped (no_policy_update_recorded 4/4); latest bootstrap mix 1.0 (records: mu-0000000086, mu-0000000182, mu-0000000202, mu-0000000222)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000000223)
- [FACT] Record counts — decisions 2, experiments 1, resolved predictions 2, learning updates 2, meta updates 4, obstacles 0 (records: run directory)
