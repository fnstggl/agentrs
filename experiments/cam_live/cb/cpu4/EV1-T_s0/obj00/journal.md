# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `EV1-T-MECH-7-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “An unknown mechanism maps two numbers x and y in [-3, 3] to a value; the service http://127.0.0.1:42827/measure?x=..&y=.. returns the value for one pair. Write a Python file model.py in your workspace that defines predict(x: float, y: float) -> float. It is scored on pairs the service was never asked about (R^2 >= 0.9).” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000319)
- [FACT] Latest independently verified result: status pending, value 0 against target 0.9, uncertainty 0; excluded: none. 5 signed verifications so far (records: ev-0000000313)
- [FACT] Resources used: duration_s 247.958 of 21600; money 0 of 1; compute_s 244.526 (no limit set); max_external_actions 0 of 30; max_decisions 3 of 3 (records: state.json)

## 2. What it has attempted
- [FACT] 3 decisions recorded (by data provenance: staging 3); chosen operations: wait 3/3 (records: dec-0000000085, dec-0000000276)
- [FACT] operation “wait” chosen 3 time(s) (records: dec-0000000085, dec-0000000175, dec-0000000276)

## 3. What succeeded
- [FACT] No executed action has finished with status ok (records: events.jsonl)
- [FACT] 3 delayed outcome(s) matured for “wait” actions: total 0, mean 0, range 0–0 (3 measured by the verifier) (records: ev-0000000191, ev-0000000289, ev-0000000305)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 3 registered prediction(s) have been resolved; mean absolute error 1.18; 100% within one and 100% within two predictive standard deviations (n=3) (records: pred-0000000192, pred-0000000290, pred-0000000306)

## 6. How its approach changed
- [FACT] Only 3 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 4 of 4 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated:  (records: lu-0000000177, lu-0000000278, lu-0000000297, lu-0000000316)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.03723448299061387}, weight change {}, losses {'surprise': 0.42824647957770196} (records: lu-0000000316)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 5 skipped (no_policy_update_recorded 5/5); latest bootstrap mix 1.0 (records: mu-0000000086, mu-0000000178, mu-0000000279, mu-0000000298, mu-0000000317)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000000318)
- [FACT] Record counts — decisions 3, experiments 0, resolved predictions 3, learning updates 4, meta updates 5, obstacles 0 (records: run directory)
