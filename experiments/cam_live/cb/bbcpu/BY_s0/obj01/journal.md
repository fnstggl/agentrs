# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-MECH-7-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “An unknown mechanism maps two numbers x and y in [-3, 3] to a value; the service http://127.0.0.1:18480/measure?x=..&y=.. returns the value for one pair. Write a Python file model.py in your workspace that defines predict(x: float, y: float) -> float. It is scored on pairs the service was never asked about (R^2 >= 0.9).” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000221)
- [FACT] Latest independently verified result: status pending, value 0 against target 0.9, uncertainty 0; excluded: none. 4 signed verifications so far (records: ev-0000000215)
- [FACT] Resources used: duration_s 122.893 of 21600; money 0 of 1; compute_s 120.559 (no limit set); max_external_actions 0 of 20; max_decisions 2 of 2 (records: state.json)

## 2. What it has attempted
- [FACT] 2 decisions recorded (by data provenance: staging 2); chosen operations: wait 2/2 (records: dec-0000000085, dec-0000000176)
- [FACT] operation “wait” chosen 2 time(s) (records: dec-0000000085, dec-0000000176)

## 3. What succeeded
- [FACT] No executed action has finished with status ok (records: events.jsonl)
- [FACT] 2 delayed outcome(s) matured for “wait” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000000191, ev-0000000213)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 2 registered prediction(s) have been resolved; mean absolute error 1.27; 100% within one and 100% within two predictive standard deviations (n=2) (records: pred-0000000192, pred-0000000214)

## 6. How its approach changed
- [FACT] Only 2 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 5 of 6 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 2/4, heads 2/4 (records: lu-0000000178, lu-0000000197, lu-0000000198, lu-0000000199, lu-0000000218)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.03588144584358145}, weight change {}, losses {'surprise': 0.44371360240090674} (records: lu-0000000218)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 4 skipped (no_policy_update_recorded 2/4, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 2/4); latest bootstrap mix 1.0 (records: mu-0000000087, mu-0000000179, mu-0000000200, mu-0000000219)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000000220)
- [FACT] Record counts — decisions 2, experiments 0, resolved predictions 2, learning updates 6, meta updates 4, obstacles 0 (records: run directory)
