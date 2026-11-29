# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 14 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000086)
- [FACT] Latest independently verified result: status pending, value 0 against target 14, uncertainty 0; excluded: none. 4 signed verifications so far (records: ev-0000000082)
- [FACT] Resources used: duration_s 75.4687 of 2.592e+06; money 0 (no limit set); compute_s 9.36393 (no limit set); max_external_actions 0 (no limit set); max_decisions 2 of 2 (records: state.json)

## 2. What it has attempted
- [FACT] 2 decisions recorded (by data provenance: staging 2); chosen operations: workshop.ledger 1/2, workshop.run 1/2 (records: dec-0000000021, dec-0000000060)
- [FACT] operation “workshop.ledger” chosen 1 time(s) (records: dec-0000000021)
- [FACT] operation “workshop.run” chosen 1 time(s) (records: dec-0000000060)

## 3. What succeeded
- [FACT] 2 executed action(s) finished with status ok: workshop.ledger 1/2, workshop.run 1/2 (records: ev-0000000024, ev-0000000063)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000031)
- [FACT] 2 delayed outcome(s) matured for “workshop.run” actions: total 4, mean 2, range 2–2 (0 measured by the verifier) (records: ev-0000000070, ev-0000000081)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 2 registered prediction(s) have been resolved; mean absolute error 1.38; 100% within one and 100% within two predictive standard deviations (n=2) (records: pred-0000000032, pred-0000000071)

## 6. How its approach changed
- [FACT] Only 2 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 2 of 2 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated:  (records: lu-0000000066, lu-0000000077)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.43949568915854165}, weight change {}, losses {'surprise': 2.757343483816386} (records: lu-0000000077)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 2 skipped (no_policy_update_recorded 2/2); latest bootstrap mix 1.0 (records: mu-0000000027, mu-0000000067)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000000085)
- [FACT] Record counts — decisions 2, experiments 0, resolved predictions 2, learning updates 2, meta updates 2, obstacles 0 (records: run directory)
