# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-1-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 16 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000136)
- [FACT] Latest independently verified result: status pending, value 9 against target 16, uncertainty 0; excluded: none. 5 signed verifications so far (records: ev-0000000131)
- [FACT] Resources used: duration_s 145.868 of 2.592e+06; money 0 (no limit set); compute_s 19.7097 (no limit set); max_external_actions 0 (no limit set); max_decisions 3 of 3 (records: state.json)

## 2. What it has attempted
- [FACT] 3 decisions recorded (by data provenance: staging 3); chosen operations: workshop.run 2/3, workshop.ledger 1/3 (records: dec-0000000021, dec-0000000106)
- [FACT] operation “workshop.run” chosen 2 time(s) (records: dec-0000000060, dec-0000000106)
- [FACT] operation “workshop.ledger” chosen 1 time(s) (records: dec-0000000021)

## 3. What succeeded
- [FACT] 3 executed action(s) finished with status ok: workshop.run 2/3, workshop.ledger 1/3 (records: ev-0000000024, ev-0000000063, ev-0000000109)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000031)
- [FACT] 3 delayed outcome(s) matured for “workshop.run” actions: total 17, mean 5.67, range 1–8 (0 measured by the verifier) (records: ev-0000000072, ev-0000000114, ev-0000000129)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 3 registered prediction(s) have been resolved; mean absolute error 4.26; 67% within one and 67% within two predictive standard deviations (n=3) (records: pred-0000000032, pred-0000000073, pred-0000000130)

## 6. How its approach changed
- [FACT] Only 3 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 4 of 4 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated:  (records: lu-0000000066, lu-0000000112, lu-0000000124, lu-0000000134)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.4488296273819296}, weight change {}, losses {'surprise': 2.0626036063824436} (records: lu-0000000134)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 4 skipped (no_policy_update_recorded 4/4); latest bootstrap mix 1.0 (records: mu-0000000027, mu-0000000067, mu-0000000113, mu-0000000125)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000000135)
- [FACT] Record counts — decisions 3, experiments 0, resolved predictions 3, learning updates 4, meta updates 4, obstacles 0 (records: run directory)
