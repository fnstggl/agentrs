# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 20 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000124)
- [FACT] Latest independently verified result: status pending, value 0 against target 20, uncertainty 0; excluded: none. 5 signed verifications so far (records: ev-0000000119)
- [FACT] Resources used: duration_s 198.529 of 2.592e+06; money 0 (no limit set); compute_s 17.381 (no limit set); max_external_actions 0 (no limit set); max_decisions 3 of 3 (records: state.json)

## 2. What it has attempted
- [FACT] 3 decisions recorded (by data provenance: staging 3); chosen operations: workshop.run 3/3 (records: dec-0000000021, dec-0000000096)
- [FACT] operation “workshop.run” chosen 3 time(s) (records: dec-0000000021, dec-0000000058, dec-0000000096)

## 3. What succeeded
- [FACT] 3 executed action(s) finished with status ok: workshop.run 3/3 (records: ev-0000000024, ev-0000000061, ev-0000000099)
- [FACT] 4 delayed outcome(s) matured for “workshop.run” actions: total 8, mean 2, range 1–3 (0 measured by the verifier) (records: ev-0000000031, ev-0000000066, ev-0000000104, ev-0000000117)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 3 registered prediction(s) have been resolved; mean absolute error 0.763; 100% within one and 100% within two predictive standard deviations (n=3) (records: pred-0000000032, pred-0000000105, pred-0000000118)

## 6. How its approach changed
- [FACT] Only 3 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 4 of 4 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated:  (records: lu-0000000064, lu-0000000102, lu-0000000113, lu-0000000122)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.11208723457787878}, weight change {}, losses {'surprise': 1.3889574489304897} (records: lu-0000000122)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 3 skipped (no_policy_update_recorded 3/3); latest bootstrap mix 1.0 (records: mu-0000000027, mu-0000000065, mu-0000000103)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000000123)
- [FACT] Record counts — decisions 3, experiments 0, resolved predictions 3, learning updates 4, meta updates 3, obstacles 0 (records: run directory)
