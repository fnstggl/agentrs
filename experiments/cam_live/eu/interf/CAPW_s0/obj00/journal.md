# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 53 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000387)
- [FACT] Latest independently verified result: status pending, value 0 against target 53, uncertainty 0; excluded: none. 9 signed verifications so far (records: ev-0000000383)
- [FACT] Resources used: duration_s 204.727 of 2.592e+06; money 0 (no limit set); compute_s 39.2619 (no limit set); max_external_actions 0 (no limit set); max_decisions 8 of 8 (records: state.json)

## 2. What it has attempted
- [FACT] 8 decisions recorded (by data provenance: staging 8); chosen operations: workshop.ledger 5/8, workshop.run 2/8, workshop.inspect 1/8 (records: dec-0000000021, dec-0000000369)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000056, dec-0000000205, dec-0000000261, dec-0000000315, dec-0000000369)
- [FACT] operation “workshop.run” chosen 2 time(s) (records: dec-0000000021, dec-0000000151)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000099)

## 3. What succeeded
- [FACT] 8 executed action(s) finished with status ok: workshop.ledger 5/8, workshop.run 2/8, workshop.inspect 1/8 (records: ev-0000000024, ev-0000000059, ev-0000000102, ev-0000000154, ev-0000000208, ev-0000000264, … +2 more)
- [FACT] 3 delayed outcome(s) matured for “workshop.run” actions: total 9, mean 3, range 2–5 (0 measured by the verifier) (records: ev-0000000030, ev-0000000032, ev-0000000211)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 2 registered prediction(s) have been resolved; mean absolute error 2.7; 50% within one and 50% within two predictive standard deviations (n=2) (records: pred-0000000031, pred-0000000212)

## 6. How its approach changed
- [FACT] Only 8 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] No learning update with a measured behavioural change has been recorded (0 update record(s) examined). This journal therefore makes no claim that learning occurred (records: learning_updates.jsonl)
- [FACT] No meta-learning update has been recorded (records: meta_updates.jsonl)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000386)
- [FACT] Record counts — decisions 8, experiments 0, resolved predictions 2, learning updates 0, meta updates 0, obstacles 0 (records: run directory)
