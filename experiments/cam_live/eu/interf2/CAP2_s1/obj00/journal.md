# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-1-1-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 41 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000541)
- [FACT] Latest independently verified result: status pending, value 9 against target 41, uncertainty 0; excluded: none. 10 signed verifications so far (records: ev-0000000537)
- [FACT] Resources used: duration_s 219.104 of 2.592e+06; money 0 (no limit set); compute_s 52.4522 (no limit set); max_external_actions 0 (no limit set); max_decisions 8 of 8 (records: state.json)

## 2. What it has attempted
- [FACT] 8 decisions recorded (by data provenance: staging 8); chosen operations: workshop.ledger 5/8, workshop.run 2/8, workshop.inspect 1/8 (records: dec-0000000038, dec-0000000511)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000038, dec-0000000096, dec-0000000155, dec-0000000364, dec-0000000438)
- [FACT] operation “workshop.run” chosen 2 time(s) (records: dec-0000000289, dec-0000000511)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000214)

## 3. What succeeded
- [FACT] 8 executed action(s) finished with status ok: workshop.ledger 5/8, workshop.run 2/8, workshop.inspect 1/8 (records: ev-0000000041, ev-0000000099, ev-0000000158, ev-0000000217, ev-0000000292, ev-0000000367, … +2 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000226)
- [FACT] 3 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000051, ev-0000000108, ev-0000000167)
- [FACT] 3 delayed outcome(s) matured for “workshop.run” actions: total 17, mean 5.67, range 1–8 (0 measured by the verifier) (records: ev-0000000301, ev-0000000370, ev-0000000535)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 6 registered prediction(s) have been resolved; mean absolute error 2.21; 83% within one and 83% within two predictive standard deviations (n=6) (records: pred-0000000052, pred-0000000109, pred-0000000168, pred-0000000227, pred-0000000302, pred-0000000536)

## 6. How its approach changed
- [FACT] Only 8 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] No learning update with a measured behavioural change has been recorded (0 update record(s) examined). This journal therefore makes no claim that learning occurred (records: learning_updates.jsonl)
- [FACT] No meta-learning update has been recorded (records: meta_updates.jsonl)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000000540)
- [FACT] Record counts — decisions 8, experiments 0, resolved predictions 6, learning updates 0, meta updates 0, obstacles 0 (records: run directory)
