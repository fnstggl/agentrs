# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 53 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000565)
- [FACT] Latest independently verified result: status pending, value 21 against target 53, uncertainty 0; excluded: none. 10 signed verifications so far (records: ev-0000000561)
- [FACT] Resources used: duration_s 336.078 of 2.592e+06; money 0 (no limit set); compute_s 59.3554 (no limit set); max_external_actions 0 (no limit set); max_decisions 8 of 8 (records: state.json)

## 2. What it has attempted
- [FACT] 8 decisions recorded (by data provenance: staging 8); chosen operations: workshop.run 4/8, workshop.ledger 3/8, workshop.inspect 1/8 (records: dec-0000000038, dec-0000000533)
- [FACT] operation “workshop.run” chosen 4 time(s) (records: dec-0000000096, dec-0000000233, dec-0000000459, dec-0000000533)
- [FACT] operation “workshop.ledger” chosen 3 time(s) (records: dec-0000000038, dec-0000000308, dec-0000000385)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000160)

## 3. What succeeded
- [FACT] 8 executed action(s) finished with status ok: workshop.run 4/8, workshop.ledger 3/8, workshop.inspect 1/8 (records: ev-0000000041, ev-0000000099, ev-0000000163, ev-0000000236, ev-0000000311, ev-0000000388, … +2 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000051)
- [FACT] 5 delayed outcome(s) matured for “workshop.run” actions: total 23, mean 4.6, range 2–7 (0 measured by the verifier) (records: ev-0000000108, ev-0000000166, ev-0000000314, ev-0000000539, ev-0000000559)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 5 registered prediction(s) have been resolved; mean absolute error 2.68; 60% within one and 100% within two predictive standard deviations (n=5) (records: pred-0000000052, pred-0000000109, pred-0000000315, pred-0000000540, pred-0000000560)

## 6. How its approach changed
- [FACT] Only 8 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] No learning update with a measured behavioural change has been recorded (0 update record(s) examined). This journal therefore makes no claim that learning occurred (records: learning_updates.jsonl)
- [FACT] No meta-learning update has been recorded (records: meta_updates.jsonl)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000000564)
- [FACT] Record counts — decisions 8, experiments 0, resolved predictions 5, learning updates 0, meta updates 0, obstacles 0 (records: run directory)
