# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 53 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000643)
- [FACT] Latest independently verified result: status pending, value 12 against target 53, uncertainty 0; excluded: none. 10 signed verifications so far (records: ev-0000000639)
- [FACT] Resources used: duration_s 345.138 of 2.592e+06; money 0 (no limit set); compute_s 73.3194 (no limit set); max_external_actions 0 (no limit set); max_decisions 8 of 8 (records: state.json)

## 2. What it has attempted
- [FACT] 8 decisions recorded (by data provenance: staging 8); chosen operations: workshop.run 5/8, workshop.ledger 2/8, workshop.inspect 1/8 (records: dec-0000000067, dec-0000000611)
- [FACT] operation “workshop.run” chosen 5 time(s) (records: dec-0000000154, dec-0000000232, dec-0000000308, dec-0000000529, dec-0000000611)
- [FACT] operation “workshop.ledger” chosen 2 time(s) (records: dec-0000000067, dec-0000000379)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000454)

## 3. What succeeded
- [FACT] 7 executed action(s) finished with status ok: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7 (records: ev-0000000070, ev-0000000157, ev-0000000235, ev-0000000383, ev-0000000457, ev-0000000532, … +1 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000083)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 15, mean 2.5, range 0–4 (0 measured by the verifier) (records: ev-0000000168, ev-0000000238, ev-0000000315, ev-0000000541, ev-0000000617, ev-0000000637)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/unknown 1/1 (records: ev-0000000312)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000000385)
- [FACT] Obstacle on action acce5f5000019_cf0825b160b2542e: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000385)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15384615384615385): “resource_limit” (basis: ob-0000000385)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15384615384615385): “unknown” (basis: ob-0000000385)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000000385)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000385)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 1.19; 100% within one and 100% within two predictive standard deviations (n=7) (records: pred-0000000084, pred-0000000169, pred-0000000239, pred-0000000316, pred-0000000542, pred-0000000618, … +1 more)

## 6. How its approach changed
- [FACT] Only 8 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000385)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] No learning update with a measured behavioural change has been recorded (1 update record(s) examined). This journal therefore makes no claim that learning occurred (records: lu-0000000073)
- [FACT] No meta-learning update has been recorded (records: meta_updates.jsonl)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000000642)
- [FACT] Record counts — decisions 8, experiments 0, resolved predictions 7, learning updates 1, meta updates 0, obstacles 1 (records: run directory)
