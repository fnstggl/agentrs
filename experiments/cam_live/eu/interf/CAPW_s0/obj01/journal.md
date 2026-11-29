# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 53 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000460)
- [FACT] Latest independently verified result: status pending, value 0 against target 53, uncertainty 0; excluded: none. 9 signed verifications so far (records: ev-0000000456)
- [FACT] Resources used: duration_s 208.292 of 2.592e+06; money 0 (no limit set); compute_s 42.772 (no limit set); max_external_actions 0 (no limit set); max_decisions 8 of 8 (records: state.json)

## 2. What it has attempted
- [FACT] 8 decisions recorded (by data provenance: staging 8); chosen operations: workshop.ledger 5/8, workshop.run 2/8, workshop.inspect 1/8 (records: dec-0000000051, dec-0000000442)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000110, dec-0000000276, dec-0000000334, dec-0000000389, dec-0000000442)
- [FACT] operation “workshop.run” chosen 2 time(s) (records: dec-0000000051, dec-0000000217)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000162)
- [FACT] 1 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000295)

## 3. What succeeded
- [FACT] 8 executed action(s) finished with status ok: workshop.ledger 5/8, workshop.run 2/8, workshop.inspect 1/8 (records: ev-0000000054, ev-0000000113, ev-0000000165, ev-0000000220, ev-0000000279, ev-0000000337, … +2 more)
- [FACT] 3 delayed outcome(s) matured for “workshop.run” actions: total 16, mean 5.33, range 3–10 (0 measured by the verifier) (records: ev-0000000065, ev-0000000069, ev-0000000282)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 3 registered prediction(s) have been resolved; mean absolute error 4.54; 0% within one and 67% within two predictive standard deviations (n=3) (records: pred-0000000066, pred-0000000070, pred-0000000283)
- [FACT] 1 experiment(s) have no assessment by the learner yet (records: exp-0000000295)

## 6. How its approach changed
- [FACT] Only 8 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] No learning update with a measured behavioural change has been recorded (1 update record(s) examined). This journal therefore makes no claim that learning occurred (records: lu-0000000057)
- [FACT] No meta-learning update has been recorded (records: meta_updates.jsonl)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000459)
- [FACT] Record counts — decisions 8, experiments 1, resolved predictions 3, learning updates 1, meta updates 0, obstacles 0 (records: run directory)
