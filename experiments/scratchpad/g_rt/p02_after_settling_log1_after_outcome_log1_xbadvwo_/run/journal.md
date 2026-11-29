# CAM Live research journal — run run

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `obj_crash` (mode diagnostic, data provenance diagnostic) — records of this objective carry that provenance: “Reach 10000 adopters in the lab world before time runs out.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000144)
- [FACT] Latest independently verified result: status pending, value 9 against target 10000, uncertainty 0; excluded: none. 12 signed verifications so far (records: ev-0000000138)
- [FACT] Secondary measurement (kept apart from the objective): lab.budget.spent = 6.9 (records: ev-0000000138)
- [FACT] Resources used: duration_s 529200 of 1.2096e+06; money 6.9 of 1000; compute_s 0.0242721 (no limit set); max_external_actions 6 (no limit set); max_decisions 9 of 9 (records: state.json)

## 2. What it has attempted
- [FACT] 9 decisions recorded (by data provenance: diagnostic 9); chosen operations: lab.act 3/9, lab.probe 3/9, wait 3/9 (records: dec-0000000012, dec-0000000110)
- [FACT] operation “lab.act” chosen 3 time(s) (records: dec-0000000012, dec-0000000049, dec-0000000087)
- [FACT] operation “lab.probe” chosen 3 time(s) (records: dec-0000000023, dec-0000000061, dec-0000000099)
- [FACT] operation “wait” chosen 3 time(s) (records: dec-0000000034, dec-0000000072, dec-0000000110)

## 3. What succeeded
- [FACT] 6 executed action(s) finished with status ok: lab.act 3/6, lab.probe 3/6 (records: ev-0000000015, ev-0000000026, ev-0000000052, ev-0000000064, ev-0000000090, ev-0000000102)
- [FACT] 3 delayed outcome(s) matured for “lab.act” actions: total 9, mean 3, range 1–6 (0 measured by the verifier) (records: ev-0000000043, ev-0000000081, ev-0000000133)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 3 registered prediction(s) have been resolved; mean absolute error 1.83; 67% within one and 67% within two predictive standard deviations (n=3) (records: pred-0000000044, pred-0000000082, pred-0000000134)

## 6. How its approach changed
- [FACT] Only 9 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 3 of 3 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 3/3 (records: lu-0000000055, lu-0000000093, lu-0000000142)
- [FACT] Latest such update (frequent; trigger: “1 matured outcome(s)”): prediction change {'probe': 0.01}, weight change {'heads': 0.01}, losses {} (records: lu-0000000142)
- [FACT] No meta-learning update has been recorded (records: meta_updates.jsonl)

## 8. Record index
- [FACT] Current learner checkpoint: g-b25106a658da (generation 11) (records: ev-0000000143)
- [FACT] The process was restarted 2 time(s) and resumed from persisted state (records: ev-0000000121, ev-0000000135)
- [FACT] Record counts — decisions 9, experiments 0, resolved predictions 3, learning updates 3, meta updates 0, obstacles 0 (records: run directory)
