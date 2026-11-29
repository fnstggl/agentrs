# CAM Live research journal — run run

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `obj_g` (mode diagnostic, data provenance diagnostic) — records of this objective carry that provenance: “Reach 10000 adopters in the lab world before time runs out.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000153)
- [FACT] Latest independently verified result: status pending, value 9 against target 10000, uncertainty 0; excluded: none. 12 signed verifications so far (records: ev-0000000147)
- [FACT] Secondary measurement (kept apart from the objective): lab.budget.spent = 8 (records: ev-0000000147)
- [FACT] Resources used: duration_s 435600 of 1.2096e+06; money 8 of 100; compute_s 0.00347496 (no limit set); max_external_actions 4 (no limit set); max_decisions 8 of 8 (records: state.json)

## 2. What it has attempted
- [FACT] 8 decisions recorded (by data provenance: diagnostic 8); chosen operations: lab.act 4/8, wait 4/8 (records: dec-0000000013, dec-0000000109)
- [FACT] operation “lab.act” chosen 4 time(s) (records: dec-0000000013, dec-0000000038, dec-0000000065, dec-0000000095)
- [FACT] operation “wait” chosen 4 time(s) (records: dec-0000000024, dec-0000000050, dec-0000000079, dec-0000000109)

## 3. What succeeded
- [FACT] 4 executed action(s) finished with status ok: lab.act 4/4 (records: ev-0000000016, ev-0000000041, ev-0000000068, ev-0000000098)
- [FACT] 8 delayed outcome(s) matured for “lab.act” actions: total 28, mean 3.5, range 0–9 (8 measured by the verifier) (records: ev-0000000031, ev-0000000058, ev-0000000074, ev-0000000088, ev-0000000104, ev-0000000125, … +2 more)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 3; 12% within one and 62% within two predictive standard deviations (n=8) (records: pred-0000000032, pred-0000000059, pred-0000000075, pred-0000000089, pred-0000000105, pred-0000000126, … +2 more)

## 6. How its approach changed
- [FACT] Only 8 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 8 of 8 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/8 (records: lu-0000000044, lu-0000000071, lu-0000000081, lu-0000000101, lu-0000000111, lu-0000000131, … +2 more)
- [FACT] Latest such update (frequent; trigger: “1 matured outcome(s)”): prediction change {'probe': 0.01}, weight change {'heads': 0.01}, losses {} (records: lu-0000000151)
- [FACT] Mean absolute error of resolved predictions: 2.62 over the earlier half, 3.38 over the later half (records: pred-0000000032, pred-0000000059, pred-0000000075, pred-0000000105, pred-0000000126, pred-0000000136)
- [FACT] No meta-learning update has been recorded (records: meta_updates.jsonl)

## 8. Record index
- [FACT] Current learner checkpoint: g-ded673b036e5 (generation 12) (records: ev-0000000152)
- [FACT] Record counts — decisions 8, experiments 0, resolved predictions 8, learning updates 8, meta updates 0, obstacles 0 (records: run directory)
