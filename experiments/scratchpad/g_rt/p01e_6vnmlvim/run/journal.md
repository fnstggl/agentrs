# CAM Live research journal — run run

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `obj_g` (mode diagnostic, data provenance diagnostic) — records of this objective carry that provenance: “Reach 3 adopters in the lab world before time runs out.” (records: ev-0000000000)
- [FACT] Run status: completed — “verifier status achieved: value 3.0 against target 3.0” (records: ev-0000000074)
- [FACT] Latest independently verified result: status achieved, value 3 against target 3, uncertainty 0; excluded: none. 5 signed verifications so far (records: ev-0000000058)
- [FACT] Secondary measurement (kept apart from the objective): lab.budget.spent = 4 (records: ev-0000000058)
- [FACT] Resources used: duration_s 266400 of 1.2096e+06; money 4 of 100; compute_s 0.00152467 (no limit set); max_external_actions 2 (no limit set); max_decisions 4 of 10000 (records: state.json)

## 2. What it has attempted
- [FACT] 4 decisions recorded (by data provenance: diagnostic 4); chosen operations: lab.act 2/4, wait 2/4 (records: dec-0000000014, dec-0000000048)
- [FACT] operation “lab.act” chosen 2 time(s) (records: dec-0000000014, dec-0000000037)
- [FACT] operation “wait” chosen 2 time(s) (records: dec-0000000025, dec-0000000048)
- [FACT] 1 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000010)

## 3. What succeeded
- [FACT] 2 executed action(s) finished with status ok: lab.act 2/2 (records: ev-0000000017, ev-0000000040)
- [FACT] 2 delayed outcome(s) matured for “lab.act” actions: total 3, mean 1.5, range 0–3 (2 measured by the verifier) (records: ev-0000000056, ev-0000000067)
- [HYPOTHESIS] The learner assesses 1 of its experiment(s) as supporting their registered hypothesis (its own judgement; the runtime does not test hypotheses, and the actual outcomes are the runtime's experiment_outcome records) (basis: exp-0000000010)
- [FACT] The objective was verified as achieved (records: ev-0000000058)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 2 registered prediction(s) have been resolved; mean absolute error 776; 0% within one and 0% within two predictive standard deviations (n=2) (records: pred-0000000057, pred-0000000068)

## 6. How its approach changed
- [FACT] Only 4 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 2 of 2 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 2/2 (records: lu-0000000062, lu-0000000072)
- [FACT] Latest such update (frequent; trigger: “1 matured outcome(s)”): prediction change {'probe': 0.01}, weight change {'heads': 0.01}, losses {} (records: lu-0000000072)
- [FACT] No meta-learning update has been recorded (records: meta_updates.jsonl)

## 8. Record index
- [FACT] Current learner checkpoint: g-e7acf3fe6c2f (generation 6) (records: ev-0000000073)
- [FACT] Record counts — decisions 4, experiments 1, resolved predictions 2, learning updates 2, meta updates 0, obstacles 0 (records: run directory)
