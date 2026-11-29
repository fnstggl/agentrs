# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001188)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001183)
- [FACT] Resources used: duration_s 447.884 of 2.592e+06; money 0 (no limit set); compute_s 141.617 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 9/15, workshop.run 5/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001163)
- [FACT] operation “workshop.ledger” chosen 9 time(s) (records: dec-0000000147, dec-0000000624, dec-0000000700, dec-0000000777, dec-0000000855, dec-0000000931, … +3 more)
- [FACT] operation “workshop.run” chosen 5 time(s) (records: dec-0000000066, dec-0000000303, dec-0000000375, dec-0000000465, dec-0000000546)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000227)
- [FACT] 1 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000004)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.ledger 9/14, workshop.run 4/14, workshop.inspect 1/14 (records: ev-0000000069, ev-0000000150, ev-0000000230, ev-0000000379, ev-0000000468, ev-0000000549, … +8 more)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 22, mean 3.67, range 0–7 (0 measured by the verifier) (records: ev-0000000087, ev-0000000089, ev-0000000392, ev-0000000406, ev-0000000487, ev-0000000566)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/unknown 1/1 (records: ev-0000000307)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000000384)
- [FACT] Obstacle on action acce5f5000033_ceb181b02860b703: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status ok” (records: ob-0000000384)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “unknown” (basis: ob-0000000384)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000000384)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000384)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000384)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 6 registered prediction(s) have been resolved; mean absolute error 2.02; 50% within one and 100% within two predictive standard deviations (n=6) (records: pred-0000000088, pred-0000000090, pred-0000000393, pred-0000000407, pred-0000000488, pred-0000000567)
- [FACT] 1 experiment(s) have no assessment by the learner yet (records: exp-0000000004)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.ledger 1/7, workshop.inspect 1/7; second half: workshop.ledger 8/8 (total-variation distance 0.86) (records: dec-0000000066, dec-0000000546, dec-0000000624, dec-0000001163)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.86 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000546, dec-0000000624, dec-0000001163)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/17, heads 8/17, semantic_adapters 1/17 (records: lu-0000000153, lu-0000000154, lu-0000000155, lu-0000000233, lu-0000000310, lu-0000000383, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.004760532586572341}, weight change {}, losses {'surprise': 0.20531503507851015} (records: lu-0000001186)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 15/15); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000156, mu-0000000234, mu-0000000311, mu-0000000385, mu-0000000474, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001187)
- [FACT] Record counts — decisions 15, experiments 1, resolved predictions 6, learning updates 25, meta updates 15, obstacles 1 (records: run directory)
