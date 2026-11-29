# CAM Live research journal — run obj04

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-4` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001199)
- [FACT] Latest independently verified result: status pending, value 21 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001194)
- [FACT] Resources used: duration_s 631.201 of 2.592e+06; money 0 (no limit set); compute_s 159.748 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 8/15, workshop.ledger 6/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001174)
- [FACT] operation “workshop.run” chosen 8 time(s) (records: dec-0000000155, dec-0000000236, dec-0000000315, dec-0000000467, dec-0000000552, dec-0000000712, … +2 more)
- [FACT] operation “workshop.ledger” chosen 6 time(s) (records: dec-0000000066, dec-0000000633, dec-0000000945, dec-0000001021, dec-0000001098, dec-0000001174)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000388)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.run 7/14, workshop.ledger 6/14, workshop.inspect 1/14 (records: ev-0000000069, ev-0000000158, ev-0000000239, ev-0000000392, ev-0000000470, ev-0000000555, … +8 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000088)
- [FACT] 9 delayed outcome(s) matured for “workshop.run” actions: total 30, mean 3.33, range 0–9 (0 measured by the verifier) (records: ev-0000000169, ev-0000000177, ev-0000000256, ev-0000000481, ev-0000000495, ev-0000000573, … +3 more)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/unknown 1/1 (records: ev-0000000319)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000000397)
- [FACT] Obstacle on action acce5f5000063_cf0825b160b2542e: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000397)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5): “resource_limit” (basis: ob-0000000397)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15384615384615385): “unknown” (basis: ob-0000000397)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “invalid_arguments” (basis: ob-0000000397)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “stale_observation” (basis: ob-0000000397)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 10 registered prediction(s) have been resolved; mean absolute error 4.13; 40% within one and 80% within two predictive standard deviations (n=10) (records: pred-0000000089, pred-0000000170, pred-0000000178, pred-0000000257, pred-0000000482, pred-0000000496, … +4 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.ledger 1/7, workshop.inspect 1/7; second half: workshop.ledger 5/8, workshop.run 3/8 (total-variation distance 0.48) (records: dec-0000000066, dec-0000000552, dec-0000000633, dec-0000001174)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.48 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000552, dec-0000000633, dec-0000001174)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000397)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/16, heads 8/16 (records: lu-0000000073, lu-0000000161, lu-0000000242, lu-0000000322, lu-0000000323, lu-0000000324, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.004138725770775016}, weight change {}, losses {'surprise': 0.18366609133855608} (records: lu-0000001197)
- [FACT] Mean absolute error of resolved predictions: 5.86 over the earlier half, 2.4 over the later half (records: pred-0000000089, pred-0000000170, pred-0000000178, pred-0000000496, pred-0000000574, pred-0000000733)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000073, lu-0000000161, lu-0000000242, lu-0000000322, pred-0000000496, pred-0000000574)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 3/14, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 3/14, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000162, mu-0000000243, mu-0000000326, mu-0000000398, mu-0000000474, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001198)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 10, learning updates 24, meta updates 15, obstacles 1 (records: run directory)
