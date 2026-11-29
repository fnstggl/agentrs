# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-1-1-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 76 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001307)
- [FACT] Latest independently verified result: status pending, value 0 against target 76, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001302)
- [FACT] Resources used: duration_s 233.089 of 2.592e+06; money 0 (no limit set); compute_s 146.217 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 13/15, workshop.run 1/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001278)
- [FACT] operation “workshop.ledger” chosen 13 time(s) (records: dec-0000000066, dec-0000000153, dec-0000000238, dec-0000000490, dec-0000000578, dec-0000000665, … +7 more)
- [FACT] operation “workshop.run” chosen 1 time(s) (records: dec-0000000326)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000403)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.ledger 13/14, workshop.inspect 1/14 (records: ev-0000000069, ev-0000000156, ev-0000000241, ev-0000000407, ev-0000000493, ev-0000000581, … +8 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000426)
- [FACT] 13 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000085, ev-0000000169, ev-0000000260, ev-0000000505, ev-0000000599, ev-0000000693, … +7 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.run” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000673, ev-0000000675)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/unknown 1/1 (records: ev-0000000330)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000000412)
- [FACT] Obstacle on action a44f987000048_55669b1f184ce9f7: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000412)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3125): “resource_limit” (basis: ob-0000000412)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.125): “unknown” (basis: ob-0000000412)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “invalid_arguments” (basis: ob-0000000412)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “stale_observation” (basis: ob-0000000412)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 16 registered prediction(s) have been resolved; mean absolute error 0.498; 100% within one and 100% within two predictive standard deviations (n=16) (records: pred-0000000086, pred-0000000170, pred-0000000261, pred-0000000427, pred-0000000506, pred-0000000600, … +10 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 5/7, workshop.run 1/7, workshop.inspect 1/7; second half: workshop.ledger 8/8 (total-variation distance 0.29) (records: dec-0000000066, dec-0000000578, dec-0000000665, dec-0000001278)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.29 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000578, dec-0000000665, dec-0000001278)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000412)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 9/18, heads 9/18 (records: lu-0000000159, lu-0000000244, lu-0000000245, lu-0000000246, lu-0000000333, lu-0000000411, … +18 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.006948876237307215}, weight change {}, losses {'surprise': 0.35600257071821284} (records: lu-0000001305)
- [FACT] Mean absolute error of resolved predictions: 0.781 over the earlier half, 0.216 over the later half (records: pred-0000000086, pred-0000000170, pred-0000000261, pred-0000000694, pred-0000000777, pred-0000000864)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000159, lu-0000000244, lu-0000000245, lu-0000000246, pred-0000000694, pred-0000000777)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 13/15, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 2/15); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000160, mu-0000000247, mu-0000000334, mu-0000000413, mu-0000000498, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001306)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 16, learning updates 25, meta updates 15, obstacles 1 (records: run directory)
