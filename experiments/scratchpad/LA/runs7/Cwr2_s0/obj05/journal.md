# CAM Live research journal — run obj05

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-5` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001331)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001326)
- [FACT] Resources used: duration_s 1097.44 of 2.592e+06; money 0 (no limit set); compute_s 181.128 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 11/15, workshop.run 3/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001304)
- [FACT] operation “workshop.ledger” chosen 11 time(s) (records: dec-0000000066, dec-0000000153, dec-0000000408, dec-0000000496, dec-0000000673, dec-0000000761, … +5 more)
- [FACT] operation “workshop.run” chosen 3 time(s) (records: dec-0000000240, dec-0000000592, dec-0000000848)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000318)

## 3. What succeeded
- [FACT] 12 executed action(s) finished with status ok: workshop.ledger 11/12, workshop.inspect 1/12 (records: ev-0000000069, ev-0000000156, ev-0000000322, ev-0000000411, ev-0000000499, ev-0000000677, … +6 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000341)
- [FACT] 11 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000084, ev-0000000174, ev-0000000428, ev-0000000516, ev-0000000692, ev-0000000782, … +5 more)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000518, ev-0000000520, ev-0000000959, ev-0000000963, ev-0000001041, ev-0000001047)

## 4. What failed
- [FACT] 3 action(s) did not complete: failed/unknown 3/3 (records: ev-0000000244, ev-0000000596, ev-0000000852)
- [FACT] 3 obstacle record(s): informational 3/3 (records: ob-0000000327, ob-0000000682, ob-0000000938)
- [FACT] Obstacle on action acce5f5000077_4751f7cc2faf2eb4: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000327)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4782608695652174): “resource_limit” (basis: ob-0000000327)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.13043478260869565): “unknown” (basis: ob-0000000327)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “invalid_arguments” (basis: ob-0000000327)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “stale_observation” (basis: ob-0000000327)
- [FACT] Obstacle on action acce5f5000081_f7dfe5dae8efb6f8: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000682)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4583333333333333): “resource_limit” (basis: ob-0000000682)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “unknown” (basis: ob-0000000682)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “invalid_arguments” (basis: ob-0000000682)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “stale_observation” (basis: ob-0000000682)
- [FACT] Obstacle on action acce5f5000084_c9650b7cc2488d7d: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000938)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.44): “resource_limit” (basis: ob-0000000938)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2): “unknown” (basis: ob-0000000938)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “invalid_arguments” (basis: ob-0000000938)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “stale_observation” (basis: ob-0000000938)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 18 registered prediction(s) have been resolved; mean absolute error 0.414; 100% within one and 100% within two predictive standard deviations (n=18) (records: pred-0000000085, pred-0000000175, pred-0000000342, pred-0000000429, pred-0000000517, pred-0000000519, … +12 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 4/7, workshop.run 2/7, workshop.inspect 1/7; second half: workshop.ledger 7/8, workshop.run 1/8 (total-variation distance 0.30) (records: dec-0000000066, dec-0000000592, dec-0000000673, dec-0000001304)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.30 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000592, dec-0000000673, dec-0000001304)
- [FACT] After 3 obstacle(s) the next chosen action used a different operation (records: ob-0000000327, ob-0000000682, ob-0000000938)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 25 of 26 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 9/19, experiential 9/19, semantic_adapters 1/19 (records: lu-0000000073, lu-0000000159, lu-0000000160, lu-0000000247, lu-0000000326, lu-0000000414, … +19 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.007126272848915188}, weight change {}, losses {'surprise': 0.3425492856502552} (records: lu-0000001329)
- [FACT] Mean absolute error of resolved predictions: 0.606 over the earlier half, 0.222 over the later half (records: pred-0000000085, pred-0000000175, pred-0000000342, pred-0000000952, pred-0000000960, pred-0000000964)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000073, lu-0000000159, lu-0000000160, lu-0000000247, pred-0000000952, pred-0000000960)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 15/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000161, mu-0000000248, mu-0000000328, mu-0000000417, mu-0000000503, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000001330)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 18, learning updates 26, meta updates 15, obstacles 3 (records: run directory)
