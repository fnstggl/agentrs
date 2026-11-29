# CAM Live research journal — run obj04

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-4` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001323)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001317)
- [FACT] Resources used: duration_s 275.94 of 2.592e+06; money 0 (no limit set); compute_s 164.451 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 10/15, workshop.inspect 3/15, workshop.run 2/15 (records: dec-0000000066, dec-0000001279)
- [FACT] operation “workshop.ledger” chosen 10 time(s) (records: dec-0000000066, dec-0000000154, dec-0000000240, dec-0000000406, dec-0000000580, dec-0000000763, … +4 more)
- [FACT] operation “workshop.inspect” chosen 3 time(s) (records: dec-0000000495, dec-0000000675, dec-0000001279)
- [FACT] operation “workshop.run” chosen 2 time(s) (records: dec-0000000325, dec-0000000936)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000004, exp-0000001319)

## 3. What succeeded
- [FACT] 13 executed action(s) finished with status ok: workshop.ledger 10/13, workshop.inspect 3/13 (records: ev-0000000069, ev-0000000157, ev-0000000243, ev-0000000410, ev-0000000498, ev-0000000583, … +7 more)
- [FACT] 3 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000515, ev-0000000693, ev-0000001315)
- [FACT] 10 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000084, ev-0000000168, ev-0000000260, ev-0000000425, ev-0000000598, ev-0000000783, … +4 more)
- [FACT] 4 delayed outcome(s) matured for “workshop.run” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000602, ev-0000000604, ev-0000001294, ev-0000001306)

## 4. What failed
- [FACT] 2 action(s) did not complete: failed/unknown 2/2 (records: ev-0000000329, ev-0000000940)
- [FACT] 2 obstacle record(s): informational 2/2 (records: ob-0000000415, ob-0000001030)
- [FACT] Obstacle on action acce5f5000063_4751f7cc2faf2eb4: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000415)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.35): “resource_limit” (basis: ob-0000000415)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2): “unknown” (basis: ob-0000000415)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “invalid_arguments” (basis: ob-0000000415)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “stale_observation” (basis: ob-0000000415)
- [FACT] Obstacle on action acce5f5000070_780963d7c889af32: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001030)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3333333333333333): “resource_limit” (basis: ob-0000001030)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23809523809523808): “unknown” (basis: ob-0000001030)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “invalid_arguments” (basis: ob-0000001030)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “stale_observation” (basis: ob-0000001030)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 17 registered prediction(s) have been resolved; mean absolute error 0.552; 100% within one and 100% within two predictive standard deviations (n=17) (records: pred-0000000085, pred-0000000169, pred-0000000261, pred-0000000426, pred-0000000516, pred-0000000599, … +11 more)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000004, exp-0000001319)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 5/7, workshop.run 1/7, workshop.inspect 1/7; second half: workshop.ledger 5/8, workshop.inspect 2/8, workshop.run 1/8 (total-variation distance 0.11) (records: dec-0000000066, dec-0000000580, dec-0000000675, dec-0000001279)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000415, ob-0000001030)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/16, heads 8/16 (records: lu-0000000073, lu-0000000160, lu-0000000246, lu-0000000332, lu-0000000333, lu-0000000334, … +17 more)
- [FACT] Latest such update (fast; trigger: “4 matured outcome(s)”): prediction change {'belief_kl': 0.03583163743877514}, weight change {}, losses {'surprise': 1.029646300700593} (records: lu-0000001321)
- [FACT] Mean absolute error of resolved predictions: 0.876 over the earlier half, 0.263 over the later half (records: pred-0000000085, pred-0000000169, pred-0000000261, pred-0000000694, pred-0000000784, pred-0000000865)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000073, lu-0000000160, lu-0000000246, lu-0000000332, pred-0000000694, pred-0000000784)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 15/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000161, mu-0000000247, mu-0000000336, mu-0000000416, mu-0000000502, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001322)
- [FACT] Record counts — decisions 15, experiments 2, resolved predictions 17, learning updates 24, meta updates 15, obstacles 2 (records: run directory)
