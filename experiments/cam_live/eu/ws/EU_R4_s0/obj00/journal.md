# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001135)
- [FACT] Latest independently verified result: status pending, value 28 against target 100, uncertainty 0; excluded: none. 18 signed verifications so far (records: ev-0000001131)
- [FACT] Resources used: duration_s 875.274 of 2.592e+06; money 0 (no limit set); compute_s 95.704 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 7/15, workshop.ledger 6/15, workshop.inspect 2/15 (records: dec-0000000037, dec-0000001084)
- [FACT] operation “workshop.run” chosen 7 time(s) (records: dec-0000000157, dec-0000000299, dec-0000000378, dec-0000000454, dec-0000000689, dec-0000000768, … +1 more)
- [FACT] operation “workshop.ledger” chosen 6 time(s) (records: dec-0000000037, dec-0000000096, dec-0000000613, dec-0000000924, dec-0000001005, dec-0000001084)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000223, dec-0000000532)
- [FACT] 1 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000001118)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.ledger 6/14, workshop.run 6/14, workshop.inspect 2/14 (records: ev-0000000040, ev-0000000099, ev-0000000160, ev-0000000226, ev-0000000302, ev-0000000381, … +8 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000051, ev-0000000112)
- [FACT] 8 delayed outcome(s) matured for “workshop.run” actions: total 34, mean 4.25, range 0–9 (0 measured by the verifier) (records: ev-0000000171, ev-0000000175, ev-0000000319, ev-0000000462, ev-0000000542, ev-0000000709, … +2 more)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/unknown 1/1 (records: ev-0000000851)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000000933)
- [FACT] Obstacle on action acce5f5000011_ceb181b02860b703: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000933)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “unknown” (basis: ob-0000000933)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000933)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000933)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000933)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 2.36; 67% within one and 100% within two predictive standard deviations (n=9) (records: pred-0000000052, pred-0000000113, pred-0000000172, pred-0000000320, pred-0000000463, pred-0000000543, … +3 more)
- [FACT] 1 experiment(s) have no assessment by the learner yet (records: exp-0000001118)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 4/8, workshop.run 3/8, workshop.inspect 1/8 (total-variation distance 0.21) (records: dec-0000000037, dec-0000000454, dec-0000000532, dec-0000001084)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000933)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 23 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000102, lu-0000000163, lu-0000000229, lu-0000000230, lu-0000000231, lu-0000000305, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.7060256983597419}, weight change {}, losses {'surprise': 3.1875364862191606} (records: lu-0000001120)
- [FACT] Mean absolute error of resolved predictions: 1.5 over the earlier half, 3.05 over the later half (records: pred-0000000052, pred-0000000113, pred-0000000172, pred-0000000463, pred-0000000543, pred-0000000710)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 7/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 4/15, no_policy_update_recorded 3/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000043, mu-0000000103, mu-0000000164, mu-0000000232, mu-0000000306, mu-0000000385, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000001134)
- [FACT] Record counts — decisions 15, experiments 1, resolved predictions 9, learning updates 23, meta updates 15, obstacles 1 (records: run directory)
