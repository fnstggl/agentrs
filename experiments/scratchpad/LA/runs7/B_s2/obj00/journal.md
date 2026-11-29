# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-2-2-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 38 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001184)
- [FACT] Latest independently verified result: status pending, value 0 against target 38, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001179)
- [FACT] Resources used: duration_s 204.359 of 2.592e+06; money 0 (no limit set); compute_s 103.055 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 12/15, workshop.inspect 2/15, workshop.run 1/15 (records: dec-0000000037, dec-0000001156)
- [FACT] operation “workshop.ledger” chosen 12 time(s) (records: dec-0000000037, dec-0000000247, dec-0000000333, dec-0000000495, dec-0000000585, dec-0000000667, … +6 more)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000096, dec-0000000414)
- [FACT] operation “workshop.run” chosen 1 time(s) (records: dec-0000000173)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.ledger 12/14, workshop.inspect 2/14 (records: ev-0000000040, ev-0000000099, ev-0000000251, ev-0000000336, ev-0000000417, ev-0000000498, … +8 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000110, ev-0000000434)
- [FACT] 12 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000051, ev-0000000268, ev-0000000349, ev-0000000514, ev-0000000600, ev-0000000688, … +6 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.run” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000518)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/unknown 1/1 (records: ev-0000000177)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000000258)
- [FACT] Obstacle on action aa9ca0c000002_18b520386838e07d: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000258)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “unknown” (basis: ob-0000000258)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000258)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000258)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000258)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 15 registered prediction(s) have been resolved; mean absolute error 0.546; 100% within one and 100% within two predictive standard deviations (n=15) (records: pred-0000000052, pred-0000000111, pred-0000000269, pred-0000000350, pred-0000000435, pred-0000000515, … +9 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 4/7, workshop.inspect 2/7, workshop.run 1/7; second half: workshop.ledger 8/8 (total-variation distance 0.43) (records: dec-0000000037, dec-0000000495, dec-0000000585, dec-0000001156)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.43 ≥ 0.25); the records do not say why (basis: dec-0000000037, dec-0000000495, dec-0000000585, dec-0000001156)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000258)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 23 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/16, heads 8/16 (records: lu-0000000102, lu-0000000180, lu-0000000255, lu-0000000256, lu-0000000257, lu-0000000339, … +17 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.009366959735039686}, weight change {}, losses {'surprise': 0.39023364914855224} (records: lu-0000001182)
- [FACT] Mean absolute error of resolved predictions: 0.893 over the earlier half, 0.243 over the later half (records: pred-0000000052, pred-0000000111, pred-0000000269, pred-0000000601, pred-0000000689, pred-0000000770)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000102, lu-0000000180, lu-0000000255, lu-0000000256, pred-0000000601, pred-0000000689)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 12/15, no_policy_update_recorded 3/15); latest bootstrap mix 1.0 (records: mu-0000000043, mu-0000000103, mu-0000000181, mu-0000000259, mu-0000000340, mu-0000000421, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001183)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 15, learning updates 23, meta updates 15, obstacles 1 (records: run directory)
