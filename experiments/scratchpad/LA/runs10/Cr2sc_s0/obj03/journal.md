# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001195)
- [FACT] Latest independently verified result: status pending, value 17 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001190)
- [FACT] Resources used: duration_s 491.215 of 2.592e+06; money 0 (no limit set); compute_s 154.819 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 8/15, workshop.inspect 4/15, workshop.ledger 3/15 (records: dec-0000000068, dec-0000001166)
- [FACT] operation “workshop.run” chosen 8 time(s) (records: dec-0000000156, dec-0000000235, dec-0000000391, dec-0000000542, dec-0000000630, dec-0000000781, … +2 more)
- [FACT] operation “workshop.inspect” chosen 4 time(s) (records: dec-0000000314, dec-0000000462, dec-0000000702, dec-0000000851)
- [FACT] operation “workshop.ledger” chosen 3 time(s) (records: dec-0000000068, dec-0000001025, dec-0000001166)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: workshop.run 4/11, workshop.inspect 4/11, workshop.ledger 3/11 (records: ev-0000000071, ev-0000000159, ev-0000000238, ev-0000000317, ev-0000000466, ev-0000000545, … +5 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000083)
- [FACT] 8 delayed outcome(s) matured for “workshop.run” actions: total 23, mean 2.88, range 0–8 (0 measured by the verifier) (records: ev-0000000172, ev-0000000178, ev-0000000257, ev-0000000557, ev-0000000571, ev-0000000869, … +2 more)

## 4. What failed
- [FACT] 4 action(s) did not complete: failed/unknown 3/4, denied/resource_limit 1/4 (records: ev-0000000395, ev-0000000634, ev-0000000785, ev-0000001103)
- [FACT] 4 obstacle record(s): informational 3/4, resource 1/4 (records: ob-0000000472, ob-0000000712, ob-0000000861, ob-0000001176)
- [FACT] Obstacle on action acce5f5000049_5687601747230d6a: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000472)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3): “resource_limit” (basis: ob-0000000472)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.25): “unknown” (basis: ob-0000000472)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “invalid_arguments” (basis: ob-0000000472)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “stale_observation” (basis: ob-0000000472)
- [FACT] Obstacle on action acce5f5000052_5687601747230d6a: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000712)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2857142857142857): “resource_limit” (basis: ob-0000000712)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2857142857142857): “unknown” (basis: ob-0000000712)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “invalid_arguments” (basis: ob-0000000712)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “stale_observation” (basis: ob-0000000712)
- [FACT] Obstacle on action acce5f5000054_5687601747230d6a: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000861)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3181818181818182): “unknown” (basis: ob-0000000861)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2727272727272727): “resource_limit” (basis: ob-0000000861)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “invalid_arguments” (basis: ob-0000000861)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “stale_observation” (basis: ob-0000000861)
- [FACT] Obstacle on action acce5f5000058_5687601747230d6a: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 64 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001176)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.30434782608695654): “resource_limit” (basis: ob-0000001176)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.30434782608695654): “unknown” (basis: ob-0000001176)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “invalid_arguments” (basis: ob-0000001176)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “stale_observation” (basis: ob-0000001176)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 3.39; 67% within one and 89% within two predictive standard deviations (n=9) (records: pred-0000000084, pred-0000000173, pred-0000000179, pred-0000000258, pred-0000000558, pred-0000000572, … +3 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.inspect 2/7, workshop.ledger 1/7; second half: workshop.run 4/8, workshop.inspect 2/8, workshop.ledger 2/8 (total-variation distance 0.11) (records: dec-0000000068, dec-0000000542, dec-0000000630, dec-0000001166)
- [FACT] After 4 obstacle(s) the next chosen action used a different operation (records: ob-0000000472, ob-0000000712, ob-0000000861, ob-0000001176)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 9/18, heads 9/18 (records: lu-0000000162, lu-0000000241, lu-0000000242, lu-0000000243, lu-0000000320, lu-0000000398, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.01400813058928499}, weight change {}, losses {'surprise': 0.28216401248298567} (records: lu-0000001193)
- [FACT] Mean absolute error of resolved predictions: 2.63 over the earlier half, 4 over the later half (records: pred-0000000084, pred-0000000173, pred-0000000179, pred-0000000558, pred-0000000572, pred-0000000870)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 5/14, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 4/14, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000163, mu-0000000244, mu-0000000321, mu-0000000399, mu-0000000473, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001194)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 9, learning updates 25, meta updates 15, obstacles 4 (records: run directory)
