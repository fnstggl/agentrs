# CAM Live research journal — run obj04

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-4` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001158)
- [FACT] Latest independently verified result: status pending, value 25 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001153)
- [FACT] Resources used: duration_s 506.622 of 2.592e+06; money 0 (no limit set); compute_s 165.228 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 10/15, workshop.ledger 4/15, workshop.inspect 1/15 (records: dec-0000000068, dec-0000001129)
- [FACT] operation “workshop.run” chosen 10 time(s) (records: dec-0000000154, dec-0000000235, dec-0000000314, dec-0000000547, dec-0000000625, dec-0000000697, … +4 more)
- [FACT] operation “workshop.ledger” chosen 4 time(s) (records: dec-0000000068, dec-0000000393, dec-0000000919, dec-0000001129)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000470)

## 3. What succeeded
- [FACT] 10 executed action(s) finished with status ok: workshop.run 5/10, workshop.ledger 4/10, workshop.inspect 1/10 (records: ev-0000000071, ev-0000000157, ev-0000000238, ev-0000000317, ev-0000000396, ev-0000000473, … +4 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000085)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 28, mean 4, range 0–10 (0 measured by the verifier) (records: ev-0000000175, ev-0000000177, ev-0000000255, ev-0000000335, ev-0000000567, ev-0000000715, … +1 more)

## 4. What failed
- [FACT] 5 action(s) did not complete: denied/resource_limit 4/5, failed/unknown 1/5 (records: ev-0000000629, ev-0000000790, ev-0000000855, ev-0000001002, ev-0000001066)
- [FACT] 5 obstacle record(s): resource 4/5, informational 1/5 (records: ob-0000000707, ob-0000000861, ob-0000000929, ob-0000001071, ob-0000001139)
- [FACT] Obstacle on action acce5f5000067_d115118032eaf5e2: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status ok” (records: ob-0000000707)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5185185185185185): “resource_limit” (basis: ob-0000000707)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.14814814814814814): “unknown” (basis: ob-0000000707)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “invalid_arguments” (basis: ob-0000000707)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “stale_observation” (basis: ob-0000000707)
- [FACT] Obstacle on action acce5f5000069_66e69602f289a9a0: “workshop.run: resource: rate limit: station S5 accepts one run per 150 s; retry in 79 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000861)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5357142857142857): “resource_limit” (basis: ob-0000000861)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.14285714285714285): “unknown” (basis: ob-0000000861)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03571428571428571): “invalid_arguments” (basis: ob-0000000861)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03571428571428571): “stale_observation” (basis: ob-0000000861)
- [FACT] Obstacle on action acce5f5000070_66e69602f289a9a0: “workshop.run: resource: rate limit: station S5 accepts one run per 150 s; retry in 71 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000929)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5517241379310345): “resource_limit” (basis: ob-0000000929)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.13793103448275862): “unknown” (basis: ob-0000000929)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.034482758620689655): “invalid_arguments” (basis: ob-0000000929)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.034482758620689655): “stale_observation” (basis: ob-0000000929)
- [FACT] Obstacle on action acce5f5000072_66e69602f289a9a0: “workshop.run: resource: rate limit: station S5 accepts one run per 150 s; retry in 44 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000001071)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5666666666666667): “resource_limit” (basis: ob-0000001071)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.13333333333333333): “unknown” (basis: ob-0000001071)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03333333333333333): “invalid_arguments” (basis: ob-0000001071)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03333333333333333): “stale_observation” (basis: ob-0000001071)
- [FACT] Obstacle on action acce5f5000073_66e69602f289a9a0: “workshop.run: resource: rate limit: station S5 accepts one run per 150 s; retry in 35 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001139)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5806451612903226): “resource_limit” (basis: ob-0000001139)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.12903225806451613): “unknown” (basis: ob-0000001139)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03225806451612903): “invalid_arguments” (basis: ob-0000001139)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03225806451612903): “stale_observation” (basis: ob-0000001139)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 3.13; 88% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000086, pred-0000000176, pred-0000000178, pred-0000000256, pred-0000000336, pred-0000000568, … +2 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.run 6/8, workshop.ledger 2/8 (total-variation distance 0.18) (records: dec-0000000068, dec-0000000547, dec-0000000625, dec-0000001129)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000929, ob-0000001139)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/16, heads 8/16 (records: lu-0000000160, lu-0000000161, lu-0000000241, lu-0000000320, lu-0000000321, lu-0000000399, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.015964828568010826}, weight change {}, losses {'surprise': 0.2907542081737311} (records: lu-0000001156)
- [FACT] Mean absolute error of resolved predictions: 2.19 over the earlier half, 4.07 over the later half (records: pred-0000000086, pred-0000000176, pred-0000000178, pred-0000000336, pred-0000000568, pred-0000000716)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 4/14, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 3/14, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000162, mu-0000000242, mu-0000000322, mu-0000000401, mu-0000000477, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001157)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 8, learning updates 24, meta updates 15, obstacles 5 (records: run directory)
