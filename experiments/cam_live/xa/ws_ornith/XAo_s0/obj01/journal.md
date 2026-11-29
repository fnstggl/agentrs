# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 80 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000756)
- [FACT] Latest independently verified result: status pending, value 24 against target 80, uncertainty 0; excluded: none. 13 signed verifications so far (records: ev-0000000751)
- [FACT] Resources used: duration_s 1144.25 of 2.592e+06; money 0 (no limit set); compute_s 590.457 (no limit set); max_external_actions 0 (no limit set); max_decisions 12 of 12 (records: state.json)

## 2. What it has attempted
- [FACT] 12 decisions recorded (by data provenance: staging 12); chosen operations: workshop.run 11/12, workshop.ledger 1/12 (records: dec-0000000053, dec-0000000723)
- [FACT] operation “workshop.run” chosen 11 time(s) (records: dec-0000000053, dec-0000000118, dec-0000000165, dec-0000000229, dec-0000000291, dec-0000000351, … +5 more)
- [FACT] operation “workshop.ledger” chosen 1 time(s) (records: dec-0000000723)

## 3. What succeeded
- [FACT] 7 executed action(s) finished with status ok: workshop.run 6/7, workshop.ledger 1/7 (records: ev-0000000056, ev-0000000169, ev-0000000232, ev-0000000294, ev-0000000354, ev-0000000535, … +1 more)
- [FACT] 11 delayed outcome(s) matured for “workshop.run” actions: total 29, mean 2.64, range 0–7 (0 measured by the verifier) (records: ev-0000000071, ev-0000000073, ev-0000000184, ev-0000000247, ev-0000000307, ev-0000000367, … +5 more)

## 4. What failed
- [FACT] 5 action(s) did not complete: failed/unknown 4/5, denied/resource_limit 1/5 (records: ev-0000000120, ev-0000000416, ev-0000000474, ev-0000000608, ev-0000000668)
- [FACT] 5 obstacle record(s): informational 4/5, resource 1/5 (records: ob-0000000174, ob-0000000480, ob-0000000544, ob-0000000673, ob-0000000733)
- [FACT] Obstacle on action acce5f5000013_ceaa83e93374d1c5: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 42 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000174)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4117647058823529): “resource_limit” (basis: ob-0000000174)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “invalid_arguments” (basis: ob-0000000174)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “stale_observation” (basis: ob-0000000174)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “visual_grounding” (basis: ob-0000000174)
- [FACT] Obstacle on action acce5f5000018_5687601747230d6a: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status failed (unknown)” (records: ob-0000000480)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3888888888888889): “resource_limit” (basis: ob-0000000480)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.1111111111111111): “unknown” (basis: ob-0000000480)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “invalid_arguments” (basis: ob-0000000480)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “stale_observation” (basis: ob-0000000480)
- [FACT] Obstacle on action acce5f5000019_5687601747230d6a: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status ok” (records: ob-0000000544)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3684210526315789): “resource_limit” (basis: ob-0000000544)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15789473684210525): “unknown” (basis: ob-0000000544)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “invalid_arguments” (basis: ob-0000000544)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “stale_observation” (basis: ob-0000000544)
- [FACT] Obstacle on action acce5f5000021_5687601747230d6a: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status failed (unknown)” (records: ob-0000000673)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.35): “resource_limit” (basis: ob-0000000673)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2): “unknown” (basis: ob-0000000673)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “invalid_arguments” (basis: ob-0000000673)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “stale_observation” (basis: ob-0000000673)
- [FACT] Obstacle on action acce5f5000022_5687601747230d6a: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000733)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3333333333333333): “resource_limit” (basis: ob-0000000733)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23809523809523808): “unknown” (basis: ob-0000000733)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “invalid_arguments” (basis: ob-0000000733)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “stale_observation” (basis: ob-0000000733)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 11 registered prediction(s) have been resolved; mean absolute error 3.32; 36% within one and 82% within two predictive standard deviations (n=11) (records: pred-0000000072, pred-0000000074, pred-0000000185, pred-0000000248, pred-0000000308, pred-0000000368, … +5 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 6/6; second half: workshop.run 5/6, workshop.ledger 1/6 (total-variation distance 0.17) (records: dec-0000000053, dec-0000000351, dec-0000000412, dec-0000000723)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000733)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 19 of 20 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000060, lu-0000000123, lu-0000000173, lu-0000000235, lu-0000000236, lu-0000000237, … +13 more)
- [FACT] Latest such update (fast; trigger: “3 matured outcome(s)”): prediction change {'belief_kl': 0.4742020639384885}, weight change {}, losses {'surprise': 5.581504292120636} (records: lu-0000000754)
- [FACT] Mean absolute error of resolved predictions: 3.26 over the earlier half, 3.37 over the later half (records: pred-0000000072, pred-0000000074, pred-0000000185, pred-0000000368, pred-0000000547, pred-0000000557)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 12 skipped (insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 2/12, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/12, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/12, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/12, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 1/12, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/12); latest bootstrap mix 1.0 (records: mu-0000000061, mu-0000000124, mu-0000000175, mu-0000000238, mu-0000000298, mu-0000000358, … +6 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000755)
- [FACT] Record counts — decisions 12, experiments 0, resolved predictions 11, learning updates 20, meta updates 12, obstacles 5 (records: run directory)
