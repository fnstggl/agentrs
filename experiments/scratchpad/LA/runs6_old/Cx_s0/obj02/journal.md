# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001182)
- [FACT] Latest independently verified result: status pending, value 21 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001176)
- [FACT] Resources used: duration_s 483.806 of 2.592e+06; money 0 (no limit set); compute_s 132.475 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 8/15, workshop.ledger 6/15, workshop.inspect 1/15 (records: dec-0000000067, dec-0000001151)
- [FACT] operation “workshop.run” chosen 8 time(s) (records: dec-0000000246, dec-0000000405, dec-0000000484, dec-0000000563, dec-0000000640, dec-0000001018, … +2 more)
- [FACT] operation “workshop.ledger” chosen 6 time(s) (records: dec-0000000067, dec-0000000158, dec-0000000704, dec-0000000785, dec-0000000863, dec-0000000940)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000326)

## 3. What succeeded
- [FACT] 12 executed action(s) finished with status ok: workshop.ledger 6/12, workshop.run 5/12, workshop.inspect 1/12 (records: ev-0000000070, ev-0000000161, ev-0000000249, ev-0000000329, ev-0000000408, ev-0000000487, … +6 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000086, ev-0000000173)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 28, mean 4.67, range 0–7 (0 measured by the verifier) (records: ev-0000000262, ev-0000000268, ev-0000000425, ev-0000000505, ev-0000000583, ev-0000001174)

## 4. What failed
- [FACT] 3 action(s) did not complete: denied/resource_limit 3/3 (records: ev-0000000642, ev-0000001020, ev-0000001085)
- [FACT] 3 obstacle record(s): resource 3/3 (records: ob-0000000713, ob-0000001091, ob-0000001160)
- [FACT] Obstacle on action acce5f5000037_9334f7d3c96b2276: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 83 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000713)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3333333333333333): “resource_limit” (basis: ob-0000000713)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “unknown” (basis: ob-0000000713)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “invalid_arguments” (basis: ob-0000000713)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “stale_observation” (basis: ob-0000000713)
- [FACT] Obstacle on action acce5f5000042_ccdf940f8689a043: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 23 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000001091)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3684210526315789): “resource_limit” (basis: ob-0000001091)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15789473684210525): “unknown” (basis: ob-0000001091)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “invalid_arguments” (basis: ob-0000001091)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “stale_observation” (basis: ob-0000001091)
- [FACT] Obstacle on action acce5f5000043_ccdf940f8689a043: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 15 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000001160)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4): “resource_limit” (basis: ob-0000001160)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15): “unknown” (basis: ob-0000001160)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “invalid_arguments” (basis: ob-0000001160)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “stale_observation” (basis: ob-0000001160)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 3.06; 62% within one and 75% within two predictive standard deviations (n=8) (records: pred-0000000087, pred-0000000174, pred-0000000263, pred-0000000269, pred-0000000426, pred-0000000506, … +2 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.run 4/8, workshop.ledger 4/8 (total-variation distance 0.21) (records: dec-0000000067, dec-0000000563, dec-0000000640, dec-0000001151)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000713)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/16, heads 8/16 (records: lu-0000000074, lu-0000000164, lu-0000000165, lu-0000000252, lu-0000000332, lu-0000000333, … +17 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.7037689897409086}, weight change {}, losses {'surprise': 5.610688069403574} (records: lu-0000001179)
- [FACT] Mean absolute error of resolved predictions: 3.63 over the earlier half, 2.49 over the later half (records: pred-0000000087, pred-0000000174, pred-0000000263, pred-0000000426, pred-0000000506, pred-0000000584)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000074, lu-0000000164, lu-0000000165, lu-0000000252, pred-0000000426, pred-0000000506)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 16 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 15/16, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/16); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000166, mu-0000000253, mu-0000000334, mu-0000000412, mu-0000000492, … +10 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001181)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 8, learning updates 24, meta updates 16, obstacles 3 (records: run directory)
