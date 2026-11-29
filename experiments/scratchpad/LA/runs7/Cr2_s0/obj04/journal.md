# CAM Live research journal — run obj04

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-4` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001189)
- [FACT] Latest independently verified result: status pending, value 21 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001184)
- [FACT] Resources used: duration_s 506.866 of 2.592e+06; money 0 (no limit set); compute_s 150.559 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 7/15, workshop.run 7/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001163)
- [FACT] operation “workshop.ledger” chosen 7 time(s) (records: dec-0000000066, dec-0000000536, dec-0000000766, dec-0000000846, dec-0000000923, dec-0000001087, … +1 more)
- [FACT] operation “workshop.run” chosen 7 time(s) (records: dec-0000000153, dec-0000000309, dec-0000000389, dec-0000000456, dec-0000000613, dec-0000000692, … +1 more)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000234)

## 3. What succeeded
- [FACT] 13 executed action(s) finished with status ok: workshop.ledger 7/13, workshop.run 5/13, workshop.inspect 1/13 (records: ev-0000000069, ev-0000000156, ev-0000000237, ev-0000000312, ev-0000000460, ev-0000000539, … +7 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000081)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 27, mean 3.86, range 0–9 (0 measured by the verifier) (records: ev-0000000168, ev-0000000176, ev-0000000330, ev-0000000479, ev-0000000634, ev-0000001015, … +1 more)

## 4. What failed
- [FACT] 2 action(s) did not complete: denied/resource_limit 1/2, failed/unknown 1/2 (records: ev-0000000391, ev-0000000696)
- [FACT] 2 obstacle record(s): resource 1/2, informational 1/2 (records: ob-0000000465, ob-0000000775)
- [FACT] Obstacle on action acce5f5000064_ceaa83e93374d1c5: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 83 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000465)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.6129032258064516): “resource_limit” (basis: ob-0000000465)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0967741935483871): “unknown” (basis: ob-0000000465)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03225806451612903): “invalid_arguments” (basis: ob-0000000465)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03225806451612903): “stale_observation” (basis: ob-0000000465)
- [FACT] Obstacle on action acce5f5000068_c9650b7cc2488d7d: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000775)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.59375): “resource_limit” (basis: ob-0000000775)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.125): “unknown” (basis: ob-0000000775)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03125): “invalid_arguments” (basis: ob-0000000775)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03125): “stale_observation” (basis: ob-0000000775)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 3.26; 62% within one and 75% within two predictive standard deviations (n=8) (records: pred-0000000082, pred-0000000169, pred-0000000177, pred-0000000331, pred-0000000480, pred-0000000635, … +2 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 5/8, workshop.run 3/8 (total-variation distance 0.34) (records: dec-0000000066, dec-0000000536, dec-0000000613, dec-0000001163)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.34 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000536, dec-0000000613, dec-0000001163)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000775)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/16, heads 8/16 (records: lu-0000000159, lu-0000000160, lu-0000000240, lu-0000000315, lu-0000000316, lu-0000000394, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.007797630129422993}, weight change {}, losses {'surprise': 0.21678147486254695} (records: lu-0000001187)
- [FACT] Mean absolute error of resolved predictions: 3.9 over the earlier half, 2.61 over the later half (records: pred-0000000082, pred-0000000169, pred-0000000177, pred-0000000480, pred-0000000635, pred-0000001016)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000159, lu-0000000160, lu-0000000240, lu-0000000315, pred-0000000480, pred-0000000635)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 5/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000161, mu-0000000241, mu-0000000317, mu-0000000397, mu-0000000466, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001188)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 8, learning updates 24, meta updates 15, obstacles 2 (records: run directory)
