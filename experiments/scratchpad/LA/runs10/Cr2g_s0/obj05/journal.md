# CAM Live research journal — run obj05

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-5` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001200)
- [FACT] Latest independently verified result: status pending, value 31 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001194)
- [FACT] Resources used: duration_s 781.922 of 2.592e+06; money 0 (no limit set); compute_s 190.313 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 11/15, workshop.inspect 2/15, workshop.ledger 2/15 (records: dec-0000000066, dec-0000001169)
- [FACT] operation “workshop.run” chosen 11 time(s) (records: dec-0000000154, dec-0000000236, dec-0000000317, dec-0000000395, dec-0000000475, dec-0000000555, … +5 more)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000066, dec-0000000949)
- [FACT] operation “workshop.ledger” chosen 2 time(s) (records: dec-0000000796, dec-0000000872)

## 3. What succeeded
- [FACT] 13 executed action(s) finished with status ok: workshop.run 9/13, workshop.inspect 2/13, workshop.ledger 2/13 (records: ev-0000000069, ev-0000000157, ev-0000000239, ev-0000000320, ev-0000000398, ev-0000000478, … +7 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000086)
- [FACT] 11 delayed outcome(s) matured for “workshop.run” actions: total 33, mean 3, range 0–7 (0 measured by the verifier) (records: ev-0000000168, ev-0000000176, ev-0000000257, ev-0000000337, ev-0000000416, ev-0000000496, … +5 more)

## 4. What failed
- [FACT] 2 action(s) did not complete: failed/unknown 1/2, denied/resource_limit 1/2 (records: ev-0000000559, ev-0000001107)
- [FACT] 2 obstacle record(s): informational 1/2, resource 1/2 (records: ob-0000000634, ob-0000001178)
- [FACT] Obstacle on action acce5f5000081_5687601747230d6a: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status ok” (records: ob-0000000634)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5625): “resource_limit” (basis: ob-0000000634)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15625): “unknown” (basis: ob-0000000634)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03125): “invalid_arguments” (basis: ob-0000000634)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03125): “stale_observation” (basis: ob-0000000634)
- [FACT] Obstacle on action acce5f5000088_4b535dabc1981ba6: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 80 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000001178)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5757575757575758): “resource_limit” (basis: ob-0000001178)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15151515151515152): “unknown” (basis: ob-0000001178)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.030303030303030304): “invalid_arguments” (basis: ob-0000001178)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.030303030303030304): “stale_observation” (basis: ob-0000001178)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 12 registered prediction(s) have been resolved; mean absolute error 1.99; 67% within one and 92% within two predictive standard deviations (n=12) (records: pred-0000000087, pred-0000000169, pred-0000000177, pred-0000000258, pred-0000000338, pred-0000000417, … +6 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 6/7, workshop.inspect 1/7; second half: workshop.run 5/8, workshop.ledger 2/8, workshop.inspect 1/8 (total-variation distance 0.25) (records: dec-0000000066, dec-0000000555, dec-0000000625, dec-0000001169)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000073, lu-0000000160, lu-0000000242, lu-0000000243, lu-0000000323, lu-0000000401, … +18 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.1316655384976138}, weight change {}, losses {'surprise': 1.9766283865581527} (records: lu-0000001197)
- [FACT] Mean absolute error of resolved predictions: 2.02 over the earlier half, 1.97 over the later half (records: pred-0000000087, pred-0000000169, pred-0000000177, pred-0000000497, pred-0000000643, pred-0000000657)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000073, lu-0000000160, lu-0000000242, lu-0000000243, pred-0000000497, pred-0000000643)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 15 skipped (insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 4/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 4/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000161, mu-0000000244, mu-0000000324, mu-0000000403, mu-0000000483, … +10 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001199)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 12, learning updates 25, meta updates 16, obstacles 2 (records: run directory)
