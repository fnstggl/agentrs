# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001212)
- [FACT] Latest independently verified result: status pending, value 30 against target 100, uncertainty 0; excluded: none. 18 signed verifications so far (records: ev-0000001208)
- [FACT] Resources used: duration_s 1348.01 of 2.592e+06; money 0 (no limit set); compute_s 149.299 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 9/15, workshop.ledger 5/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001161)
- [FACT] operation “workshop.run” chosen 9 time(s) (records: dec-0000000241, dec-0000000322, dec-0000000480, dec-0000000711, dec-0000000791, dec-0000000948, … +3 more)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000066, dec-0000000155, dec-0000000558, dec-0000000634, dec-0000000870)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000402)

## 3. What succeeded
- [FACT] 12 executed action(s) finished with status ok: workshop.run 6/12, workshop.ledger 5/12, workshop.inspect 1/12 (records: ev-0000000069, ev-0000000158, ev-0000000244, ev-0000000325, ev-0000000405, ev-0000000483, … +6 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000082, ev-0000000175)
- [FACT] 8 delayed outcome(s) matured for “workshop.run” actions: total 34, mean 4.25, range 0–10 (0 measured by the verifier) (records: ev-0000000261, ev-0000000263, ev-0000000343, ev-0000000500, ev-0000000732, ev-0000000811, … +2 more)

## 4. What failed
- [FACT] 3 action(s) did not complete: denied/resource_limit 2/3, failed/unknown 1/3 (records: ev-0000001029, ev-0000001096, ev-0000001166)
- [FACT] 3 obstacle record(s): resource 2/3, informational 1/3 (records: ob-0000001101, ob-0000001173, ob-0000001200)
- [FACT] Obstacle on action acce5f5000027_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 83 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000001101)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.375): “resource_limit” (basis: ob-0000001101)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “invalid_arguments” (basis: ob-0000001101)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “stale_observation” (basis: ob-0000001101)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “visual_grounding” (basis: ob-0000001101)
- [FACT] Obstacle on action acce5f5000028_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 74 s”; next: “alternative workshop.run finished with status failed (unknown)” (records: ob-0000001173)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4117647058823529): “resource_limit” (basis: ob-0000001173)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “invalid_arguments” (basis: ob-0000001173)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “stale_observation” (basis: ob-0000001173)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “visual_grounding” (basis: ob-0000001173)
- [FACT] Obstacle on action acce5f5000029_cf0825b160b2542e: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked” (records: ob-0000001200)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3888888888888889): “resource_limit” (basis: ob-0000001200)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.1111111111111111): “unknown” (basis: ob-0000001200)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “invalid_arguments” (basis: ob-0000001200)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “stale_observation” (basis: ob-0000001200)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 10 registered prediction(s) have been resolved; mean absolute error 3.1; 50% within one and 70% within two predictive standard deviations (n=10) (records: pred-0000000083, pred-0000000176, pred-0000000262, pred-0000000264, pred-0000000344, pred-0000000501, … +4 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000001200)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.run 6/8, workshop.ledger 2/8 (total-variation distance 0.32) (records: dec-0000000066, dec-0000000558, dec-0000000634, dec-0000001161)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.32 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000558, dec-0000000634, dec-0000001161)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 25 of 26 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000073, lu-0000000161, lu-0000000247, lu-0000000328, lu-0000000329, lu-0000000408, … +19 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.642614402229763}, weight change {}, losses {'surprise': 5.179822857084294} (records: lu-0000001199)
- [FACT] Mean absolute error of resolved predictions: 2.09 over the earlier half, 4.11 over the later half (records: pred-0000000083, pred-0000000176, pred-0000000262, pred-0000000501, pred-0000000733, pred-0000000812)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000162, mu-0000000248, mu-0000000330, mu-0000000410, mu-0000000487, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000001211)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 10, learning updates 26, meta updates 15, obstacles 3 (records: run directory)
