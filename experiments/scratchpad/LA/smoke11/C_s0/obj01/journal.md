# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 80 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000966)
- [FACT] Latest independently verified result: status pending, value 30 against target 80, uncertainty 0; excluded: none. 13 signed verifications so far (records: ev-0000000960)
- [FACT] Resources used: duration_s 719.522 of 2.592e+06; money 0 (no limit set); compute_s 173.527 (no limit set); max_external_actions 0 (no limit set); max_decisions 12 of 12 (records: state.json)

## 2. What it has attempted
- [FACT] 12 decisions recorded (by data provenance: staging 12); chosen operations: workshop.run 11/12, workshop.ledger 1/12 (records: dec-0000000065, dec-0000000935)
- [FACT] operation “workshop.run” chosen 11 time(s) (records: dec-0000000065, dec-0000000148, dec-0000000225, dec-0000000304, dec-0000000465, dec-0000000545, … +5 more)
- [FACT] operation “workshop.ledger” chosen 1 time(s) (records: dec-0000000387)

## 3. What succeeded
- [FACT] 10 executed action(s) finished with status ok: workshop.run 9/10, workshop.ledger 1/10 (records: ev-0000000068, ev-0000000151, ev-0000000228, ev-0000000307, ev-0000000390, ev-0000000468, … +4 more)
- [FACT] 11 delayed outcome(s) matured for “workshop.run” actions: total 32, mean 2.91, range 0–9 (0 measured by the verifier) (records: ev-0000000088, ev-0000000090, ev-0000000233, ev-0000000314, ev-0000000328, ev-0000000486, … +5 more)

## 4. What failed
- [FACT] 2 action(s) did not complete: denied/resource_limit 1/2, failed/unknown 1/2 (records: ev-0000000623, ev-0000000696)
- [FACT] 2 obstacle record(s): resource 1/2, informational 1/2 (records: ob-0000000702, ob-0000000776)
- [FACT] Obstacle on action acce5f5000019_9334f7d3c96b2276: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 1 s”; next: “alternative workshop.run finished with status failed (unknown)” (records: ob-0000000702)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.26666666666666666): “unknown” (basis: ob-0000000702)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.13333333333333333): “resource_limit” (basis: ob-0000000702)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “invalid_arguments” (basis: ob-0000000702)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “stale_observation” (basis: ob-0000000702)
- [FACT] Obstacle on action acce5f5000020_c9650b7cc2488d7d: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status ok” (records: ob-0000000776)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3125): “unknown” (basis: ob-0000000776)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.125): “resource_limit” (basis: ob-0000000776)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “invalid_arguments” (basis: ob-0000000776)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “stale_observation” (basis: ob-0000000776)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 11 registered prediction(s) have been resolved; mean absolute error 2.86; 64% within one and 91% within two predictive standard deviations (n=11) (records: pred-0000000089, pred-0000000091, pred-0000000234, pred-0000000315, pred-0000000329, pred-0000000487, … +5 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/6, workshop.ledger 1/6; second half: workshop.run 6/6 (total-variation distance 0.17) (records: dec-0000000065, dec-0000000465, dec-0000000545, dec-0000000935)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 21 of 22 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/17, heads 8/17, semantic_adapters 1/17 (records: lu-0000000072, lu-0000000154, lu-0000000231, lu-0000000310, lu-0000000311, lu-0000000312, … +15 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.46961178261147074}, weight change {}, losses {'surprise': 2.8630174660579297} (records: lu-0000000963)
- [FACT] Mean absolute error of resolved predictions: 2.21 over the earlier half, 3.4 over the later half (records: pred-0000000089, pred-0000000091, pred-0000000234, pred-0000000487, pred-0000000631, pred-0000000785)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 12 skipped (insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 3/12, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/12, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 2/12, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/12, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/12, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/12); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000155, mu-0000000232, mu-0000000313, mu-0000000394, mu-0000000473, … +7 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000965)
- [FACT] Record counts — decisions 12, experiments 0, resolved predictions 11, learning updates 22, meta updates 13, obstacles 2 (records: run directory)
