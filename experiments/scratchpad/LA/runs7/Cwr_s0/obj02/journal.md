# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001189)
- [FACT] Latest independently verified result: status pending, value 20 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001183)
- [FACT] Resources used: duration_s 569.694 of 2.592e+06; money 0 (no limit set); compute_s 158.354 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 8/15, workshop.ledger 6/15, workshop.inspect 1/15 (records: dec-0000000067, dec-0000001176)
- [FACT] operation “workshop.run” chosen 8 time(s) (records: dec-0000000244, dec-0000000324, dec-0000000479, dec-0000000560, dec-0000000639, dec-0000000717, … +2 more)
- [FACT] operation “workshop.ledger” chosen 6 time(s) (records: dec-0000000067, dec-0000000157, dec-0000000863, dec-0000000943, dec-0000001020, dec-0000001097)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000403)

## 3. What succeeded
- [FACT] 13 executed action(s) finished with status ok: workshop.ledger 6/13, workshop.run 6/13, workshop.inspect 1/13 (records: ev-0000000070, ev-0000000160, ev-0000000247, ev-0000000327, ev-0000000406, ev-0000000482, … +7 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000087, ev-0000000176)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 26, mean 3.71, range 0–6 (0 measured by the verifier) (records: ev-0000000264, ev-0000000266, ev-0000000345, ev-0000000500, ev-0000000581, ev-0000000659, … +1 more)

## 4. What failed
- [FACT] 2 action(s) did not complete: denied/resource_limit 2/2 (records: ev-0000000799, ev-0000001178)
- [FACT] 2 obstacle record(s): resource 2/2 (records: ob-0000000872, ob-0000001187)
- [FACT] Obstacle on action acce5f5000039_a5f9bafa760f4e38: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 82 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000872)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.375): “resource_limit” (basis: ob-0000000872)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “invalid_arguments” (basis: ob-0000000872)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “stale_observation” (basis: ob-0000000872)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “visual_grounding” (basis: ob-0000000872)
- [FACT] Obstacle on action acce5f5000044_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 2 s” (records: ob-0000001187)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4117647058823529): “resource_limit” (basis: ob-0000001187)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “invalid_arguments” (basis: ob-0000001187)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “stale_observation” (basis: ob-0000001187)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “visual_grounding” (basis: ob-0000001187)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 2.55; 67% within one and 78% within two predictive standard deviations (n=9) (records: pred-0000000088, pred-0000000177, pred-0000000265, pred-0000000267, pred-0000000346, pred-0000000501, … +3 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000001187)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.run 4/8, workshop.ledger 4/8 (total-variation distance 0.21) (records: dec-0000000067, dec-0000000560, dec-0000000639, dec-0000001176)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000872)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 25 of 26 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 9/19, heads 9/19, semantic_adapters 1/19 (records: lu-0000000074, lu-0000000163, lu-0000000164, lu-0000000250, lu-0000000330, lu-0000000331, … +19 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.11437657692965358}, weight change {}, losses {'surprise': 1.6113058484513585} (records: lu-0000001186)
- [FACT] Mean absolute error of resolved predictions: 3.1 over the earlier half, 2.12 over the later half (records: pred-0000000088, pred-0000000177, pred-0000000265, pred-0000000346, pred-0000000501, pred-0000000582)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000074, lu-0000000163, lu-0000000164, lu-0000000250, pred-0000000346, pred-0000000501)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 8/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 6/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000165, mu-0000000251, mu-0000000332, mu-0000000410, mu-0000000487, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001188)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 9, learning updates 26, meta updates 15, obstacles 2 (records: run directory)
