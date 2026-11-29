# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001185)
- [FACT] Latest independently verified result: status pending, value 39 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001180)
- [FACT] Resources used: duration_s 626.202 of 2.592e+06; money 0 (no limit set); compute_s 159.756 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 9/15, workshop.ledger 5/15, workshop.inspect 1/15 (records: dec-0000000067, dec-0000001158)
- [FACT] operation “workshop.run” chosen 9 time(s) (records: dec-0000000156, dec-0000000237, dec-0000000393, dec-0000000471, dec-0000000552, dec-0000000631, … +3 more)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000067, dec-0000000855, dec-0000001000, dec-0000001080, dec-0000001158)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000315)

## 3. What succeeded
- [FACT] 13 executed action(s) finished with status ok: workshop.run 7/13, workshop.ledger 5/13, workshop.inspect 1/13 (records: ev-0000000070, ev-0000000159, ev-0000000240, ev-0000000318, ev-0000000396, ev-0000000474, … +7 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000084)
- [FACT] 8 delayed outcome(s) matured for “workshop.run” actions: total 48, mean 6, range 0–9 (0 measured by the verifier) (records: ev-0000000171, ev-0000000179, ev-0000000257, ev-0000000413, ev-0000000492, ev-0000000572, … +2 more)

## 4. What failed
- [FACT] 2 action(s) did not complete: denied/resource_limit 2/2 (records: ev-0000000790, ev-0000000938)
- [FACT] 2 obstacle record(s): resource 2/2 (records: ob-0000000865, ob-0000001009)
- [FACT] Obstacle on action acce5f5000039_ccdf940f8689a043: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 81 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000865)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5652173913043478): “resource_limit” (basis: ob-0000000865)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “invalid_arguments” (basis: ob-0000000865)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “stale_observation” (basis: ob-0000000865)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “visual_grounding” (basis: ob-0000000865)
- [FACT] Obstacle on action acce5f5000041_ccdf940f8689a043: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 58 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001009)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5833333333333334): “resource_limit” (basis: ob-0000001009)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “invalid_arguments” (basis: ob-0000001009)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “stale_observation” (basis: ob-0000001009)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “visual_grounding” (basis: ob-0000001009)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 3.52; 78% within one and 78% within two predictive standard deviations (n=9) (records: pred-0000000085, pred-0000000172, pred-0000000180, pred-0000000258, pred-0000000414, pred-0000000493, … +3 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.ledger 1/7, workshop.inspect 1/7; second half: workshop.run 4/8, workshop.ledger 4/8 (total-variation distance 0.36) (records: dec-0000000067, dec-0000000552, dec-0000000631, dec-0000001158)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.36 ≥ 0.25); the records do not say why (basis: dec-0000000067, dec-0000000552, dec-0000000631, dec-0000001158)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000865, ob-0000001009)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000162, lu-0000000163, lu-0000000243, lu-0000000321, lu-0000000322, lu-0000000399, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.013763168973078704}, weight change {}, losses {'surprise': 0.2846193233814126} (records: lu-0000001183)
- [FACT] Mean absolute error of resolved predictions: 4.42 over the earlier half, 2.81 over the later half (records: pred-0000000085, pred-0000000172, pred-0000000180, pred-0000000414, pred-0000000493, pred-0000000573)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000162, lu-0000000163, lu-0000000243, lu-0000000321, pred-0000000414, pred-0000000493)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 6/14, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000164, mu-0000000244, mu-0000000323, mu-0000000400, mu-0000000479, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001184)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 9, learning updates 25, meta updates 15, obstacles 2 (records: run directory)
