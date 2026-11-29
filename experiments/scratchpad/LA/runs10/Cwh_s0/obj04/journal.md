# CAM Live research journal — run obj04

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-4` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001182)
- [FACT] Latest independently verified result: status pending, value 27 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001177)
- [FACT] Resources used: duration_s 600.646 of 2.592e+06; money 0 (no limit set); compute_s 159.24 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 8/15, workshop.ledger 4/15, workshop.inspect 3/15 (records: dec-0000000066, dec-0000001157)
- [FACT] operation “workshop.run” chosen 8 time(s) (records: dec-0000000241, dec-0000000322, dec-0000000387, dec-0000000468, dec-0000000610, dec-0000000766, … +2 more)
- [FACT] operation “workshop.ledger” chosen 4 time(s) (records: dec-0000000066, dec-0000000154, dec-0000000689, dec-0000001080)
- [FACT] operation “workshop.inspect” chosen 3 time(s) (records: dec-0000000530, dec-0000000924, dec-0000001157)

## 3. What succeeded
- [FACT] 13 executed action(s) finished with status ok: workshop.run 6/13, workshop.ledger 4/13, workshop.inspect 3/13 (records: ev-0000000069, ev-0000000157, ev-0000000244, ev-0000000391, ev-0000000534, ev-0000000613, … +7 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000085, ev-0000000170)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 30, mean 4.29, range 3–7 (0 measured by the verifier) (records: ev-0000000259, ev-0000000263, ev-0000000410, ev-0000000632, ev-0000000786, ev-0000000866, … +1 more)

## 4. What failed
- [FACT] 2 action(s) did not complete: denied/resource_limit 2/2 (records: ev-0000000324, ev-0000000470)
- [FACT] 2 obstacle record(s): resource 2/2 (records: ob-0000000396, ob-0000000539)
- [FACT] Obstacle on action acce5f5000063_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 82 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000396)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5217391304347826): “resource_limit” (basis: ob-0000000396)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08695652173913043): “unknown” (basis: ob-0000000396)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “invalid_arguments” (basis: ob-0000000396)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “stale_observation” (basis: ob-0000000396)
- [FACT] Obstacle on action acce5f5000065_8ef8f995b822b289: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 82 s”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000539)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5416666666666666): “resource_limit” (basis: ob-0000000539)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “unknown” (basis: ob-0000000539)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “invalid_arguments” (basis: ob-0000000539)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “stale_observation” (basis: ob-0000000539)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 1.61; 67% within one and 78% within two predictive standard deviations (n=9) (records: pred-0000000086, pred-0000000171, pred-0000000260, pred-0000000264, pred-0000000411, pred-0000000633, … +3 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.run 4/8, workshop.ledger 2/8, workshop.inspect 2/8 (total-variation distance 0.11) (records: dec-0000000066, dec-0000000530, dec-0000000610, dec-0000001157)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000539)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 22 of 23 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000160, lu-0000000247, lu-0000000327, lu-0000000328, lu-0000000329, lu-0000000395, … +16 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.005127770296200467}, weight change {}, losses {'surprise': 0.21177641944395528} (records: lu-0000001180)
- [FACT] Mean absolute error of resolved predictions: 1.63 over the earlier half, 1.59 over the later half (records: pred-0000000086, pred-0000000171, pred-0000000260, pred-0000000411, pred-0000000633, pred-0000000787)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000160, lu-0000000247, lu-0000000327, lu-0000000328, pred-0000000411, pred-0000000633)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/15, no_supported_episode:effective_sample_size_too_small | pooled: insufficient_ind… 1/15); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000161, mu-0000000248, mu-0000000331, mu-0000000397, mu-0000000474, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001181)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 9, learning updates 23, meta updates 15, obstacles 2 (records: run directory)
