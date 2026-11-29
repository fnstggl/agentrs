# CAM Live research journal — run obj04

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-2-2-4` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 38 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001204)
- [FACT] Latest independently verified result: status pending, value 1 against target 38, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001199)
- [FACT] Resources used: duration_s 400.404 of 2.592e+06; money 0 (no limit set); compute_s 149.079 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 10/15, workshop.run 4/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001178)
- [FACT] operation “workshop.ledger” chosen 10 time(s) (records: dec-0000000066, dec-0000000153, dec-0000000240, dec-0000000497, dec-0000000573, dec-0000000649, … +4 more)
- [FACT] operation “workshop.run” chosen 4 time(s) (records: dec-0000000416, dec-0000000727, dec-0000000805, dec-0000000958)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000326)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.ledger 10/14, workshop.run 3/14, workshop.inspect 1/14 (records: ev-0000000069, ev-0000000156, ev-0000000243, ev-0000000329, ev-0000000419, ev-0000000500, … +8 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000342)
- [FACT] 3 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000081, ev-0000000171, ev-0000000258)
- [FACT] 4 delayed outcome(s) matured for “workshop.run” actions: total 1, mean 0.25, range 0–1 (0 measured by the verifier) (records: ev-0000000434, ev-0000000438, ev-0000000747, ev-0000000825)

## 4. What failed
- [FACT] 1 action(s) did not complete: denied/resource_limit 1/1 (records: ev-0000000960)
- [FACT] 1 obstacle record(s): resource 1/1 (records: ob-0000001032)
- [FACT] Obstacle on action aa9ca0c000071_8c5d970814bce810: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 66 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001032)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4117647058823529): “resource_limit” (basis: ob-0000001032)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “invalid_arguments” (basis: ob-0000001032)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “stale_observation” (basis: ob-0000001032)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “visual_grounding” (basis: ob-0000001032)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 0.797; 100% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000082, pred-0000000172, pred-0000000259, pred-0000000343, pred-0000000435, pred-0000000439, … +2 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 5/7, workshop.inspect 1/7, workshop.run 1/7; second half: workshop.ledger 5/8, workshop.run 3/8 (total-variation distance 0.23) (records: dec-0000000066, dec-0000000573, dec-0000000649, dec-0000001178)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000001032)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 22 of 23 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000159, lu-0000000246, lu-0000000332, lu-0000000333, lu-0000000334, lu-0000000422, … +16 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.013852047585680038}, weight change {}, losses {'surprise': 0.3206311979208887} (records: lu-0000001202)
- [FACT] Mean absolute error of resolved predictions: 0.943 over the earlier half, 0.65 over the later half (records: pred-0000000082, pred-0000000172, pred-0000000259, pred-0000000435, pred-0000000439, pred-0000000748)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000159, lu-0000000246, lu-0000000332, lu-0000000333, pred-0000000435, pred-0000000439)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 5/14, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 4/14, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000160, mu-0000000247, mu-0000000335, mu-0000000423, mu-0000000504, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001203)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 8, learning updates 23, meta updates 15, obstacles 1 (records: run directory)
