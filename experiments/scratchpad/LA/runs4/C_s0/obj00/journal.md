# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001070)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001065)
- [FACT] Resources used: duration_s 338.396 of 2.592e+06; money 0 (no limit set); compute_s 97.2277 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: dec-0000000037, dec-0000001045)
- [FACT] operation “workshop.ledger” chosen 8 time(s) (records: dec-0000000037, dec-0000000096, dec-0000000591, dec-0000000670, dec-0000000747, dec-0000000889, … +2 more)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000157, dec-0000000300, dec-0000000377, dec-0000000442, dec-0000000524, dec-0000000824)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000222)

## 3. What succeeded
- [FACT] 12 executed action(s) finished with status ok: workshop.ledger 8/12, workshop.run 3/12, workshop.inspect 1/12 (records: ev-0000000040, ev-0000000099, ev-0000000160, ev-0000000225, ev-0000000303, ev-0000000446, … +6 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000051, ev-0000000112)
- [FACT] 4 delayed outcome(s) matured for “workshop.run” actions: total 12, mean 3, range 2–4 (0 measured by the verifier) (records: ev-0000000173, ev-0000000232, ev-0000000384, ev-0000000466)

## 4. What failed
- [FACT] 3 action(s) did not complete: denied/resource_limit 3/3 (records: ev-0000000379, ev-0000000526, ev-0000000826)
- [FACT] 3 obstacle record(s): resource 3/3 (records: ob-0000000452, ob-0000000600, ob-0000000898)
- [FACT] Obstacle on action acce5f5000005_55669b1f184ce9f7: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 84 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000452)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “resource_limit” (basis: ob-0000000452)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000452)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000452)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000452)
- [FACT] Obstacle on action acce5f5000007_cf0825b160b2542e: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 84 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000600)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “resource_limit” (basis: ob-0000000600)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000000600)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000600)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000600)
- [FACT] Obstacle on action acce5f5000011_cf0825b160b2542e: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 43 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000898)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2857142857142857): “resource_limit” (basis: ob-0000000898)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “invalid_arguments” (basis: ob-0000000898)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000000898)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “visual_grounding” (basis: ob-0000000898)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 5 registered prediction(s) have been resolved; mean absolute error 1.49; 80% within one and 100% within two predictive standard deviations (n=5) (records: pred-0000000052, pred-0000000113, pred-0000000174, pred-0000000385, pred-0000000467)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 6/8, workshop.run 2/8 (total-variation distance 0.46) (records: dec-0000000037, dec-0000000442, dec-0000000524, dec-0000001045)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.46 ≥ 0.25); the records do not say why (basis: dec-0000000037, dec-0000000442, dec-0000000524, dec-0000001045)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000600, ob-0000000898)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 22 of 22 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000102, lu-0000000163, lu-0000000228, lu-0000000229, lu-0000000230, lu-0000000306, … +16 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.011278489999077893}, weight change {}, losses {'surprise': 0.3116944164682661} (records: lu-0000001068)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 12/15, no_policy_update_recorded 3/15); latest bootstrap mix 1.0 (records: mu-0000000043, mu-0000000103, mu-0000000164, mu-0000000231, mu-0000000307, mu-0000000383, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001069)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 5, learning updates 22, meta updates 15, obstacles 3 (records: run directory)
