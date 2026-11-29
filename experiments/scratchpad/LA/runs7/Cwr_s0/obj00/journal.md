# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001023)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001018)
- [FACT] Resources used: duration_s 307.416 of 2.592e+06; money 0 (no limit set); compute_s 96.2845 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 6/15, workshop.ledger 6/15, workshop.inspect 3/15 (records: dec-0000000037, dec-0000000998)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000037, dec-0000000157, dec-0000000488, dec-0000000554, dec-0000000622, dec-0000000703)
- [FACT] operation “workshop.ledger” chosen 6 time(s) (records: dec-0000000094, dec-0000000213, dec-0000000283, dec-0000000349, dec-0000000922, dec-0000000998)
- [FACT] operation “workshop.inspect” chosen 3 time(s) (records: dec-0000000415, dec-0000000766, dec-0000000847)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: workshop.ledger 6/11, workshop.inspect 3/11, workshop.run 2/11 (records: ev-0000000040, ev-0000000097, ev-0000000217, ev-0000000286, ev-0000000352, ev-0000000418, … +5 more)
- [FACT] 3 delayed outcome(s) matured for “workshop.run” actions: total 8, mean 2.67, range 2–4 (0 measured by the verifier) (records: ev-0000000051, ev-0000000053, ev-0000000645)

## 4. What failed
- [FACT] 4 action(s) did not complete: denied/resource_limit 4/4 (records: ev-0000000159, ev-0000000490, ev-0000000557, ev-0000000705)
- [FACT] 4 obstacle record(s): resource 4/4 (records: ob-0000000224, ob-0000000562, ob-0000000631, ob-0000000777)
- [FACT] Obstacle on action acce5f5000002_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 74 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000224)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “resource_limit” (basis: ob-0000000224)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000224)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000224)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000224)
- [FACT] Obstacle on action acce5f5000007_55669b1f184ce9f7: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 10 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000562)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “resource_limit” (basis: ob-0000000562)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000000562)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000562)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000562)
- [FACT] Obstacle on action acce5f5000008_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 2 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000631)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2857142857142857): “resource_limit” (basis: ob-0000000631)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “invalid_arguments” (basis: ob-0000000631)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000000631)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “visual_grounding” (basis: ob-0000000631)
- [FACT] Obstacle on action acce5f5000010_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 84 s”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000777)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3333333333333333): “resource_limit” (basis: ob-0000000777)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “invalid_arguments” (basis: ob-0000000777)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “stale_observation” (basis: ob-0000000777)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “visual_grounding” (basis: ob-0000000777)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 2 registered prediction(s) have been resolved; mean absolute error 1.86; 50% within one and 100% within two predictive standard deviations (n=2) (records: pred-0000000052, pred-0000000646)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 4/7, workshop.run 2/7, workshop.inspect 1/7; second half: workshop.run 4/8, workshop.inspect 2/8, workshop.ledger 2/8 (total-variation distance 0.32) (records: dec-0000000037, dec-0000000415, dec-0000000488, dec-0000000998)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.32 ≥ 0.25); the records do not say why (basis: dec-0000000037, dec-0000000415, dec-0000000488, dec-0000000998)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000224, ob-0000000777)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 21 of 21 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 6/12, heads 6/12 (records: lu-0000000100, lu-0000000162, lu-0000000221, lu-0000000222, lu-0000000223, lu-0000000289, … +15 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.011947783581723829}, weight change {}, losses {'surprise': 0.37886500584386185} (records: lu-0000001021)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 12/15, no_policy_update_recorded 3/15); latest bootstrap mix 1.0 (records: mu-0000000043, mu-0000000101, mu-0000000163, mu-0000000225, mu-0000000290, mu-0000000356, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001022)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 2, learning updates 21, meta updates 15, obstacles 4 (records: run directory)
