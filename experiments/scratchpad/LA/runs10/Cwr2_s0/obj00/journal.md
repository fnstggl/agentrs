# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001096)
- [FACT] Latest independently verified result: status pending, value 2 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001091)
- [FACT] Resources used: duration_s 282.46 of 2.592e+06; money 0 (no limit set); compute_s 111.19 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 6/15, workshop.run 5/15, workshop.inspect 4/15 (records: dec-0000000037, dec-0000001068)
- [FACT] operation “workshop.ledger” chosen 6 time(s) (records: dec-0000000037, dec-0000000096, dec-0000000234, dec-0000000479, dec-0000000923, dec-0000001068)
- [FACT] operation “workshop.run” chosen 5 time(s) (records: dec-0000000643, dec-0000000722, dec-0000000788, dec-0000000855, dec-0000001003)
- [FACT] operation “workshop.inspect” chosen 4 time(s) (records: dec-0000000157, dec-0000000317, dec-0000000398, dec-0000000561)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: workshop.ledger 6/11, workshop.inspect 4/11, workshop.run 1/11 (records: ev-0000000040, ev-0000000099, ev-0000000160, ev-0000000237, ev-0000000320, ev-0000000401, … +5 more)
- [FACT] 4 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000171, ev-0000000331, ev-0000000412, ev-0000000580)
- [FACT] 4 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000051, ev-0000000112, ev-0000000254, ev-0000000498)
- [FACT] 2 delayed outcome(s) matured for “workshop.run” actions: total 4, mean 2, range 2–2 (0 measured by the verifier) (records: ev-0000000659, ev-0000000665)

## 4. What failed
- [FACT] 4 action(s) did not complete: denied/resource_limit 4/4 (records: ev-0000000724, ev-0000000791, ev-0000000858, ev-0000001005)
- [FACT] 4 obstacle record(s): resource 4/4 (records: ob-0000000796, ob-0000000864, ob-0000000932, ob-0000001077)
- [FACT] Obstacle on action acce5f5000009_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 83 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000796)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “resource_limit” (basis: ob-0000000796)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000796)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000796)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000796)
- [FACT] Obstacle on action acce5f5000010_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 74 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000864)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “resource_limit” (basis: ob-0000000864)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000000864)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000864)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000864)
- [FACT] Obstacle on action acce5f5000011_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 67 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000932)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2857142857142857): “resource_limit” (basis: ob-0000000932)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “invalid_arguments” (basis: ob-0000000932)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000000932)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “visual_grounding” (basis: ob-0000000932)
- [FACT] Obstacle on action acce5f5000013_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 48 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001077)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3333333333333333): “resource_limit” (basis: ob-0000001077)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “invalid_arguments” (basis: ob-0000001077)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “stale_observation” (basis: ob-0000001077)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “visual_grounding” (basis: ob-0000001077)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 0.497; 89% within one and 89% within two predictive standard deviations (n=9) (records: pred-0000000052, pred-0000000113, pred-0000000172, pred-0000000255, pred-0000000332, pred-0000000413, … +3 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 4/7, workshop.inspect 3/7; second half: workshop.run 5/8, workshop.ledger 2/8, workshop.inspect 1/8 (total-variation distance 0.62) (records: dec-0000000037, dec-0000000479, dec-0000000561, dec-0000001068)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.62 ≥ 0.25); the records do not say why (basis: dec-0000000037, dec-0000000479, dec-0000000561, dec-0000001068)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000932, ob-0000001077)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 22 of 22 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000102, lu-0000000163, lu-0000000240, lu-0000000241, lu-0000000242, lu-0000000323, … +16 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.013723052663147762}, weight change {}, losses {'surprise': 0.38127243812080575} (records: lu-0000001094)
- [FACT] Mean absolute error of resolved predictions: 0.454 over the earlier half, 0.532 over the later half (records: pred-0000000052, pred-0000000113, pred-0000000172, pred-0000000332, pred-0000000413, pred-0000000499)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 6/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 4/15, no_policy_update_recorded 3/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/15); latest bootstrap mix 1.0 (records: mu-0000000043, mu-0000000103, mu-0000000164, mu-0000000243, mu-0000000324, mu-0000000405, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001095)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 9, learning updates 22, meta updates 15, obstacles 4 (records: run directory)
