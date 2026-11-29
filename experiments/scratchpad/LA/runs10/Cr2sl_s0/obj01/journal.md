# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001165)
- [FACT] Latest independently verified result: status pending, value 8 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001160)
- [FACT] Resources used: duration_s 363.73 of 2.592e+06; money 0 (no limit set); compute_s 137.26 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 6/15, workshop.ledger 5/15, workshop.inspect 4/15 (records: dec-0000000065, dec-0000001135)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000325, dec-0000000485, dec-0000000548, dec-0000000615, dec-0000000991, dec-0000001071)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000065, dec-0000000153, dec-0000000682, dec-0000000914, dec-0000001135)
- [FACT] operation “workshop.inspect” chosen 4 time(s) (records: dec-0000000239, dec-0000000408, dec-0000000760, dec-0000000837)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: workshop.ledger 5/11, workshop.inspect 4/11, workshop.run 2/11 (records: ev-0000000068, ev-0000000156, ev-0000000242, ev-0000000328, ev-0000000411, ev-0000000686, … +5 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000253)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000087, ev-0000000173)
- [FACT] 3 delayed outcome(s) matured for “workshop.run” actions: total 12, mean 4, range 4–4 (0 measured by the verifier) (records: ev-0000000340, ev-0000000348, ev-0000001012)

## 4. What failed
- [FACT] 4 action(s) did not complete: denied/resource_limit 4/4 (records: ev-0000000487, ev-0000000551, ev-0000000618, ev-0000001073)
- [FACT] 4 obstacle record(s): resource 4/4 (records: ob-0000000557, ob-0000000623, ob-0000000692, ob-0000001146)
- [FACT] Obstacle on action acce5f5000020_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 54 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000557)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.47368421052631576): “resource_limit” (basis: ob-0000000557)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “invalid_arguments” (basis: ob-0000000557)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “stale_observation” (basis: ob-0000000557)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “visual_grounding” (basis: ob-0000000557)
- [FACT] Obstacle on action acce5f5000021_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 47 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000623)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5): “resource_limit” (basis: ob-0000000623)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “invalid_arguments” (basis: ob-0000000623)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “stale_observation” (basis: ob-0000000623)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “visual_grounding” (basis: ob-0000000623)
- [FACT] Obstacle on action acce5f5000022_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 38 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000692)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5238095238095238): “resource_limit” (basis: ob-0000000692)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “invalid_arguments” (basis: ob-0000000692)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “stale_observation” (basis: ob-0000000692)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “visual_grounding” (basis: ob-0000000692)
- [FACT] Obstacle on action acce5f5000028_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 82 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001146)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5454545454545454): “resource_limit” (basis: ob-0000001146)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “invalid_arguments” (basis: ob-0000001146)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “stale_observation” (basis: ob-0000001146)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “visual_grounding” (basis: ob-0000001146)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 6 registered prediction(s) have been resolved; mean absolute error 1.83; 67% within one and 67% within two predictive standard deviations (n=6) (records: pred-0000000088, pred-0000000174, pred-0000000254, pred-0000000341, pred-0000000349, pred-0000001013)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 3/7, workshop.ledger 2/7, workshop.inspect 2/7; second half: workshop.run 3/8, workshop.ledger 3/8, workshop.inspect 2/8 (total-variation distance 0.09) (records: dec-0000000065, dec-0000000548, dec-0000000615, dec-0000001135)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000692, ob-0000001146)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000072, lu-0000000159, lu-0000000245, lu-0000000331, lu-0000000332, lu-0000000414, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.014182809388235892}, weight change {}, losses {'surprise': 0.2782666977508279} (records: lu-0000001163)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 9/15, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 4/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/15); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000160, mu-0000000246, mu-0000000333, mu-0000000416, mu-0000000491, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001164)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 6, learning updates 25, meta updates 15, obstacles 4 (records: run directory)
