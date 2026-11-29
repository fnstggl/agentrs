# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001138)
- [FACT] Latest independently verified result: status pending, value 17 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001133)
- [FACT] Resources used: duration_s 371.838 of 2.592e+06; money 0 (no limit set); compute_s 140.44 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 11/15, workshop.ledger 2/15, workshop.inspect 2/15 (records: dec-0000000067, dec-0000001109)
- [FACT] operation “workshop.run” chosen 11 time(s) (records: dec-0000000156, dec-0000000235, dec-0000000314, dec-0000000466, dec-0000000537, dec-0000000637, … +5 more)
- [FACT] operation “workshop.ledger” chosen 2 time(s) (records: dec-0000000067, dec-0000001109)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000386, dec-0000000969)

## 3. What succeeded
- [FACT] 7 executed action(s) finished with status ok: workshop.run 3/7, workshop.ledger 2/7, workshop.inspect 2/7 (records: ev-0000000070, ev-0000000159, ev-0000000238, ev-0000000390, ev-0000000541, ev-0000000973, … +1 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000085)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 23, mean 3.83, range 0–8 (0 measured by the verifier) (records: ev-0000000172, ev-0000000178, ev-0000000256, ev-0000000555, ev-0000000563, ev-0000000577)

## 4. What failed
- [FACT] 8 action(s) did not complete: denied/resource_limit 6/8, failed/unknown 2/8 (records: ev-0000000318, ev-0000000470, ev-0000000639, ev-0000000705, ev-0000000771, ev-0000000837, … +2 more)
- [FACT] 8 obstacle record(s): resource 6/8, informational 2/8 (records: ob-0000000395, ob-0000000547, ob-0000000710, ob-0000000776, ob-0000000843, ob-0000000910, … +2 more)
- [FACT] Obstacle on action acce5f5000053_5687601747230d6a: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 71 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000776)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.42857142857142855): “resource_limit” (basis: ob-0000000776)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.14285714285714285): “unknown” (basis: ob-0000000776)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “invalid_arguments” (basis: ob-0000000776)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “stale_observation” (basis: ob-0000000776)
- [FACT] Obstacle on action acce5f5000054_5687601747230d6a: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 63 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000843)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.45454545454545453): “resource_limit” (basis: ob-0000000843)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.13636363636363635): “unknown” (basis: ob-0000000843)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “invalid_arguments” (basis: ob-0000000843)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “stale_observation” (basis: ob-0000000843)
- [FACT] Obstacle on action acce5f5000055_5687601747230d6a: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 56 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000910)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4782608695652174): “resource_limit” (basis: ob-0000000910)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.13043478260869565): “unknown” (basis: ob-0000000910)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “invalid_arguments” (basis: ob-0000000910)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “stale_observation” (basis: ob-0000000910)
- [FACT] Obstacle on action acce5f5000056_5687601747230d6a: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 47 s”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000978)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5): “resource_limit” (basis: ob-0000000978)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.125): “unknown” (basis: ob-0000000978)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “invalid_arguments” (basis: ob-0000000978)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “stale_observation” (basis: ob-0000000978)
- [FACT] Obstacle on action acce5f5000058_5687601747230d6a: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 9 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001119)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.52): “resource_limit” (basis: ob-0000001119)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.12): “unknown” (basis: ob-0000001119)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “invalid_arguments” (basis: ob-0000001119)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “stale_observation” (basis: ob-0000001119)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 3.72; 43% within one and 71% within two predictive standard deviations (n=7) (records: pred-0000000086, pred-0000000173, pred-0000000179, pred-0000000257, pred-0000000556, pred-0000000564, … +1 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.ledger 1/7, workshop.inspect 1/7; second half: workshop.run 6/8, workshop.inspect 1/8, workshop.ledger 1/8 (total-variation distance 0.04) (records: dec-0000000067, dec-0000000537, dec-0000000637, dec-0000001109)
- [FACT] After 3 obstacle(s) the next chosen action used a different operation (records: ob-0000000395, ob-0000000978, ob-0000001119)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/16, heads 8/16 (records: lu-0000000074, lu-0000000162, lu-0000000241, lu-0000000242, lu-0000000321, lu-0000000322, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.03305158574630254}, weight change {}, losses {'surprise': 0.7260710140399131} (records: lu-0000001136)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 8/14, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 3/14, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000163, mu-0000000243, mu-0000000323, mu-0000000396, mu-0000000474, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001137)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 7, learning updates 24, meta updates 15, obstacles 8 (records: run directory)
