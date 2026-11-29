# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-1-1-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 76 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001185)
- [FACT] Latest independently verified result: status pending, value 6 against target 76, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001180)
- [FACT] Resources used: duration_s 267.121 of 2.592e+06; money 0 (no limit set); compute_s 130.732 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 7/15, workshop.run 6/15, workshop.inspect 2/15 (records: dec-0000000068, dec-0000001160)
- [FACT] operation “workshop.ledger” chosen 7 time(s) (records: dec-0000000068, dec-0000000155, dec-0000000243, dec-0000000328, dec-0000000501, dec-0000001079, … +1 more)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000589, dec-0000000670, dec-0000000736, dec-0000000882, dec-0000000944, dec-0000001013)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000413, dec-0000000802)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000004, exp-0000000005)

## 3. What succeeded
- [FACT] 10 executed action(s) finished with status ok: workshop.ledger 7/10, workshop.inspect 2/10, workshop.run 1/10 (records: ev-0000000071, ev-0000000158, ev-0000000246, ev-0000000331, ev-0000000416, ev-0000000504, … +4 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000428)
- [FACT] 5 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000085, ev-0000000173, ev-0000000257, ev-0000000346, ev-0000000516)
- [FACT] 2 delayed outcome(s) matured for “workshop.run” actions: total 12, mean 6, range 6–6 (0 measured by the verifier) (records: ev-0000000607, ev-0000000611)

## 4. What failed
- [FACT] 5 action(s) did not complete: denied/resource_limit 5/5 (records: ev-0000000672, ev-0000000739, ev-0000000884, ev-0000000947, ev-0000001016)
- [FACT] 5 obstacle record(s): resource 5/5 (records: ob-0000000744, ob-0000000812, ob-0000000953, ob-0000001021, ob-0000001089)
- [FACT] Obstacle on action a44f987000037_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 83 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000744)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3333333333333333): “resource_limit” (basis: ob-0000000744)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “invalid_arguments” (basis: ob-0000000744)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “stale_observation” (basis: ob-0000000744)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “visual_grounding” (basis: ob-0000000744)
- [FACT] Obstacle on action a44f987000038_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 73 s”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000812)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.375): “resource_limit” (basis: ob-0000000812)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “invalid_arguments” (basis: ob-0000000812)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “stale_observation” (basis: ob-0000000812)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “visual_grounding” (basis: ob-0000000812)
- [FACT] Obstacle on action a44f987000040_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 38 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000953)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4117647058823529): “resource_limit” (basis: ob-0000000953)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “invalid_arguments” (basis: ob-0000000953)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “stale_observation” (basis: ob-0000000953)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “visual_grounding” (basis: ob-0000000953)
- [FACT] Obstacle on action a44f987000041_2d9d9290943eab4c: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 31 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000001021)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4444444444444444): “resource_limit” (basis: ob-0000001021)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “invalid_arguments” (basis: ob-0000001021)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “stale_observation” (basis: ob-0000001021)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “visual_grounding” (basis: ob-0000001021)
- [FACT] Obstacle on action a44f987000042_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 21 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001089)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.47368421052631576): “resource_limit” (basis: ob-0000001089)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “invalid_arguments” (basis: ob-0000001089)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “stale_observation” (basis: ob-0000001089)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “visual_grounding” (basis: ob-0000001089)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 1.93; 75% within one and 75% within two predictive standard deviations (n=8) (records: pred-0000000086, pred-0000000174, pred-0000000258, pred-0000000347, pred-0000000429, pred-0000000517, … +2 more)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000004, exp-0000000005)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 5/7, workshop.inspect 1/7, workshop.run 1/7; second half: workshop.run 5/8, workshop.ledger 2/8, workshop.inspect 1/8 (total-variation distance 0.48) (records: dec-0000000068, dec-0000000589, dec-0000000670, dec-0000001160)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.48 ≥ 0.25); the records do not say why (basis: dec-0000000068, dec-0000000589, dec-0000000670, dec-0000001160)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000812, ob-0000001089)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/16, heads 8/16 (records: lu-0000000161, lu-0000000162, lu-0000000163, lu-0000000249, lu-0000000334, lu-0000000419, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.019431420704475445}, weight change {}, losses {'surprise': 0.4503325765348195} (records: lu-0000001183)
- [FACT] Mean absolute error of resolved predictions: 0.894 over the earlier half, 2.97 over the later half (records: pred-0000000086, pred-0000000174, pred-0000000258, pred-0000000429, pred-0000000517, pred-0000000608)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 6/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 6/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000164, mu-0000000250, mu-0000000335, mu-0000000421, mu-0000000509, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001184)
- [FACT] Record counts — decisions 15, experiments 2, resolved predictions 8, learning updates 24, meta updates 15, obstacles 5 (records: run directory)
