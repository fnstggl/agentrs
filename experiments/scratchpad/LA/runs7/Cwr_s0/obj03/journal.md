# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001162)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001157)
- [FACT] Resources used: duration_s 278.34 of 2.592e+06; money 0 (no limit set); compute_s 147.001 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 10/15, workshop.run 4/15, workshop.inspect 1/15 (records: dec-0000000067, dec-0000001136)
- [FACT] operation “workshop.ledger” chosen 10 time(s) (records: dec-0000000067, dec-0000000155, dec-0000000596, dec-0000000676, dec-0000000753, dec-0000000830, … +4 more)
- [FACT] operation “workshop.run” chosen 4 time(s) (records: dec-0000000240, dec-0000000397, dec-0000000460, dec-0000000527)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000321)

## 3. What succeeded
- [FACT] 12 executed action(s) finished with status ok: workshop.ledger 10/12, workshop.run 1/12, workshop.inspect 1/12 (records: ev-0000000070, ev-0000000158, ev-0000000243, ev-0000000324, ev-0000000600, ev-0000000679, … +6 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000084, ev-0000000171)
- [FACT] 2 delayed outcome(s) matured for “workshop.run” actions: total 12, mean 6, range 6–6 (0 measured by the verifier) (records: ev-0000000256, ev-0000000264)

## 4. What failed
- [FACT] 3 action(s) did not complete: denied/resource_limit 3/3 (records: ev-0000000399, ev-0000000463, ev-0000000530)
- [FACT] 3 obstacle record(s): resource 3/3 (records: ob-0000000469, ob-0000000536, ob-0000000605)
- [FACT] Obstacle on action acce5f5000049_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 52 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000469)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4444444444444444): “resource_limit” (basis: ob-0000000469)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “invalid_arguments” (basis: ob-0000000469)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “stale_observation” (basis: ob-0000000469)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “visual_grounding” (basis: ob-0000000469)
- [FACT] Obstacle on action acce5f5000050_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 44 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000536)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.47368421052631576): “resource_limit” (basis: ob-0000000536)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “invalid_arguments” (basis: ob-0000000536)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “stale_observation” (basis: ob-0000000536)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “visual_grounding” (basis: ob-0000000536)
- [FACT] Obstacle on action acce5f5000051_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 35 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000605)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5): “resource_limit” (basis: ob-0000000605)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “invalid_arguments” (basis: ob-0000000605)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “stale_observation” (basis: ob-0000000605)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “visual_grounding” (basis: ob-0000000605)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 4 registered prediction(s) have been resolved; mean absolute error 3.12; 50% within one and 50% within two predictive standard deviations (n=4) (records: pred-0000000085, pred-0000000172, pred-0000000257, pred-0000000265)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 8/8 (total-variation distance 0.71) (records: dec-0000000067, dec-0000000527, dec-0000000596, dec-0000001136)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.71 ≥ 0.25); the records do not say why (basis: dec-0000000067, dec-0000000527, dec-0000000596, dec-0000001136)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000605)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/16, heads 8/16 (records: lu-0000000161, lu-0000000246, lu-0000000247, lu-0000000248, lu-0000000327, lu-0000000402, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.0066386860931085916}, weight change {}, losses {'surprise': 0.2572388990662794} (records: lu-0000001160)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 15/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000162, mu-0000000249, mu-0000000328, mu-0000000403, mu-0000000471, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001161)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 4, learning updates 24, meta updates 15, obstacles 3 (records: run directory)
