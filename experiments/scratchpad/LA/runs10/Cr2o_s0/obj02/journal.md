# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001187)
- [FACT] Latest independently verified result: status pending, value 22 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001182)
- [FACT] Resources used: duration_s 393.889 of 2.592e+06; money 0 (no limit set); compute_s 147.565 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 9/15, workshop.run 5/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001162)
- [FACT] operation “workshop.ledger” chosen 9 time(s) (records: dec-0000000066, dec-0000000155, dec-0000000624, dec-0000000769, dec-0000000850, dec-0000000927, … +3 more)
- [FACT] operation “workshop.run” chosen 5 time(s) (records: dec-0000000242, dec-0000000401, dec-0000000479, dec-0000000559, dec-0000000703)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000324)

## 3. What succeeded
- [FACT] 13 executed action(s) finished with status ok: workshop.ledger 9/13, workshop.run 3/13, workshop.inspect 1/13 (records: ev-0000000069, ev-0000000158, ev-0000000245, ev-0000000327, ev-0000000404, ev-0000000482, … +7 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000085, ev-0000000170)
- [FACT] 4 delayed outcome(s) matured for “workshop.run” actions: total 26, mean 6.5, range 4–10 (0 measured by the verifier) (records: ev-0000000257, ev-0000000265, ev-0000000421, ev-0000000501)

## 4. What failed
- [FACT] 2 action(s) did not complete: denied/resource_limit 2/2 (records: ev-0000000561, ev-0000000705)
- [FACT] 2 obstacle record(s): resource 2/2 (records: ob-0000000633, ob-0000000779)
- [FACT] Obstacle on action acce5f5000036_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 81 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000633)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3888888888888889): “resource_limit” (basis: ob-0000000633)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.1111111111111111): “unknown” (basis: ob-0000000633)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “invalid_arguments” (basis: ob-0000000633)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “stale_observation” (basis: ob-0000000633)
- [FACT] Obstacle on action acce5f5000038_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 61 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000779)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.42105263157894735): “resource_limit” (basis: ob-0000000779)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.10526315789473684): “unknown” (basis: ob-0000000779)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “invalid_arguments” (basis: ob-0000000779)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “stale_observation” (basis: ob-0000000779)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 6 registered prediction(s) have been resolved; mean absolute error 2.93; 50% within one and 50% within two predictive standard deviations (n=6) (records: pred-0000000086, pred-0000000171, pred-0000000258, pred-0000000266, pred-0000000422, pred-0000000502)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 7/8, workshop.run 1/8 (total-variation distance 0.59) (records: dec-0000000066, dec-0000000559, dec-0000000624, dec-0000001162)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.59 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000559, dec-0000000624, dec-0000001162)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000633, ob-0000000779)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/16, experiential 8/16 (records: lu-0000000161, lu-0000000162, lu-0000000248, lu-0000000249, lu-0000000330, lu-0000000407, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.009098847933070149}, weight change {}, losses {'surprise': 0.22996194556769242} (records: lu-0000001185)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 9/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000163, mu-0000000250, mu-0000000331, mu-0000000408, mu-0000000488, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001186)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 6, learning updates 25, meta updates 15, obstacles 2 (records: run directory)
