# CAM Live research journal — run obj05

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-2-2-5` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 38 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001169)
- [FACT] Latest independently verified result: status pending, value 1 against target 38, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001164)
- [FACT] Resources used: duration_s 461.167 of 2.592e+06; money 0 (no limit set); compute_s 169.754 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 8/15, workshop.ledger 6/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001139)
- [FACT] operation “workshop.run” chosen 8 time(s) (records: dec-0000000239, dec-0000000475, dec-0000000555, dec-0000000634, dec-0000000715, dec-0000000781, … +2 more)
- [FACT] operation “workshop.ledger” chosen 6 time(s) (records: dec-0000000066, dec-0000000154, dec-0000000397, dec-0000000917, dec-0000000997, dec-0000001139)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000320)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: workshop.ledger 6/11, workshop.run 4/11, workshop.inspect 1/11 (records: ev-0000000069, ev-0000000157, ev-0000000242, ev-0000000323, ev-0000000400, ev-0000000478, … +5 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000088, ev-0000000174)
- [FACT] 5 delayed outcome(s) matured for “workshop.run” actions: total 1, mean 0.2, range 0–1 (0 measured by the verifier) (records: ev-0000000257, ev-0000000261, ev-0000000495, ev-0000000575, ev-0000000655)

## 4. What failed
- [FACT] 4 action(s) did not complete: denied/resource_limit 4/4 (records: ev-0000000717, ev-0000000784, ev-0000000852, ev-0000001076)
- [FACT] 4 obstacle record(s): resource 4/4 (records: ob-0000000789, ob-0000000858, ob-0000000926, ob-0000001150)
- [FACT] Obstacle on action aa9ca0c000083_681c3f9a62b63b90: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 80 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000789)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4444444444444444): “resource_limit” (basis: ob-0000000789)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “invalid_arguments” (basis: ob-0000000789)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “stale_observation” (basis: ob-0000000789)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “visual_grounding” (basis: ob-0000000789)
- [FACT] Obstacle on action aa9ca0c000084_681c3f9a62b63b90: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 71 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000858)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.47368421052631576): “resource_limit” (basis: ob-0000000858)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “invalid_arguments” (basis: ob-0000000858)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “stale_observation” (basis: ob-0000000858)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “visual_grounding” (basis: ob-0000000858)
- [FACT] Obstacle on action aa9ca0c000085_681c3f9a62b63b90: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 62 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000926)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5): “resource_limit” (basis: ob-0000000926)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “invalid_arguments” (basis: ob-0000000926)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “stale_observation” (basis: ob-0000000926)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “visual_grounding” (basis: ob-0000000926)
- [FACT] Obstacle on action aa9ca0c000088_681c3f9a62b63b90: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 22 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001150)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5238095238095238): “resource_limit” (basis: ob-0000001150)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “invalid_arguments” (basis: ob-0000001150)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “stale_observation” (basis: ob-0000001150)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “visual_grounding” (basis: ob-0000001150)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 0.783; 86% within one and 100% within two predictive standard deviations (n=7) (records: pred-0000000089, pred-0000000175, pred-0000000258, pred-0000000262, pred-0000000496, pred-0000000576, … +1 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.run 5/8, workshop.ledger 3/8 (total-variation distance 0.20) (records: dec-0000000066, dec-0000000555, dec-0000000634, dec-0000001139)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000926, ob-0000001150)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000073, lu-0000000160, lu-0000000245, lu-0000000326, lu-0000000327, lu-0000000403, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.05165584102192184}, weight change {}, losses {'surprise': 0.622870803872672} (records: lu-0000001167)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 7/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000161, mu-0000000246, mu-0000000328, mu-0000000405, mu-0000000482, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001168)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 7, learning updates 25, meta updates 15, obstacles 4 (records: run directory)
