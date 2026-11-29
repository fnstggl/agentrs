# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001013)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001008)
- [FACT] Resources used: duration_s 341.381 of 2.592e+06; money 0 (no limit set); compute_s 100.247 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: dec-0000000037, dec-0000000985)
- [FACT] operation “workshop.ledger” chosen 8 time(s) (records: dec-0000000095, dec-0000000228, dec-0000000296, dec-0000000362, dec-0000000427, dec-0000000493, … +2 more)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000037, dec-0000000159, dec-0000000635, dec-0000000697, dec-0000000778, dec-0000000922)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000561)

## 3. What succeeded
- [FACT] 12 executed action(s) finished with status ok: workshop.ledger 8/12, workshop.run 3/12, workshop.inspect 1/12 (records: ev-0000000040, ev-0000000098, ev-0000000162, ev-0000000231, ev-0000000299, ev-0000000365, … +6 more)
- [FACT] 4 delayed outcome(s) matured for “workshop.run” actions: total 9, mean 2.25, range 2–3 (0 measured by the verifier) (records: ev-0000000052, ev-0000000054, ev-0000000177, ev-0000000720)

## 4. What failed
- [FACT] 3 action(s) did not complete: denied/resource_limit 3/3 (records: ev-0000000637, ev-0000000780, ev-0000000924)
- [FACT] 3 obstacle record(s): resource 3/3 (records: ob-0000000706, ob-0000000853, ob-0000000994)
- [FACT] Obstacle on action acce5f5000009_9334f7d3c96b2276: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 3 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000706)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “resource_limit” (basis: ob-0000000706)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000706)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000706)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000706)
- [FACT] Obstacle on action acce5f5000011_4b535dabc1981ba6: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 84 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000853)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “resource_limit” (basis: ob-0000000853)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000000853)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000853)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000853)
- [FACT] Obstacle on action acce5f5000013_4b535dabc1981ba6: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 63 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000994)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2857142857142857): “resource_limit” (basis: ob-0000000994)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “invalid_arguments” (basis: ob-0000000994)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000000994)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “visual_grounding” (basis: ob-0000000994)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 3 registered prediction(s) have been resolved; mean absolute error 1.02; 100% within one and 100% within two predictive standard deviations (n=3) (records: pred-0000000053, pred-0000000178, pred-0000000721)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 5/7, workshop.run 2/7; second half: workshop.run 4/8, workshop.ledger 3/8, workshop.inspect 1/8 (total-variation distance 0.34) (records: dec-0000000037, dec-0000000427, dec-0000000493, dec-0000000985)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.34 ≥ 0.25); the records do not say why (basis: dec-0000000037, dec-0000000427, dec-0000000493, dec-0000000985)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000853, ob-0000000994)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 21 of 21 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 6/12, heads 6/12 (records: lu-0000000101, lu-0000000165, lu-0000000234, lu-0000000235, lu-0000000236, lu-0000000302, … +15 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.010423697264641738}, weight change {}, losses {'surprise': 0.31974890327968414} (records: lu-0000001011)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 12/15, no_policy_update_recorded 3/15); latest bootstrap mix 1.0 (records: mu-0000000043, mu-0000000102, mu-0000000166, mu-0000000237, mu-0000000303, mu-0000000369, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001012)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 3, learning updates 21, meta updates 15, obstacles 3 (records: run directory)
