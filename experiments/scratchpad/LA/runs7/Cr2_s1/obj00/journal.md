# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-1-1-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 76 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001109)
- [FACT] Latest independently verified result: status pending, value 17 against target 76, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001104)
- [FACT] Resources used: duration_s 537.795 of 2.592e+06; money 0 (no limit set); compute_s 101.607 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 9/15, workshop.inspect 3/15, workshop.ledger 3/15 (records: dec-0000000037, dec-0000001081)
- [FACT] operation “workshop.run” chosen 9 time(s) (records: dec-0000000104, dec-0000000254, dec-0000000336, dec-0000000568, dec-0000000649, dec-0000000791, … +3 more)
- [FACT] operation “workshop.inspect” chosen 3 time(s) (records: dec-0000000037, dec-0000000179, dec-0000000712)
- [FACT] operation “workshop.ledger” chosen 3 time(s) (records: dec-0000000414, dec-0000000491, dec-0000001081)

## 3. What succeeded
- [FACT] 12 executed action(s) finished with status ok: workshop.run 6/12, workshop.inspect 3/12, workshop.ledger 3/12 (records: ev-0000000040, ev-0000000107, ev-0000000182, ev-0000000257, ev-0000000339, ev-0000000417, … +6 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000051)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 25, mean 3.57, range 0–8 (0 measured by the verifier) (records: ev-0000000122, ev-0000000124, ev-0000000276, ev-0000000356, ev-0000000589, ev-0000000812, … +1 more)

## 4. What failed
- [FACT] 3 action(s) did not complete: denied/resource_limit 3/3 (records: ev-0000000651, ev-0000000951, ev-0000001016)
- [FACT] 3 obstacle record(s): resource 3/3 (records: ob-0000000721, ob-0000001022, ob-0000001090)
- [FACT] Obstacle on action a44f987000008_ccdf940f8689a043: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 83 s”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000721)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “resource_limit” (basis: ob-0000000721)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000721)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000721)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000721)
- [FACT] Obstacle on action a44f987000012_4b535dabc1981ba6: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 84 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000001022)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “resource_limit” (basis: ob-0000001022)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000001022)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000001022)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000001022)
- [FACT] Obstacle on action a44f987000013_4b535dabc1981ba6: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 77 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001090)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2857142857142857): “resource_limit” (basis: ob-0000001090)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “invalid_arguments” (basis: ob-0000001090)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000001090)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “visual_grounding” (basis: ob-0000001090)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 2.22; 71% within one and 86% within two predictive standard deviations (n=7) (records: pred-0000000052, pred-0000000123, pred-0000000277, pred-0000000357, pred-0000000590, pred-0000000813, … +1 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 3/7, workshop.inspect 2/7, workshop.ledger 2/7; second half: workshop.run 6/8, workshop.inspect 1/8, workshop.ledger 1/8 (total-variation distance 0.32) (records: dec-0000000037, dec-0000000491, dec-0000000568, dec-0000001081)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.32 ≥ 0.25); the records do not say why (basis: dec-0000000037, dec-0000000491, dec-0000000568, dec-0000001081)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000721, ob-0000001090)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 22 of 22 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000110, lu-0000000185, lu-0000000260, lu-0000000261, lu-0000000262, lu-0000000342, … +16 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.018324392410204914}, weight change {}, losses {'surprise': 0.35131790028371135} (records: lu-0000001107)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (no_policy_update_recorded 3/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000043, mu-0000000111, mu-0000000186, mu-0000000263, mu-0000000343, mu-0000000421, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001108)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 7, learning updates 22, meta updates 15, obstacles 3 (records: run directory)
