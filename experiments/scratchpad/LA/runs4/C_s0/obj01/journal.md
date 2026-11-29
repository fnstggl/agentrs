# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001145)
- [FACT] Latest independently verified result: status pending, value 26 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001140)
- [FACT] Resources used: duration_s 503.719 of 2.592e+06; money 0 (no limit set); compute_s 142.38 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 9/15, workshop.ledger 4/15, workshop.inspect 2/15 (records: dec-0000000066, dec-0000001120)
- [FACT] operation “workshop.run” chosen 9 time(s) (records: dec-0000000066, dec-0000000149, dec-0000000368, dec-0000000448, dec-0000000511, dec-0000000595, … +3 more)
- [FACT] operation “workshop.ledger” chosen 4 time(s) (records: dec-0000000211, dec-0000000889, dec-0000000964, dec-0000001120)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000292, dec-0000001041)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: workshop.run 5/11, workshop.ledger 4/11, workshop.inspect 2/11 (records: ev-0000000069, ev-0000000215, ev-0000000295, ev-0000000371, ev-0000000515, ev-0000000664, … +5 more)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 36, mean 6, range 0–10 (0 measured by the verifier) (records: ev-0000000086, ev-0000000090, ev-0000000389, ev-0000000535, ev-0000000684, ev-0000000831)

## 4. What failed
- [FACT] 4 action(s) did not complete: denied/resource_limit 4/4 (records: ev-0000000151, ev-0000000450, ev-0000000597, ev-0000000744)
- [FACT] 4 obstacle record(s): resource 4/4 (records: ob-0000000221, ob-0000000521, ob-0000000670, ob-0000000817)
- [FACT] Obstacle on action acce5f5000016_cf0825b160b2542e: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 81 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000221)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3333333333333333): “resource_limit” (basis: ob-0000000221)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “invalid_arguments” (basis: ob-0000000221)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “stale_observation” (basis: ob-0000000221)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “visual_grounding” (basis: ob-0000000221)
- [FACT] Obstacle on action acce5f5000020_ceaa83e93374d1c5: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 83 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000521)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.375): “resource_limit” (basis: ob-0000000521)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “invalid_arguments” (basis: ob-0000000521)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “stale_observation” (basis: ob-0000000521)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “visual_grounding” (basis: ob-0000000521)
- [FACT] Obstacle on action acce5f5000022_ceb181b02860b703: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 81 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000670)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4117647058823529): “resource_limit” (basis: ob-0000000670)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “invalid_arguments” (basis: ob-0000000670)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “stale_observation” (basis: ob-0000000670)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “visual_grounding” (basis: ob-0000000670)
- [FACT] Obstacle on action acce5f5000024_cf0825b160b2542e: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 5 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000817)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4444444444444444): “resource_limit” (basis: ob-0000000817)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “invalid_arguments” (basis: ob-0000000817)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “stale_observation” (basis: ob-0000000817)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “visual_grounding” (basis: ob-0000000817)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 6 registered prediction(s) have been resolved; mean absolute error 4.7; 50% within one and 67% within two predictive standard deviations (n=6) (records: pred-0000000087, pred-0000000091, pred-0000000390, pred-0000000536, pred-0000000685, pred-0000000832)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.ledger 1/7, workshop.inspect 1/7; second half: workshop.run 4/8, workshop.ledger 3/8, workshop.inspect 1/8 (total-variation distance 0.23) (records: dec-0000000066, dec-0000000511, dec-0000000595, dec-0000001120)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000221)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/16, experiential 8/16 (records: lu-0000000073, lu-0000000154, lu-0000000219, lu-0000000220, lu-0000000298, lu-0000000374, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.01592444133159173}, weight change {}, losses {'surprise': 0.3282876363627512} (records: lu-0000001143)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 11/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000155, mu-0000000222, mu-0000000299, mu-0000000376, mu-0000000454, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001144)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 6, learning updates 25, meta updates 15, obstacles 4 (records: run directory)
