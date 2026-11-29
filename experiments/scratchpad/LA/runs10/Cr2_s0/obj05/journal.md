# CAM Live research journal — run obj05

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-5` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001148)
- [FACT] Latest independently verified result: status pending, value 25 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001142)
- [FACT] Resources used: duration_s 616.917 of 2.592e+06; money 0 (no limit set); compute_s 210.214 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 12/15, workshop.inspect 2/15, workshop.ledger 1/15 (records: dec-0000000065, dec-0000001130)
- [FACT] operation “workshop.run” chosen 12 time(s) (records: dec-0000000153, dec-0000000233, dec-0000000387, dec-0000000462, dec-0000000551, dec-0000000631, … +6 more)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000311, dec-0000000852)
- [FACT] operation “workshop.ledger” chosen 1 time(s) (records: dec-0000000065)

## 3. What succeeded
- [FACT] 9 executed action(s) finished with status ok: workshop.run 6/9, workshop.inspect 2/9, workshop.ledger 1/9 (records: ev-0000000068, ev-0000000156, ev-0000000236, ev-0000000314, ev-0000000466, ev-0000000554, … +3 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000087)
- [FACT] 8 delayed outcome(s) matured for “workshop.run” actions: total 27, mean 3.38, range 0–7 (0 measured by the verifier) (records: ev-0000000171, ev-0000000175, ev-0000000254, ev-0000000480, ev-0000000494, ev-0000000571, … +2 more)

## 4. What failed
- [FACT] 6 action(s) did not complete: denied/resource_limit 5/6, failed/unknown 1/6 (records: ev-0000000391, ev-0000000792, ev-0000000935, ev-0000001000, ev-0000001067, ev-0000001133)
- [FACT] 6 obstacle record(s): resource 5/6, informational 1/6 (records: ob-0000000472, ob-0000000862, ob-0000001006, ob-0000001072, ob-0000001139, ob-0000001146)
- [FACT] Obstacle on action acce5f5000084_5fe6abf368dc4cfc: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 78 s”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000862)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.46153846153846156): “resource_limit” (basis: ob-0000000862)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.19230769230769232): “unknown” (basis: ob-0000000862)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “invalid_arguments” (basis: ob-0000000862)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “stale_observation” (basis: ob-0000000862)
- [FACT] Obstacle on action acce5f5000086_5fe6abf368dc4cfc: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 35 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000001006)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.48148148148148145): “resource_limit” (basis: ob-0000001006)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.18518518518518517): “unknown” (basis: ob-0000001006)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “invalid_arguments” (basis: ob-0000001006)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “stale_observation” (basis: ob-0000001006)
- [FACT] Obstacle on action acce5f5000087_5fe6abf368dc4cfc: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 26 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000001072)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5): “resource_limit” (basis: ob-0000001072)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.17857142857142858): “unknown” (basis: ob-0000001072)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03571428571428571): “invalid_arguments” (basis: ob-0000001072)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03571428571428571): “stale_observation” (basis: ob-0000001072)
- [FACT] Obstacle on action acce5f5000088_5fe6abf368dc4cfc: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 15 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000001139)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5172413793103449): “resource_limit” (basis: ob-0000001139)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.1724137931034483): “unknown” (basis: ob-0000001139)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.034482758620689655): “invalid_arguments” (basis: ob-0000001139)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.034482758620689655): “stale_observation” (basis: ob-0000001139)
- [FACT] Obstacle on action acce5f5000089_5fe6abf368dc4cfc: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 4 s” (records: ob-0000001146)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5333333333333333): “resource_limit” (basis: ob-0000001146)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “unknown” (basis: ob-0000001146)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03333333333333333): “invalid_arguments” (basis: ob-0000001146)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03333333333333333): “stale_observation” (basis: ob-0000001146)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 2.17; 78% within one and 100% within two predictive standard deviations (n=9) (records: pred-0000000088, pred-0000000172, pred-0000000176, pred-0000000255, pred-0000000481, pred-0000000495, … +3 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000001146)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.ledger 1/7, workshop.inspect 1/7; second half: workshop.run 7/8, workshop.inspect 1/8 (total-variation distance 0.16) (records: dec-0000000065, dec-0000000551, dec-0000000631, dec-0000001130)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000862)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 25 of 26 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 9/19, experiential 9/19, semantic_adapters 1/19 (records: lu-0000000072, lu-0000000159, lu-0000000239, lu-0000000240, lu-0000000317, lu-0000000394, … +19 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.05013009558525962}, weight change {}, losses {'surprise': 0.8430523296641668} (records: lu-0000001145)
- [FACT] Mean absolute error of resolved predictions: 1.77 over the earlier half, 2.48 over the later half (records: pred-0000000088, pred-0000000172, pred-0000000176, pred-0000000481, pred-0000000495, pred-0000000572)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 6/15, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000160, mu-0000000241, mu-0000000318, mu-0000000397, mu-0000000473, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001147)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 9, learning updates 26, meta updates 15, obstacles 6 (records: run directory)
