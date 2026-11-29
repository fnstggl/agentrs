# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001136)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001131)
- [FACT] Resources used: duration_s 327.013 of 2.592e+06; money 0 (no limit set); compute_s 150.717 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 7/15, workshop.run 7/15, workshop.inspect 1/15 (records: dec-0000000065, dec-0000001110)
- [FACT] operation “workshop.ledger” chosen 7 time(s) (records: dec-0000000065, dec-0000000380, dec-0000000734, dec-0000000878, dec-0000000958, dec-0000001034, … +1 more)
- [FACT] operation “workshop.run” chosen 7 time(s) (records: dec-0000000155, dec-0000000235, dec-0000000455, dec-0000000519, dec-0000000601, dec-0000000667, … +1 more)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000299)

## 3. What succeeded
- [FACT] 10 executed action(s) finished with status ok: workshop.ledger 7/10, workshop.run 2/10, workshop.inspect 1/10 (records: ev-0000000068, ev-0000000158, ev-0000000303, ev-0000000383, ev-0000000523, ev-0000000738, … +4 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000082)
- [FACT] 3 delayed outcome(s) matured for “workshop.run” actions: total 11, mean 3.67, range 3–4 (0 measured by the verifier) (records: ev-0000000169, ev-0000000177, ev-0000000543)

## 4. What failed
- [FACT] 5 action(s) did not complete: denied/resource_limit 5/5 (records: ev-0000000237, ev-0000000457, ev-0000000603, ev-0000000670, ev-0000000815)
- [FACT] 5 obstacle record(s): resource 5/5 (records: ob-0000000309, ob-0000000529, ob-0000000675, ob-0000000743, ob-0000000888)
- [FACT] Obstacle on action acce5f5000047_2d9d9290943eab4c: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 83 s”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000309)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.44): “resource_limit” (basis: ob-0000000309)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2): “unknown” (basis: ob-0000000309)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “invalid_arguments” (basis: ob-0000000309)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “stale_observation” (basis: ob-0000000309)
- [FACT] Obstacle on action acce5f5000050_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 32 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000529)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.46153846153846156): “resource_limit” (basis: ob-0000000529)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.19230769230769232): “unknown” (basis: ob-0000000529)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “invalid_arguments” (basis: ob-0000000529)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “stale_observation” (basis: ob-0000000529)
- [FACT] Obstacle on action acce5f5000052_ceaa83e93374d1c5: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 81 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000675)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.48148148148148145): “resource_limit” (basis: ob-0000000675)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.18518518518518517): “unknown” (basis: ob-0000000675)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “invalid_arguments” (basis: ob-0000000675)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “stale_observation” (basis: ob-0000000675)
- [FACT] Obstacle on action acce5f5000053_ceaa83e93374d1c5: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 71 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000743)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5): “resource_limit” (basis: ob-0000000743)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.17857142857142858): “unknown” (basis: ob-0000000743)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03571428571428571): “invalid_arguments” (basis: ob-0000000743)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03571428571428571): “stale_observation” (basis: ob-0000000743)
- [FACT] Obstacle on action acce5f5000055_ceaa83e93374d1c5: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 49 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000888)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5172413793103449): “resource_limit” (basis: ob-0000000888)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.1724137931034483): “unknown” (basis: ob-0000000888)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.034482758620689655): “invalid_arguments” (basis: ob-0000000888)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.034482758620689655): “stale_observation” (basis: ob-0000000888)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 4 registered prediction(s) have been resolved; mean absolute error 2.06; 50% within one and 50% within two predictive standard deviations (n=4) (records: pred-0000000083, pred-0000000170, pred-0000000178, pred-0000000544)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 5/8, workshop.run 3/8 (total-variation distance 0.34) (records: dec-0000000065, dec-0000000519, dec-0000000601, dec-0000001110)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.34 ≥ 0.25); the records do not say why (basis: dec-0000000065, dec-0000000519, dec-0000000601, dec-0000001110)
- [FACT] After 3 obstacle(s) the next chosen action used a different operation (records: ob-0000000309, ob-0000000743, ob-0000000888)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/16, heads 8/16 (records: lu-0000000072, lu-0000000161, lu-0000000240, lu-0000000241, lu-0000000307, lu-0000000308, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.01526412435284942}, weight change {}, losses {'surprise': 0.45255079337820653} (records: lu-0000001134)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 15/15); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000162, mu-0000000243, mu-0000000310, mu-0000000387, mu-0000000461, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001135)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 4, learning updates 24, meta updates 15, obstacles 5 (records: run directory)
