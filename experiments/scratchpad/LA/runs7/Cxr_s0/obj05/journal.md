# CAM Live research journal — run obj05

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-5` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001146)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001141)
- [FACT] Resources used: duration_s 365.72 of 2.592e+06; money 0 (no limit set); compute_s 189.325 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 7/15, workshop.run 7/15, workshop.inspect 1/15 (records: dec-0000000065, dec-0000001121)
- [FACT] operation “workshop.ledger” chosen 7 time(s) (records: dec-0000000065, dec-0000000734, dec-0000000811, dec-0000000888, dec-0000000966, dec-0000001044, … +1 more)
- [FACT] operation “workshop.run” chosen 7 time(s) (records: dec-0000000158, dec-0000000315, dec-0000000380, dec-0000000449, dec-0000000516, dec-0000000581, … +1 more)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000239)

## 3. What succeeded
- [FACT] 10 executed action(s) finished with status ok: workshop.ledger 7/10, workshop.run 2/10, workshop.inspect 1/10 (records: ev-0000000068, ev-0000000161, ev-0000000242, ev-0000000655, ev-0000000737, ev-0000000814, … +4 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000090)
- [FACT] 3 delayed outcome(s) matured for “workshop.run” actions: total 20, mean 6.67, range 6–8 (0 measured by the verifier) (records: ev-0000000174, ev-0000000180, ev-0000000675)

## 4. What failed
- [FACT] 5 action(s) did not complete: denied/resource_limit 5/5 (records: ev-0000000317, ev-0000000383, ev-0000000452, ev-0000000519, ev-0000000584)
- [FACT] 5 obstacle record(s): resource 5/5 (records: ob-0000000389, ob-0000000457, ob-0000000524, ob-0000000590, ob-0000000661)
- [FACT] Obstacle on action acce5f5000078_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 53 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000389)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5161290322580645): “resource_limit” (basis: ob-0000000389)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.1935483870967742): “unknown” (basis: ob-0000000389)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03225806451612903): “invalid_arguments” (basis: ob-0000000389)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03225806451612903): “stale_observation” (basis: ob-0000000389)
- [FACT] Obstacle on action acce5f5000079_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 43 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000457)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.53125): “resource_limit” (basis: ob-0000000457)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.1875): “unknown” (basis: ob-0000000457)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03125): “invalid_arguments” (basis: ob-0000000457)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03125): “stale_observation” (basis: ob-0000000457)
- [FACT] Obstacle on action acce5f5000080_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 33 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000524)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5454545454545454): “resource_limit” (basis: ob-0000000524)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.18181818181818182): “unknown” (basis: ob-0000000524)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.030303030303030304): “invalid_arguments” (basis: ob-0000000524)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.030303030303030304): “stale_observation” (basis: ob-0000000524)
- [FACT] Obstacle on action acce5f5000081_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 23 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000590)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5588235294117647): “resource_limit” (basis: ob-0000000590)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.17647058823529413): “unknown” (basis: ob-0000000590)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.029411764705882353): “invalid_arguments” (basis: ob-0000000590)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.029411764705882353): “stale_observation” (basis: ob-0000000590)
- [FACT] Obstacle on action acce5f5000082_2ef930d55b8ca51c: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 14 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000661)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5714285714285714): “resource_limit” (basis: ob-0000000661)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.17142857142857143): “unknown” (basis: ob-0000000661)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.02857142857142857): “invalid_arguments” (basis: ob-0000000661)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.02857142857142857): “stale_observation” (basis: ob-0000000661)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 4 registered prediction(s) have been resolved; mean absolute error 3.6; 50% within one and 50% within two predictive standard deviations (n=4) (records: pred-0000000091, pred-0000000175, pred-0000000181, pred-0000000676)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.ledger 1/7, workshop.inspect 1/7; second half: workshop.ledger 6/8, workshop.run 2/8 (total-variation distance 0.61) (records: dec-0000000065, dec-0000000516, dec-0000000581, dec-0000001121)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.61 ≥ 0.25); the records do not say why (basis: dec-0000000065, dec-0000000516, dec-0000000581, dec-0000001121)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/17, heads 8/17, semantic_adapters 1/17 (records: lu-0000000072, lu-0000000073, lu-0000000074, lu-0000000164, lu-0000000245, lu-0000000320, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.01403384335239893}, weight change {}, losses {'surprise': 0.41317657190059065} (records: lu-0000001144)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 15/15); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000165, mu-0000000246, mu-0000000323, mu-0000000391, mu-0000000458, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001145)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 4, learning updates 25, meta updates 15, obstacles 5 (records: run directory)
