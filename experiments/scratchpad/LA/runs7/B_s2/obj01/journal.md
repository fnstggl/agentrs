# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-2-2-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 38 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001139)
- [FACT] Latest independently verified result: status pending, value 2 against target 38, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001134)
- [FACT] Resources used: duration_s 438.292 of 2.592e+06; money 0 (no limit set); compute_s 151.88 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 9/15, workshop.ledger 5/15, workshop.inspect 1/15 (records: dec-0000000061, dec-0000001114)
- [FACT] operation “workshop.run” chosen 9 time(s) (records: dec-0000000225, dec-0000000459, dec-0000000524, dec-0000000591, dec-0000000672, dec-0000000738, … +3 more)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000061, dec-0000000144, dec-0000000382, dec-0000001037, dec-0000001114)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000306)

## 3. What succeeded
- [FACT] 10 executed action(s) finished with status ok: workshop.ledger 5/10, workshop.run 4/10, workshop.inspect 1/10 (records: ev-0000000064, ev-0000000147, ev-0000000228, ev-0000000309, ev-0000000385, ev-0000000595, … +4 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000079, ev-0000000158)
- [FACT] 5 delayed outcome(s) matured for “workshop.run” actions: total 2, mean 0.4, range 0–2 (0 measured by the verifier) (records: ev-0000000246, ev-0000000248, ev-0000000614, ev-0000000830, ev-0000000978)

## 4. What failed
- [FACT] 5 action(s) did not complete: denied/resource_limit 5/5 (records: ev-0000000461, ev-0000000527, ev-0000000674, ev-0000000741, ev-0000000891)
- [FACT] 5 obstacle record(s): resource 5/5 (records: ob-0000000532, ob-0000000600, ob-0000000748, ob-0000000816, ob-0000000964)
- [FACT] Obstacle on action aa9ca0c000020_55669b1f184ce9f7: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 41 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000532)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15384615384615385): “resource_limit” (basis: ob-0000000532)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15384615384615385): “unknown” (basis: ob-0000000532)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000000532)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000532)
- [FACT] Obstacle on action aa9ca0c000021_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 31 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000600)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.21428571428571427): “resource_limit” (basis: ob-0000000600)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.14285714285714285): “unknown” (basis: ob-0000000600)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “invalid_arguments” (basis: ob-0000000600)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000000600)
- [FACT] Obstacle on action aa9ca0c000023_d115118032eaf5e2: “workshop.run: resource: rate limit: station S5 accepts one run per 150 s; retry in 83 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000748)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.26666666666666666): “resource_limit” (basis: ob-0000000748)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.13333333333333333): “unknown” (basis: ob-0000000748)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “invalid_arguments” (basis: ob-0000000748)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “stale_observation” (basis: ob-0000000748)
- [FACT] Obstacle on action aa9ca0c000024_f7dfe5dae8efb6f8: “workshop.run: resource: rate limit: station S5 accepts one run per 150 s; retry in 74 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000816)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3125): “resource_limit” (basis: ob-0000000816)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.125): “unknown” (basis: ob-0000000816)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “invalid_arguments” (basis: ob-0000000816)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “stale_observation” (basis: ob-0000000816)
- [FACT] Obstacle on action aa9ca0c000026_2d9d9290943eab4c: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 82 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000964)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.35294117647058826): “resource_limit” (basis: ob-0000000964)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.11764705882352941): “unknown” (basis: ob-0000000964)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “invalid_arguments” (basis: ob-0000000964)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “stale_observation” (basis: ob-0000000964)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 6 registered prediction(s) have been resolved; mean absolute error 1.08; 83% within one and 100% within two predictive standard deviations (n=6) (records: pred-0000000080, pred-0000000159, pred-0000000247, pred-0000000615, pred-0000000831, pred-0000000979)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.run 6/8, workshop.ledger 2/8 (total-variation distance 0.32) (records: dec-0000000061, dec-0000000524, dec-0000000591, dec-0000001114)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.32 ≥ 0.25); the records do not say why (basis: dec-0000000061, dec-0000000524, dec-0000000591, dec-0000001114)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/16, experiential 8/16 (records: lu-0000000068, lu-0000000150, lu-0000000231, lu-0000000232, lu-0000000312, lu-0000000388, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.020169281233880752}, weight change {}, losses {'surprise': 0.36446127369432696} (records: lu-0000001137)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 4/15, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000069, mu-0000000151, mu-0000000233, mu-0000000313, mu-0000000390, mu-0000000467, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001138)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 6, learning updates 25, meta updates 15, obstacles 5 (records: run directory)
