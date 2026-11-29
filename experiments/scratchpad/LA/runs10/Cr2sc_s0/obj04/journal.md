# CAM Live research journal — run obj04

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-4` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001123)
- [FACT] Latest independently verified result: status pending, value 11 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001118)
- [FACT] Resources used: duration_s 344.096 of 2.592e+06; money 0 (no limit set); compute_s 177.618 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 9/15, workshop.ledger 5/15, workshop.inspect 1/15 (records: dec-0000000068, dec-0000001094)
- [FACT] operation “workshop.run” chosen 9 time(s) (records: dec-0000000157, dec-0000000316, dec-0000000460, dec-0000000606, dec-0000000670, dec-0000000751, … +3 more)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000068, dec-0000000381, dec-0000000524, dec-0000000883, dec-0000001094)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000238)

## 3. What succeeded
- [FACT] 8 executed action(s) finished with status ok: workshop.ledger 5/8, workshop.run 2/8, workshop.inspect 1/8 (records: ev-0000000071, ev-0000000160, ev-0000000241, ev-0000000385, ev-0000000528, ev-0000000674, … +2 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000083)
- [FACT] 3 delayed outcome(s) matured for “workshop.run” actions: total 20, mean 6.67, range 2–9 (0 measured by the verifier) (records: ev-0000000177, ev-0000000179, ev-0000000693)

## 4. What failed
- [FACT] 7 action(s) did not complete: denied/resource_limit 7/7 (records: ev-0000000318, ev-0000000462, ev-0000000608, ev-0000000753, ev-0000000817, ev-0000000966, … +1 more)
- [FACT] 7 obstacle record(s): resource 7/7 (records: ob-0000000390, ob-0000000534, ob-0000000679, ob-0000000824, ob-0000000893, ob-0000001036, … +1 more)
- [FACT] Obstacle on action acce5f5000067_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 7 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000679)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.38461538461538464): “resource_limit” (basis: ob-0000000679)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2692307692307692): “unknown” (basis: ob-0000000679)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “invalid_arguments” (basis: ob-0000000679)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “stale_observation” (basis: ob-0000000679)
- [FACT] Obstacle on action acce5f5000069_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 81 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000824)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4074074074074074): “resource_limit” (basis: ob-0000000824)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.25925925925925924): “unknown” (basis: ob-0000000824)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “invalid_arguments” (basis: ob-0000000824)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “stale_observation” (basis: ob-0000000824)
- [FACT] Obstacle on action acce5f5000070_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 72 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000893)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.42857142857142855): “resource_limit” (basis: ob-0000000893)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.25): “unknown” (basis: ob-0000000893)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03571428571428571): “invalid_arguments” (basis: ob-0000000893)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03571428571428571): “stale_observation” (basis: ob-0000000893)
- [FACT] Obstacle on action acce5f5000072_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 27 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000001036)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4482758620689655): “resource_limit” (basis: ob-0000001036)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2413793103448276): “unknown” (basis: ob-0000001036)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.034482758620689655): “invalid_arguments” (basis: ob-0000001036)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.034482758620689655): “stale_observation” (basis: ob-0000001036)
- [FACT] Obstacle on action acce5f5000073_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 17 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001104)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4666666666666667): “resource_limit” (basis: ob-0000001104)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23333333333333334): “unknown” (basis: ob-0000001104)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03333333333333333): “invalid_arguments” (basis: ob-0000001104)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03333333333333333): “stale_observation” (basis: ob-0000001104)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 4 registered prediction(s) have been resolved; mean absolute error 5.18; 50% within one and 100% within two predictive standard deviations (n=4) (records: pred-0000000084, pred-0000000178, pred-0000000180, pred-0000000694)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.run 6/8, workshop.ledger 2/8 (total-variation distance 0.32) (records: dec-0000000068, dec-0000000524, dec-0000000606, dec-0000001094)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.32 ≥ 0.25); the records do not say why (basis: dec-0000000068, dec-0000000524, dec-0000000606, dec-0000001094)
- [FACT] After 4 obstacle(s) the next chosen action used a different operation (records: ob-0000000390, ob-0000000534, ob-0000000893, ob-0000001104)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/15, heads 7/15, semantic_adapters 1/15 (records: lu-0000000163, lu-0000000244, lu-0000000245, lu-0000000321, lu-0000000322, lu-0000000389, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.016516096225161418}, weight change {}, losses {'surprise': 0.3382166629990823} (records: lu-0000001121)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 7/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 4/15, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/15); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000164, mu-0000000246, mu-0000000324, mu-0000000391, mu-0000000466, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001122)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 4, learning updates 24, meta updates 15, obstacles 7 (records: run directory)
