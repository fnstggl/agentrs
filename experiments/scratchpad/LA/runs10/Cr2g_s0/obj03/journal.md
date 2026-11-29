# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001118)
- [FACT] Latest independently verified result: status pending, value 10 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001113)
- [FACT] Resources used: duration_s 309.675 of 2.592e+06; money 0 (no limit set); compute_s 143.307 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 9/15, workshop.ledger 5/15, workshop.inspect 1/15 (records: dec-0000000067, dec-0000001091)
- [FACT] operation “workshop.run” chosen 9 time(s) (records: dec-0000000155, dec-0000000312, dec-0000000456, dec-0000000519, dec-0000000669, dec-0000000733, … +3 more)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000067, dec-0000000376, dec-0000000589, dec-0000001014, dec-0000001091)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000235)

## 3. What succeeded
- [FACT] 8 executed action(s) finished with status ok: workshop.ledger 5/8, workshop.run 2/8, workshop.inspect 1/8 (records: ev-0000000070, ev-0000000158, ev-0000000238, ev-0000000380, ev-0000000593, ev-0000000737, … +2 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000084)
- [FACT] 3 delayed outcome(s) matured for “workshop.run” actions: total 13, mean 4.33, range 3–7 (0 measured by the verifier) (records: ev-0000000173, ev-0000000177, ev-0000000756)

## 4. What failed
- [FACT] 7 action(s) did not complete: denied/resource_limit 7/7 (records: ev-0000000314, ev-0000000458, ev-0000000522, ev-0000000671, ev-0000000816, ev-0000000884, … +1 more)
- [FACT] 7 obstacle record(s): resource 7/7 (records: ob-0000000385, ob-0000000529, ob-0000000598, ob-0000000742, ob-0000000889, ob-0000000956, … +1 more)
- [FACT] Obstacle on action acce5f5000051_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 26 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000598)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5384615384615384): “resource_limit” (basis: ob-0000000598)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.11538461538461539): “unknown” (basis: ob-0000000598)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “invalid_arguments” (basis: ob-0000000598)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “stale_observation” (basis: ob-0000000598)
- [FACT] Obstacle on action acce5f5000053_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 2 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000742)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5555555555555556): “resource_limit” (basis: ob-0000000742)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.1111111111111111): “unknown” (basis: ob-0000000742)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “invalid_arguments” (basis: ob-0000000742)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “stale_observation” (basis: ob-0000000742)
- [FACT] Obstacle on action acce5f5000055_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 83 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000889)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5714285714285714): “resource_limit” (basis: ob-0000000889)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.10714285714285714): “unknown” (basis: ob-0000000889)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03571428571428571): “invalid_arguments” (basis: ob-0000000889)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03571428571428571): “stale_observation” (basis: ob-0000000889)
- [FACT] Obstacle on action acce5f5000056_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 72 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000956)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5862068965517241): “resource_limit” (basis: ob-0000000956)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.10344827586206896): “unknown” (basis: ob-0000000956)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.034482758620689655): “invalid_arguments” (basis: ob-0000000956)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.034482758620689655): “stale_observation” (basis: ob-0000000956)
- [FACT] Obstacle on action acce5f5000057_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 64 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001023)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.6): “resource_limit” (basis: ob-0000001023)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.1): “unknown” (basis: ob-0000001023)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03333333333333333): “invalid_arguments” (basis: ob-0000001023)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03333333333333333): “stale_observation” (basis: ob-0000001023)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 4 registered prediction(s) have been resolved; mean absolute error 2.52; 25% within one and 100% within two predictive standard deviations (n=4) (records: pred-0000000085, pred-0000000174, pred-0000000178, pred-0000000757)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.run 5/8, workshop.ledger 3/8 (total-variation distance 0.14) (records: dec-0000000067, dec-0000000519, dec-0000000589, dec-0000001091)
- [FACT] After 3 obstacle(s) the next chosen action used a different operation (records: ob-0000000385, ob-0000000598, ob-0000001023)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/16, heads 8/16 (records: lu-0000000161, lu-0000000241, lu-0000000242, lu-0000000243, lu-0000000317, lu-0000000384, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.030247377394958187}, weight change {}, losses {'surprise': 0.5582410551953675} (records: lu-0000001116)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 8/15, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 5/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000162, mu-0000000244, mu-0000000318, mu-0000000386, mu-0000000462, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001117)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 4, learning updates 24, meta updates 15, obstacles 7 (records: run directory)
