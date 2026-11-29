# CAM Live research journal — run obj05

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-1-1-5` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 76 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001165)
- [FACT] Latest independently verified result: status pending, value 6 against target 76, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001159)
- [FACT] Resources used: duration_s 481.405 of 2.592e+06; money 0 (no limit set); compute_s 174.952 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 8/15, workshop.ledger 5/15, workshop.inspect 2/15 (records: dec-0000000067, dec-0000001137)
- [FACT] operation “workshop.run” chosen 8 time(s) (records: dec-0000000156, dec-0000000313, dec-0000000378, dec-0000000446, dec-0000000671, dec-0000000751, … +2 more)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000067, dec-0000000513, dec-0000000593, dec-0000000815, dec-0000001060)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000237, dec-0000000894)
- [FACT] 1 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000001004)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: workshop.ledger 5/11, workshop.run 4/11, workshop.inspect 2/11 (records: ev-0000000070, ev-0000000159, ev-0000000240, ev-0000000517, ev-0000000596, ev-0000000674, … +5 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000086)
- [FACT] 5 delayed outcome(s) matured for “workshop.run” actions: total 10, mean 2, range 0–4 (0 measured by the verifier) (records: ev-0000000170, ev-0000000178, ev-0000000692, ev-0000000999, ev-0000001157)

## 4. What failed
- [FACT] 4 action(s) did not complete: denied/resource_limit 4/4 (records: ev-0000000315, ev-0000000381, ev-0000000449, ev-0000000753)
- [FACT] 4 obstacle record(s): resource 4/4 (records: ob-0000000387, ob-0000000454, ob-0000000522, ob-0000000824)
- [FACT] Obstacle on action a44f987000078_55669b1f184ce9f7: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 51 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000387)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5833333333333334): “resource_limit” (basis: ob-0000000387)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “invalid_arguments” (basis: ob-0000000387)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “stale_observation” (basis: ob-0000000387)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “visual_grounding” (basis: ob-0000000387)
- [FACT] Obstacle on action a44f987000079_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 41 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000454)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.6): “resource_limit” (basis: ob-0000000454)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “invalid_arguments” (basis: ob-0000000454)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “stale_observation” (basis: ob-0000000454)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “visual_grounding” (basis: ob-0000000454)
- [FACT] Obstacle on action a44f987000080_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 31 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000522)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.6153846153846154): “resource_limit” (basis: ob-0000000522)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “invalid_arguments” (basis: ob-0000000522)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “stale_observation” (basis: ob-0000000522)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “visual_grounding” (basis: ob-0000000522)
- [FACT] Obstacle on action a44f987000084_8ef8f995b822b289: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 79 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000824)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.6296296296296297): “resource_limit” (basis: ob-0000000824)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “invalid_arguments” (basis: ob-0000000824)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “stale_observation” (basis: ob-0000000824)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “visual_grounding” (basis: ob-0000000824)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 6 registered prediction(s) have been resolved; mean absolute error 2.06; 67% within one and 100% within two predictive standard deviations (n=6) (records: pred-0000000087, pred-0000000171, pred-0000000179, pred-0000000693, pred-0000001000, pred-0000001158)
- [FACT] 1 experiment(s) have no assessment by the learner yet (records: exp-0000001004)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.run 4/8, workshop.ledger 3/8, workshop.inspect 1/8 (total-variation distance 0.09) (records: dec-0000000067, dec-0000000513, dec-0000000593, dec-0000001137)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000522, ob-0000000824)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/16, heads 8/16 (records: lu-0000000074, lu-0000000075, lu-0000000162, lu-0000000243, lu-0000000318, lu-0000000319, … +17 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.10662313389501599}, weight change {}, losses {'surprise': 1.0899252890833666} (records: lu-0000001162)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 16 skipped (insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 5/16, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 4/16, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/16, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 2/16, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 2/16, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 1/16); latest bootstrap mix 1.0 (records: mu-0000000076, mu-0000000163, mu-0000000244, mu-0000000321, mu-0000000389, mu-0000000455, … +10 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001164)
- [FACT] Record counts — decisions 15, experiments 1, resolved predictions 6, learning updates 24, meta updates 16, obstacles 4 (records: run directory)
