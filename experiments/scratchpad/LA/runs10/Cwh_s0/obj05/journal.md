# CAM Live research journal — run obj05

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-5` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001137)
- [FACT] Latest independently verified result: status pending, value 30 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001131)
- [FACT] Resources used: duration_s 583.162 of 2.592e+06; money 0 (no limit set); compute_s 181.752 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 10/15, workshop.ledger 4/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001121)
- [FACT] operation “workshop.run” chosen 10 time(s) (records: dec-0000000066, dec-0000000147, dec-0000000227, dec-0000000305, dec-0000000535, dec-0000000614, … +4 more)
- [FACT] operation “workshop.ledger” chosen 4 time(s) (records: dec-0000000383, dec-0000000676, dec-0000000757, dec-0000000834)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000459)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: workshop.run 6/11, workshop.ledger 4/11, workshop.inspect 1/11 (records: ev-0000000069, ev-0000000150, ev-0000000230, ev-0000000308, ev-0000000386, ev-0000000462, … +5 more)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 37, mean 5.29, range 0–12 (0 measured by the verifier) (records: ev-0000000088, ev-0000000090, ev-0000000167, ev-0000000248, ev-0000000325, ev-0000000555, … +1 more)

## 4. What failed
- [FACT] 4 action(s) did not complete: denied/resource_limit 4/4 (records: ev-0000000616, ev-0000000990, ev-0000001057, ev-0000001124)
- [FACT] 4 obstacle record(s): resource 4/4 (records: ob-0000000686, ob-0000001064, ob-0000001129, ob-0000001135)
- [FACT] Obstacle on action acce5f5000082_ccdf940f8689a043: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 81 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000686)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.56): “resource_limit” (basis: ob-0000000686)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08): “unknown” (basis: ob-0000000686)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “invalid_arguments” (basis: ob-0000000686)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “stale_observation” (basis: ob-0000000686)
- [FACT] Obstacle on action acce5f5000087_ea4ab185bf342e78: “workshop.run: resource: rate limit: station S5 accepts one run per 150 s; retry in 81 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000001064)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5769230769230769): “resource_limit” (basis: ob-0000001064)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “unknown” (basis: ob-0000001064)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “invalid_arguments” (basis: ob-0000001064)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “stale_observation” (basis: ob-0000001064)
- [FACT] Obstacle on action acce5f5000088_ea4ab185bf342e78: “workshop.run: resource: rate limit: station S5 accepts one run per 150 s; retry in 70 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000001129)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5925925925925926): “resource_limit” (basis: ob-0000001129)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07407407407407407): “unknown” (basis: ob-0000001129)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “invalid_arguments” (basis: ob-0000001129)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “stale_observation” (basis: ob-0000001129)
- [FACT] Obstacle on action acce5f5000089_ea4ab185bf342e78: “workshop.run: resource: rate limit: station S5 accepts one run per 150 s; retry in 39 s” (records: ob-0000001135)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.6071428571428571): “resource_limit” (basis: ob-0000001135)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “unknown” (basis: ob-0000001135)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03571428571428571): “invalid_arguments” (basis: ob-0000001135)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03571428571428571): “stale_observation” (basis: ob-0000001135)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 3.8; 43% within one and 100% within two predictive standard deviations (n=7) (records: pred-0000000089, pred-0000000091, pred-0000000168, pred-0000000249, pred-0000000326, pred-0000000556, … +1 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000001135)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.ledger 1/7, workshop.inspect 1/7; second half: workshop.run 5/8, workshop.ledger 3/8 (total-variation distance 0.23) (records: dec-0000000066, dec-0000000535, dec-0000000614, dec-0000001121)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000686)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000073, lu-0000000153, lu-0000000233, lu-0000000234, lu-0000000311, lu-0000000389, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.08938511817097636}, weight change {}, losses {'surprise': 1.341652456326602} (records: lu-0000001134)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 4/14, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 3/14, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000154, mu-0000000235, mu-0000000312, mu-0000000391, mu-0000000467, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001136)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 7, learning updates 25, meta updates 15, obstacles 4 (records: run directory)
