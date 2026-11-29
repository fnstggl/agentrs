# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001194)
- [FACT] Latest independently verified result: status pending, value 11 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001189)
- [FACT] Resources used: duration_s 378.332 of 2.592e+06; money 0 (no limit set); compute_s 132.007 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 9/15, workshop.run 5/15, workshop.inspect 1/15 (records: dec-0000000067, dec-0000001167)
- [FACT] operation “workshop.ledger” chosen 9 time(s) (records: dec-0000000067, dec-0000000157, dec-0000000409, dec-0000000488, dec-0000000777, dec-0000000856, … +3 more)
- [FACT] operation “workshop.run” chosen 5 time(s) (records: dec-0000000243, dec-0000000565, dec-0000000628, dec-0000000711, dec-0000001088)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000333)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000004, exp-0000000277)

## 3. What succeeded
- [FACT] 13 executed action(s) finished with status ok: workshop.ledger 9/13, workshop.run 3/13, workshop.inspect 1/13 (records: ev-0000000070, ev-0000000160, ev-0000000246, ev-0000000336, ev-0000000412, ev-0000000491, … +7 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000089, ev-0000000177)
- [FACT] 4 delayed outcome(s) matured for “workshop.run” actions: total 13, mean 3.25, range 2–7 (0 measured by the verifier) (records: ev-0000000260, ev-0000000272, ev-0000000652, ev-0000001108)

## 4. What failed
- [FACT] 2 action(s) did not complete: denied/resource_limit 2/2 (records: ev-0000000567, ev-0000000713)
- [FACT] 2 obstacle record(s): resource 2/2 (records: ob-0000000638, ob-0000000786)
- [FACT] Obstacle on action acce5f5000021_ceaa83e93374d1c5: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 33 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000638)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3125): “resource_limit” (basis: ob-0000000638)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.125): “unknown” (basis: ob-0000000638)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “invalid_arguments” (basis: ob-0000000638)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “stale_observation” (basis: ob-0000000638)
- [FACT] Obstacle on action acce5f5000023_9334f7d3c96b2276: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 81 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000786)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.35294117647058826): “resource_limit” (basis: ob-0000000786)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.11764705882352941): “unknown” (basis: ob-0000000786)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “invalid_arguments” (basis: ob-0000000786)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “stale_observation” (basis: ob-0000000786)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 6 registered prediction(s) have been resolved; mean absolute error 1.55; 83% within one and 100% within two predictive standard deviations (n=6) (records: pred-0000000090, pred-0000000178, pred-0000000261, pred-0000000273, pred-0000000653, pred-0000001109)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000004, exp-0000000277)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 4/7, workshop.run 2/7, workshop.inspect 1/7; second half: workshop.ledger 5/8, workshop.run 3/8 (total-variation distance 0.14) (records: dec-0000000067, dec-0000000565, dec-0000000628, dec-0000001167)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000786)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000074, lu-0000000163, lu-0000000249, lu-0000000339, lu-0000000340, lu-0000000415, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.00699730643327718}, weight change {}, losses {'surprise': 0.20129030206456333} (records: lu-0000001192)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 6/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 4/15, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000164, mu-0000000250, mu-0000000341, mu-0000000417, mu-0000000495, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001193)
- [FACT] Record counts — decisions 15, experiments 2, resolved predictions 6, learning updates 25, meta updates 15, obstacles 2 (records: run directory)
