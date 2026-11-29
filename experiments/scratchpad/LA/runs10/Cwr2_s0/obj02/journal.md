# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001180)
- [FACT] Latest independently verified result: status pending, value 27 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001175)
- [FACT] Resources used: duration_s 691.892 of 2.592e+06; money 0 (no limit set); compute_s 150.608 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 9/15, workshop.ledger 4/15, workshop.inspect 2/15 (records: dec-0000000067, dec-0000001152)
- [FACT] operation “workshop.run” chosen 9 time(s) (records: dec-0000000067, dec-0000000228, dec-0000000306, dec-0000000612, dec-0000000690, dec-0000000770, … +3 more)
- [FACT] operation “workshop.ledger” chosen 4 time(s) (records: dec-0000000148, dec-0000000384, dec-0000000536, dec-0000000929)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000459, dec-0000001152)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.run 8/14, workshop.ledger 4/14, workshop.inspect 2/14 (records: ev-0000000070, ev-0000000151, ev-0000000231, ev-0000000309, ev-0000000387, ev-0000000462, … +8 more)
- [FACT] 9 delayed outcome(s) matured for “workshop.run” actions: total 34, mean 3.78, range 0–7 (0 measured by the verifier) (records: ev-0000000082, ev-0000000090, ev-0000000248, ev-0000000326, ev-0000000632, ev-0000000710, … +3 more)

## 4. What failed
- [FACT] 1 action(s) did not complete: denied/resource_limit 1/1 (records: ev-0000001089)
- [FACT] 1 obstacle record(s): resource 1/1 (records: ob-0000001161)
- [FACT] Obstacle on action acce5f5000043_66e69602f289a9a0: “workshop.run: resource: rate limit: station S5 accepts one run per 150 s; retry in 65 s”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000001161)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4117647058823529): “resource_limit” (basis: ob-0000001161)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “invalid_arguments” (basis: ob-0000001161)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “stale_observation” (basis: ob-0000001161)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “visual_grounding” (basis: ob-0000001161)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 4; 44% within one and 78% within two predictive standard deviations (n=9) (records: pred-0000000083, pred-0000000091, pred-0000000249, pred-0000000327, pred-0000000633, pred-0000000711, … +3 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 3/7, workshop.ledger 3/7, workshop.inspect 1/7; second half: workshop.run 6/8, workshop.ledger 1/8, workshop.inspect 1/8 (total-variation distance 0.32) (records: dec-0000000067, dec-0000000536, dec-0000000612, dec-0000001152)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.32 ≥ 0.25); the records do not say why (basis: dec-0000000067, dec-0000000536, dec-0000000612, dec-0000001152)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000001161)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/17, heads 8/17, semantic_adapters 1/17 (records: lu-0000000154, lu-0000000155, lu-0000000156, lu-0000000234, lu-0000000312, lu-0000000390, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.0046113930457338595}, weight change {}, losses {'surprise': 0.1901551255639828} (records: lu-0000001178)
- [FACT] Mean absolute error of resolved predictions: 3.84 over the earlier half, 4.13 over the later half (records: pred-0000000083, pred-0000000091, pred-0000000249, pred-0000000633, pred-0000000711, pred-0000000793)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 3/14, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000157, mu-0000000235, mu-0000000313, mu-0000000391, mu-0000000468, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001179)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 9, learning updates 25, meta updates 15, obstacles 1 (records: run directory)
