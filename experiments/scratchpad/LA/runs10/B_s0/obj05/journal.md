# CAM Live research journal — run obj05

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-5` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001169)
- [FACT] Latest independently verified result: status pending, value 3 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001164)
- [FACT] Resources used: duration_s 328.2 of 2.592e+06; money 0 (no limit set); compute_s 181.799 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 9/15, workshop.run 4/15, workshop.inspect 2/15 (records: dec-0000000067, dec-0000001143)
- [FACT] operation “workshop.ledger” chosen 9 time(s) (records: dec-0000000067, dec-0000000155, dec-0000000607, dec-0000000685, dec-0000000761, dec-0000000837, … +3 more)
- [FACT] operation “workshop.run” chosen 4 time(s) (records: dec-0000000325, dec-0000000406, dec-0000000471, dec-0000000538)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000240, dec-0000000991)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000004, exp-0000000483)

## 3. What succeeded
- [FACT] 12 executed action(s) finished with status ok: workshop.ledger 9/12, workshop.inspect 2/12, workshop.run 1/12 (records: ev-0000000070, ev-0000000158, ev-0000000243, ev-0000000328, ev-0000000611, ev-0000000688, … +6 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000258)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000087, ev-0000000173)
- [FACT] 2 delayed outcome(s) matured for “workshop.run” actions: total 6, mean 3, range 3–3 (0 measured by the verifier) (records: ev-0000000340, ev-0000000348)

## 4. What failed
- [FACT] 3 action(s) did not complete: denied/resource_limit 3/3 (records: ev-0000000408, ev-0000000474, ev-0000000541)
- [FACT] 3 obstacle record(s): resource 3/3 (records: ob-0000000479, ob-0000000547, ob-0000000616)
- [FACT] Obstacle on action acce5f5000079_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 79 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000479)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.44): “resource_limit” (basis: ob-0000000479)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2): “unknown” (basis: ob-0000000479)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “invalid_arguments” (basis: ob-0000000479)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “stale_observation” (basis: ob-0000000479)
- [FACT] Obstacle on action acce5f5000080_2ef930d55b8ca51c: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 69 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000547)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.46153846153846156): “resource_limit” (basis: ob-0000000547)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.19230769230769232): “unknown” (basis: ob-0000000547)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “invalid_arguments” (basis: ob-0000000547)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “stale_observation” (basis: ob-0000000547)
- [FACT] Obstacle on action acce5f5000081_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 59 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000616)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.48148148148148145): “resource_limit” (basis: ob-0000000616)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.18518518518518517): “unknown” (basis: ob-0000000616)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “invalid_arguments” (basis: ob-0000000616)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “stale_observation” (basis: ob-0000000616)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 5 registered prediction(s) have been resolved; mean absolute error 1.04; 100% within one and 100% within two predictive standard deviations (n=5) (records: pred-0000000088, pred-0000000174, pred-0000000259, pred-0000000341, pred-0000000349)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000004, exp-0000000483)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 7/8, workshop.inspect 1/8 (total-variation distance 0.59) (records: dec-0000000067, dec-0000000538, dec-0000000607, dec-0000001143)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.59 ≥ 0.25); the records do not say why (basis: dec-0000000067, dec-0000000538, dec-0000000607, dec-0000001143)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000616)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000074, lu-0000000161, lu-0000000246, lu-0000000331, lu-0000000332, lu-0000000411, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.00696560494381835}, weight change {}, losses {'surprise': 0.24749911434244706} (records: lu-0000001167)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 11/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 4/15); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000162, mu-0000000247, mu-0000000333, mu-0000000414, mu-0000000480, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001168)
- [FACT] Record counts — decisions 15, experiments 2, resolved predictions 5, learning updates 25, meta updates 15, obstacles 3 (records: run directory)
