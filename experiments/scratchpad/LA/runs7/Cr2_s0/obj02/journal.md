# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001128)
- [FACT] Latest independently verified result: status pending, value 18 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001122)
- [FACT] Resources used: duration_s 477.215 of 2.592e+06; money 0 (no limit set); compute_s 145.875 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 12/15, workshop.ledger 2/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001112)
- [FACT] operation “workshop.run” chosen 12 time(s) (records: dec-0000000066, dec-0000000148, dec-0000000228, dec-0000000532, dec-0000000619, dec-0000000683, … +6 more)
- [FACT] operation “workshop.ledger” chosen 2 time(s) (records: dec-0000000299, dec-0000000455)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000380)

## 3. What succeeded
- [FACT] 8 executed action(s) finished with status ok: workshop.run 5/8, workshop.ledger 2/8, workshop.inspect 1/8 (records: ev-0000000069, ev-0000000151, ev-0000000303, ev-0000000383, ev-0000000458, ev-0000000535, … +2 more)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 23, mean 3.29, range 0–5 (0 measured by the verifier) (records: ev-0000000088, ev-0000000090, ev-0000000169, ev-0000000546, ev-0000000560, ev-0000000706, … +1 more)

## 4. What failed
- [FACT] 7 action(s) did not complete: denied/resource_limit 6/7, failed/unknown 1/7 (records: ev-0000000232, ev-0000000621, ev-0000000846, ev-0000000910, ev-0000000978, ev-0000001046, … +1 more)
- [FACT] 7 obstacle record(s): resource 6/7, informational 1/7 (records: ob-0000000309, ob-0000000692, ob-0000000917, ob-0000000983, ob-0000001052, ob-0000001120, … +1 more)
- [FACT] Obstacle on action acce5f5000040_1a615f20a2d56652: “workshop.run: resource: rate limit: station S5 accepts one run per 150 s; retry in 16 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000917)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.56): “resource_limit” (basis: ob-0000000917)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08): “unknown” (basis: ob-0000000917)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “invalid_arguments” (basis: ob-0000000917)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “stale_observation” (basis: ob-0000000917)
- [FACT] Obstacle on action acce5f5000041_5687601747230d6a: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 75 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000983)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5769230769230769): “resource_limit” (basis: ob-0000000983)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “unknown” (basis: ob-0000000983)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “invalid_arguments” (basis: ob-0000000983)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.038461538461538464): “stale_observation” (basis: ob-0000000983)
- [FACT] Obstacle on action acce5f5000042_5687601747230d6a: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 51 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000001052)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5925925925925926): “resource_limit” (basis: ob-0000001052)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07407407407407407): “unknown” (basis: ob-0000001052)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “invalid_arguments” (basis: ob-0000001052)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “stale_observation” (basis: ob-0000001052)
- [FACT] Obstacle on action acce5f5000043_5687601747230d6a: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 43 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000001120)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.6071428571428571): “resource_limit” (basis: ob-0000001120)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “unknown” (basis: ob-0000001120)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03571428571428571): “invalid_arguments” (basis: ob-0000001120)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03571428571428571): “stale_observation” (basis: ob-0000001120)
- [FACT] Obstacle on action acce5f5000044_5687601747230d6a: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 35 s” (records: ob-0000001126)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.6206896551724138): “resource_limit” (basis: ob-0000001126)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06896551724137931): “unknown” (basis: ob-0000001126)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.034482758620689655): “invalid_arguments” (basis: ob-0000001126)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.034482758620689655): “stale_observation” (basis: ob-0000001126)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 3.16; 43% within one and 100% within two predictive standard deviations (n=7) (records: pred-0000000089, pred-0000000091, pred-0000000170, pred-0000000547, pred-0000000561, pred-0000000707, … +1 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000001126)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.run 8/8 (total-variation distance 0.43) (records: dec-0000000066, dec-0000000532, dec-0000000619, dec-0000001112)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.43 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000532, dec-0000000619, dec-0000001112)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000309)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/17, heads 8/17, semantic_adapters 1/17 (records: lu-0000000073, lu-0000000154, lu-0000000155, lu-0000000235, lu-0000000307, lu-0000000308, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.0382744867075138}, weight change {}, losses {'surprise': 0.5881282938861396} (records: lu-0000001125)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 5/14, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 5/14, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000156, mu-0000000236, mu-0000000310, mu-0000000387, mu-0000000463, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001127)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 7, learning updates 25, meta updates 15, obstacles 7 (records: run directory)
