# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-2-2-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 38 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001201)
- [FACT] Latest independently verified result: status pending, value 1 against target 38, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001196)
- [FACT] Resources used: duration_s 453.258 of 2.592e+06; money 0 (no limit set); compute_s 146.965 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 9/15, workshop.run 5/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001176)
- [FACT] operation “workshop.ledger” chosen 9 time(s) (records: dec-0000000066, dec-0000000153, dec-0000000241, dec-0000000721, dec-0000000864, dec-0000000944, … +3 more)
- [FACT] operation “workshop.run” chosen 5 time(s) (records: dec-0000000327, dec-0000000485, dec-0000000565, dec-0000000643, dec-0000000798)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000407)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.ledger 9/14, workshop.run 4/14, workshop.inspect 1/14 (records: ev-0000000069, ev-0000000156, ev-0000000244, ev-0000000330, ev-0000000410, ev-0000000488, … +8 more)
- [FACT] 3 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000085, ev-0000000171, ev-0000000261)
- [FACT] 5 delayed outcome(s) matured for “workshop.run” actions: total 1, mean 0.2, range 0–1 (0 measured by the verifier) (records: ev-0000000347, ev-0000000349, ev-0000000506, ev-0000000585, ev-0000000663)

## 4. What failed
- [FACT] 1 action(s) did not complete: denied/resource_limit 1/1 (records: ev-0000000800)
- [FACT] 1 obstacle record(s): resource 1/1 (records: ob-0000000873)
- [FACT] Obstacle on action aa9ca0c000039_681c3f9a62b63b90: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 69 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000873)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.375): “resource_limit” (basis: ob-0000000873)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “invalid_arguments” (basis: ob-0000000873)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “stale_observation” (basis: ob-0000000873)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “visual_grounding” (basis: ob-0000000873)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 0.755; 88% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000086, pred-0000000172, pred-0000000262, pred-0000000348, pred-0000000350, pred-0000000507, … +2 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.ledger 6/8, workshop.run 2/8 (total-variation distance 0.32) (records: dec-0000000066, dec-0000000565, dec-0000000643, dec-0000001176)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.32 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000565, dec-0000000643, dec-0000001176)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000873)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/17, heads 8/17, semantic_adapters 1/17 (records: lu-0000000159, lu-0000000160, lu-0000000161, lu-0000000247, lu-0000000333, lu-0000000413, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.005512945363472105}, weight change {}, losses {'surprise': 0.21770472089780052} (records: lu-0000001199)
- [FACT] Mean absolute error of resolved predictions: 0.984 over the earlier half, 0.526 over the later half (records: pred-0000000086, pred-0000000172, pred-0000000262, pred-0000000350, pred-0000000507, pred-0000000586)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000159, lu-0000000160, lu-0000000161, lu-0000000247, pred-0000000350, pred-0000000507)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 6/14, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 4/14, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000162, mu-0000000248, mu-0000000334, mu-0000000415, mu-0000000493, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001200)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 8, learning updates 25, meta updates 15, obstacles 1 (records: run directory)
