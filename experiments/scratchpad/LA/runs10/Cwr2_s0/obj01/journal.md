# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001181)
- [FACT] Latest independently verified result: status pending, value 31 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001176)
- [FACT] Resources used: duration_s 544.576 of 2.592e+06; money 0 (no limit set); compute_s 138.262 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 6/15, workshop.ledger 5/15, workshop.inspect 4/15 (records: dec-0000000066, dec-0000001156)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000155, dec-0000000235, dec-0000000313, dec-0000000777, dec-0000000934, dec-0000001078)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000066, dec-0000000390, dec-0000000621, dec-0000000698, dec-0000000857)
- [FACT] operation “workshop.inspect” chosen 4 time(s) (records: dec-0000000468, dec-0000000545, dec-0000000997, dec-0000001156)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.ledger 5/14, workshop.run 5/14, workshop.inspect 4/14 (records: ev-0000000069, ev-0000000158, ev-0000000238, ev-0000000316, ev-0000000393, ev-0000000471, … +8 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000086)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 35, mean 5.83, range 4–11 (0 measured by the verifier) (records: ev-0000000169, ev-0000000177, ev-0000000256, ev-0000000333, ev-0000000798, ev-0000001098)

## 4. What failed
- [FACT] 1 action(s) did not complete: denied/resource_limit 1/1 (records: ev-0000000936)
- [FACT] 1 obstacle record(s): resource 1/1 (records: ob-0000001009)
- [FACT] Obstacle on action acce5f5000026_ccdf940f8689a043: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 69 s”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000001009)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.375): “resource_limit” (basis: ob-0000001009)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “invalid_arguments” (basis: ob-0000001009)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “stale_observation” (basis: ob-0000001009)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “visual_grounding” (basis: ob-0000001009)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 2.72; 57% within one and 57% within two predictive standard deviations (n=7) (records: pred-0000000087, pred-0000000170, pred-0000000178, pred-0000000257, pred-0000000334, pred-0000000799, … +1 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 3/7, workshop.ledger 2/7, workshop.inspect 2/7; second half: workshop.ledger 3/8, workshop.run 3/8, workshop.inspect 2/8 (total-variation distance 0.09) (records: dec-0000000066, dec-0000000545, dec-0000000621, dec-0000001156)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000001009)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000073, lu-0000000161, lu-0000000241, lu-0000000242, lu-0000000319, lu-0000000396, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.0039322831729365765}, weight change {}, losses {'surprise': 0.17470938320329465} (records: lu-0000001179)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 6/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000162, mu-0000000243, mu-0000000320, mu-0000000398, mu-0000000476, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001180)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 7, learning updates 25, meta updates 15, obstacles 1 (records: run directory)
