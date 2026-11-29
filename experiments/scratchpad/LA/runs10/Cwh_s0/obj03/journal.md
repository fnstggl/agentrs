# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001180)
- [FACT] Latest independently verified result: status pending, value 30 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001175)
- [FACT] Resources used: duration_s 594.128 of 2.592e+06; money 0 (no limit set); compute_s 152.702 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 8/15, workshop.ledger 4/15, workshop.inspect 3/15 (records: dec-0000000066, dec-0000001153)
- [FACT] operation “workshop.run” chosen 8 time(s) (records: dec-0000000239, dec-0000000320, dec-0000000398, dec-0000000553, dec-0000000633, dec-0000000713, … +2 more)
- [FACT] operation “workshop.ledger” chosen 4 time(s) (records: dec-0000000152, dec-0000000842, dec-0000001077, dec-0000001153)
- [FACT] operation “workshop.inspect” chosen 3 time(s) (records: dec-0000000066, dec-0000000478, dec-0000001001)

## 3. What succeeded
- [FACT] 13 executed action(s) finished with status ok: workshop.run 6/13, workshop.ledger 4/13, workshop.inspect 3/13 (records: ev-0000000069, ev-0000000155, ev-0000000242, ev-0000000323, ev-0000000401, ev-0000000481, … +7 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000087)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000167)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 35, mean 5, range 0–13 (0 measured by the verifier) (records: ev-0000000254, ev-0000000262, ev-0000000340, ev-0000000419, ev-0000000574, ev-0000000654, … +1 more)

## 4. What failed
- [FACT] 2 action(s) did not complete: denied/resource_limit 2/2 (records: ev-0000000715, ev-0000000779)
- [FACT] 2 obstacle record(s): resource 2/2 (records: ob-0000000784, ob-0000000853)
- [FACT] Obstacle on action acce5f5000053_ccdf940f8689a043: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 10 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000784)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.47619047619047616): “resource_limit” (basis: ob-0000000784)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.09523809523809523): “unknown” (basis: ob-0000000784)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “invalid_arguments” (basis: ob-0000000784)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “stale_observation” (basis: ob-0000000784)
- [FACT] Obstacle on action acce5f5000054_ccdf940f8689a043: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 1 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000853)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5): “resource_limit” (basis: ob-0000000853)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.09090909090909091): “unknown” (basis: ob-0000000853)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “invalid_arguments” (basis: ob-0000000853)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “stale_observation” (basis: ob-0000000853)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 3.22; 56% within one and 67% within two predictive standard deviations (n=9) (records: pred-0000000088, pred-0000000168, pred-0000000255, pred-0000000263, pred-0000000341, pred-0000000420, … +3 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.inspect 2/7, workshop.ledger 1/7; second half: workshop.run 4/8, workshop.ledger 3/8, workshop.inspect 1/8 (total-variation distance 0.23) (records: dec-0000000066, dec-0000000553, dec-0000000633, dec-0000001153)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000853)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 9/18, heads 9/18 (records: lu-0000000158, lu-0000000159, lu-0000000245, lu-0000000246, lu-0000000326, lu-0000000404, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.006085037741493885}, weight change {}, losses {'surprise': 0.22938435899756066} (records: lu-0000001178)
- [FACT] Mean absolute error of resolved predictions: 2.59 over the earlier half, 3.72 over the later half (records: pred-0000000088, pred-0000000168, pred-0000000255, pred-0000000341, pred-0000000420, pred-0000000575)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000160, mu-0000000247, mu-0000000327, mu-0000000406, mu-0000000485, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001179)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 9, learning updates 25, meta updates 15, obstacles 2 (records: run directory)
