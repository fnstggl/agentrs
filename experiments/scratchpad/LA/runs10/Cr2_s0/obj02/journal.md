# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001186)
- [FACT] Latest independently verified result: status pending, value 20 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001181)
- [FACT] Resources used: duration_s 592.716 of 2.592e+06; money 0 (no limit set); compute_s 166.256 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 8/15, workshop.ledger 5/15, workshop.inspect 2/15 (records: dec-0000000066, dec-0000001161)
- [FACT] operation “workshop.run” chosen 8 time(s) (records: dec-0000000242, dec-0000000323, dec-0000000401, dec-0000000479, dec-0000000637, dec-0000000715, … +2 more)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000066, dec-0000000155, dec-0000001007, dec-0000001084, dec-0000001161)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000561, dec-0000000926)

## 3. What succeeded
- [FACT] 13 executed action(s) finished with status ok: workshop.run 6/13, workshop.ledger 5/13, workshop.inspect 2/13 (records: ev-0000000069, ev-0000000158, ev-0000000245, ev-0000000326, ev-0000000404, ev-0000000482, … +7 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000083, ev-0000000174)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 25, mean 3.57, range 0–7 (0 measured by the verifier) (records: ev-0000000259, ev-0000000265, ev-0000000343, ev-0000000421, ev-0000000501, ev-0000000657, … +1 more)

## 4. What failed
- [FACT] 2 action(s) did not complete: denied/resource_limit 2/2 (records: ev-0000000796, ev-0000000864)
- [FACT] 2 obstacle record(s): resource 2/2 (records: ob-0000000869, ob-0000000937)
- [FACT] Obstacle on action acce5f5000039_ccdf940f8689a043: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 80 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000869)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4444444444444444): “resource_limit” (basis: ob-0000000869)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “invalid_arguments” (basis: ob-0000000869)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “stale_observation” (basis: ob-0000000869)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “visual_grounding” (basis: ob-0000000869)
- [FACT] Obstacle on action acce5f5000040_ccdf940f8689a043: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 71 s”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000937)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.47368421052631576): “resource_limit” (basis: ob-0000000937)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “invalid_arguments” (basis: ob-0000000937)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “stale_observation” (basis: ob-0000000937)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “visual_grounding” (basis: ob-0000000937)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 2.33; 78% within one and 78% within two predictive standard deviations (n=9) (records: pred-0000000084, pred-0000000175, pred-0000000260, pred-0000000266, pred-0000000344, pred-0000000422, … +3 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.run 4/8, workshop.ledger 3/8, workshop.inspect 1/8 (total-variation distance 0.09) (records: dec-0000000066, dec-0000000561, dec-0000000637, dec-0000001161)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000937)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000161, lu-0000000162, lu-0000000248, lu-0000000249, lu-0000000329, lu-0000000407, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.011135233762866063}, weight change {}, losses {'surprise': 0.26249689725200653} (records: lu-0000001184)
- [FACT] Mean absolute error of resolved predictions: 2.64 over the earlier half, 2.08 over the later half (records: pred-0000000084, pred-0000000175, pred-0000000260, pred-0000000344, pred-0000000422, pred-0000000502)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000161, lu-0000000162, lu-0000000248, lu-0000000249, pred-0000000344, pred-0000000422)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 6/14, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000163, mu-0000000250, mu-0000000330, mu-0000000408, mu-0000000488, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001185)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 9, learning updates 25, meta updates 15, obstacles 2 (records: run directory)
