# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-2-2-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 38 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001186)
- [FACT] Latest independently verified result: status pending, value 1 against target 38, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001181)
- [FACT] Resources used: duration_s 375.792 of 2.592e+06; money 0 (no limit set); compute_s 129.477 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 9/15, workshop.run 5/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001161)
- [FACT] operation “workshop.ledger” chosen 9 time(s) (records: dec-0000000066, dec-0000000155, dec-0000000400, dec-0000000771, dec-0000000850, dec-0000000928, … +3 more)
- [FACT] operation “workshop.run” chosen 5 time(s) (records: dec-0000000242, dec-0000000477, dec-0000000557, dec-0000000637, dec-0000000701)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000324)

## 3. What succeeded
- [FACT] 13 executed action(s) finished with status ok: workshop.ledger 9/13, workshop.run 3/13, workshop.inspect 1/13 (records: ev-0000000069, ev-0000000158, ev-0000000245, ev-0000000327, ev-0000000403, ev-0000000480, … +7 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000082, ev-0000000175)
- [FACT] 4 delayed outcome(s) matured for “workshop.run” actions: total 1, mean 0.25, range 0–1 (0 measured by the verifier) (records: ev-0000000259, ev-0000000265, ev-0000000498, ev-0000000577)

## 4. What failed
- [FACT] 2 action(s) did not complete: denied/resource_limit 2/2 (records: ev-0000000639, ev-0000000704)
- [FACT] 2 obstacle record(s): resource 2/2 (records: ob-0000000711, ob-0000000780)
- [FACT] Obstacle on action aa9ca0c000022_8c5d970814bce810: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 15 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000711)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2857142857142857): “resource_limit” (basis: ob-0000000711)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “invalid_arguments” (basis: ob-0000000711)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000000711)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “visual_grounding” (basis: ob-0000000711)
- [FACT] Obstacle on action aa9ca0c000023_8c5d970814bce810: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 8 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000780)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3333333333333333): “resource_limit” (basis: ob-0000000780)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “invalid_arguments” (basis: ob-0000000780)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “stale_observation” (basis: ob-0000000780)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “visual_grounding” (basis: ob-0000000780)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 6 registered prediction(s) have been resolved; mean absolute error 0.879; 100% within one and 100% within two predictive standard deviations (n=6) (records: pred-0000000083, pred-0000000176, pred-0000000260, pred-0000000266, pred-0000000499, pred-0000000578)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.ledger 6/8, workshop.run 2/8 (total-variation distance 0.32) (records: dec-0000000066, dec-0000000557, dec-0000000637, dec-0000001161)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.32 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000557, dec-0000000637, dec-0000001161)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000780)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/16, experiential 8/16 (records: lu-0000000073, lu-0000000161, lu-0000000248, lu-0000000249, lu-0000000330, lu-0000000406, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.006906314804271903}, weight change {}, losses {'surprise': 0.2678955126288139} (records: lu-0000001184)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 7/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000162, mu-0000000250, mu-0000000331, mu-0000000408, mu-0000000485, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001185)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 6, learning updates 25, meta updates 15, obstacles 2 (records: run directory)
