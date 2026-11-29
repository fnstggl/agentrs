# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-1-1-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 76 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001129)
- [FACT] Latest independently verified result: status pending, value 17 against target 76, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001124)
- [FACT] Resources used: duration_s 542.523 of 2.592e+06; money 0 (no limit set); compute_s 96.3242 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 7/15, workshop.ledger 5/15, workshop.inspect 3/15 (records: dec-0000000037, dec-0000001101)
- [FACT] operation “workshop.run” chosen 7 time(s) (records: dec-0000000104, dec-0000000255, dec-0000000337, dec-0000000492, dec-0000000572, dec-0000000959, … +1 more)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000415, dec-0000000728, dec-0000000806, dec-0000000882, dec-0000001101)
- [FACT] operation “workshop.inspect” chosen 3 time(s) (records: dec-0000000037, dec-0000000179, dec-0000000652)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.run 6/14, workshop.ledger 5/14, workshop.inspect 3/14 (records: ev-0000000040, ev-0000000107, ev-0000000182, ev-0000000258, ev-0000000340, ev-0000000418, … +8 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000051)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 25, mean 3.57, range 0–8 (0 measured by the verifier) (records: ev-0000000122, ev-0000000124, ev-0000000277, ev-0000000357, ev-0000000513, ev-0000000593, … +1 more)

## 4. What failed
- [FACT] 1 action(s) did not complete: denied/resource_limit 1/1 (records: ev-0000001039)
- [FACT] 1 obstacle record(s): resource 1/1 (records: ob-0000001110)
- [FACT] Obstacle on action a44f987000013_5687601747230d6a: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 84 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001110)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “resource_limit” (basis: ob-0000001110)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000001110)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000001110)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000001110)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 2.55; 71% within one and 86% within two predictive standard deviations (n=7) (records: pred-0000000052, pred-0000000123, pred-0000000278, pred-0000000358, pred-0000000514, pred-0000000594, … +1 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.inspect 2/7, workshop.ledger 1/7; second half: workshop.ledger 4/8, workshop.run 3/8, workshop.inspect 1/8 (total-variation distance 0.36) (records: dec-0000000037, dec-0000000492, dec-0000000572, dec-0000001101)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.36 ≥ 0.25); the records do not say why (basis: dec-0000000037, dec-0000000492, dec-0000000572, dec-0000001101)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000001110)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 22 of 22 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000110, lu-0000000185, lu-0000000261, lu-0000000262, lu-0000000263, lu-0000000343, … +16 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.00874884125419275}, weight change {}, losses {'surprise': 0.23350413445728474} (records: lu-0000001127)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 5/15, no_policy_update_recorded 3/15, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000043, mu-0000000111, mu-0000000186, mu-0000000264, mu-0000000344, mu-0000000422, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001128)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 7, learning updates 22, meta updates 15, obstacles 1 (records: run directory)
