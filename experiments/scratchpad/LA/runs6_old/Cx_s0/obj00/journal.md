# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001039)
- [FACT] Latest independently verified result: status pending, value 19 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001034)
- [FACT] Resources used: duration_s 454.515 of 2.592e+06; money 0 (no limit set); compute_s 93.4022 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: dec-0000000037, dec-0000001014)
- [FACT] operation “workshop.ledger” chosen 8 time(s) (records: dec-0000000095, dec-0000000228, dec-0000000296, dec-0000000362, dec-0000000427, dec-0000000493, … +2 more)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000037, dec-0000000159, dec-0000000635, dec-0000000790, dec-0000000856, dec-0000000936)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000561)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.ledger 8/14, workshop.run 5/14, workshop.inspect 1/14 (records: ev-0000000040, ev-0000000098, ev-0000000162, ev-0000000231, ev-0000000299, ev-0000000365, … +8 more)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 21, mean 3.5, range 0–11 (0 measured by the verifier) (records: ev-0000000052, ev-0000000054, ev-0000000177, ev-0000000655, ev-0000000879, ev-0000000956)

## 4. What failed
- [FACT] 1 action(s) did not complete: denied/resource_limit 1/1 (records: ev-0000000792)
- [FACT] 1 obstacle record(s): resource 1/1 (records: ob-0000000865)
- [FACT] Obstacle on action acce5f5000011_ceaa83e93374d1c5: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 73 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000865)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “resource_limit” (basis: ob-0000000865)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000865)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000865)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000865)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 5 registered prediction(s) have been resolved; mean absolute error 3; 60% within one and 80% within two predictive standard deviations (n=5) (records: pred-0000000053, pred-0000000178, pred-0000000656, pred-0000000880, pred-0000000957)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 5/7, workshop.run 2/7; second half: workshop.run 4/8, workshop.ledger 3/8, workshop.inspect 1/8 (total-variation distance 0.34) (records: dec-0000000037, dec-0000000427, dec-0000000493, dec-0000001014)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.34 ≥ 0.25); the records do not say why (basis: dec-0000000037, dec-0000000427, dec-0000000493, dec-0000001014)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 21 of 21 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 6/12, heads 6/12 (records: lu-0000000101, lu-0000000165, lu-0000000234, lu-0000000235, lu-0000000236, lu-0000000302, … +15 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.004212987142199327}, weight change {}, losses {'surprise': 0.1881061032790296} (records: lu-0000001037)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 11/15, no_policy_update_recorded 3/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000043, mu-0000000102, mu-0000000166, mu-0000000237, mu-0000000303, mu-0000000369, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001038)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 5, learning updates 21, meta updates 15, obstacles 1 (records: run directory)
