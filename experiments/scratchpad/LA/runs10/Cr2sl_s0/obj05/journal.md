# CAM Live research journal — run obj05

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-5` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001212)
- [FACT] Latest independently verified result: status pending, value 31 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001206)
- [FACT] Resources used: duration_s 756.265 of 2.592e+06; money 0 (no limit set); compute_s 174.84 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 10/15, workshop.ledger 4/15, workshop.inspect 1/15 (records: dec-0000000067, dec-0000001176)
- [FACT] operation “workshop.run” chosen 10 time(s) (records: dec-0000000156, dec-0000000237, dec-0000000315, dec-0000000472, dec-0000000629, dec-0000000708, … +4 more)
- [FACT] operation “workshop.ledger” chosen 4 time(s) (records: dec-0000000067, dec-0000000551, dec-0000001018, dec-0000001098)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000393)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.run 9/14, workshop.ledger 4/14, workshop.inspect 1/14 (records: ev-0000000070, ev-0000000159, ev-0000000240, ev-0000000318, ev-0000000396, ev-0000000475, … +8 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000083)
- [FACT] 11 delayed outcome(s) matured for “workshop.run” actions: total 35, mean 3.18, range 0–6 (0 measured by the verifier) (records: ev-0000000170, ev-0000000178, ev-0000000257, ev-0000000336, ev-0000000492, ev-0000000649, … +5 more)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/unknown 1/1 (records: ev-0000000950)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000001028)
- [FACT] Obstacle on action acce5f5000086_a5f9bafa760f4e38: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001028)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5625): “resource_limit” (basis: ob-0000001028)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15625): “unknown” (basis: ob-0000001028)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03125): “invalid_arguments” (basis: ob-0000001028)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03125): “stale_observation” (basis: ob-0000001028)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 12 registered prediction(s) have been resolved; mean absolute error 2.29; 75% within one and 100% within two predictive standard deviations (n=12) (records: pred-0000000084, pred-0000000171, pred-0000000179, pred-0000000258, pred-0000000337, pred-0000000493, … +6 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.run 6/8, workshop.ledger 2/8 (total-variation distance 0.18) (records: dec-0000000067, dec-0000000551, dec-0000000629, dec-0000001176)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000001028)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000074, lu-0000000162, lu-0000000243, lu-0000000321, lu-0000000322, lu-0000000399, … +18 more)
- [FACT] Latest such update (fast; trigger: “3 matured outcome(s)”): prediction change {'belief_kl': 0.8004640801626222}, weight change {}, losses {'surprise': 5.29399448658363} (records: lu-0000001209)
- [FACT] Mean absolute error of resolved predictions: 1.61 over the earlier half, 2.97 over the later half (records: pred-0000000084, pred-0000000171, pred-0000000179, pred-0000000650, pred-0000000730, pred-0000000807)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 15 skipped (insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 5/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000163, mu-0000000244, mu-0000000323, mu-0000000401, mu-0000000479, … +10 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001211)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 12, learning updates 25, meta updates 16, obstacles 1 (records: run directory)
