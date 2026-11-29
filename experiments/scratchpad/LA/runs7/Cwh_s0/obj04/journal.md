# CAM Live research journal — run obj04

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-4` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001186)
- [FACT] Latest independently verified result: status pending, value 13 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001181)
- [FACT] Resources used: duration_s 617.933 of 2.592e+06; money 0 (no limit set); compute_s 141.651 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 7/15, workshop.run 7/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001161)
- [FACT] operation “workshop.ledger” chosen 7 time(s) (records: dec-0000000066, dec-0000000393, dec-0000000468, dec-0000000778, dec-0000000928, dec-0000001085, … +1 more)
- [FACT] operation “workshop.run” chosen 7 time(s) (records: dec-0000000154, dec-0000000236, dec-0000000314, dec-0000000543, dec-0000000621, dec-0000000701, … +1 more)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000853)

## 3. What succeeded
- [FACT] 15 executed action(s) finished with status ok: workshop.ledger 7/15, workshop.run 7/15, workshop.inspect 1/15 (records: ev-0000000069, ev-0000000157, ev-0000000239, ev-0000000317, ev-0000000396, ev-0000000471, … +9 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000083)
- [FACT] 8 delayed outcome(s) matured for “workshop.run” actions: total 15, mean 1.88, range 0–4 (0 measured by the verifier) (records: ev-0000000169, ev-0000000177, ev-0000000256, ev-0000000335, ev-0000000563, ev-0000000642, … +2 more)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 1.74; 67% within one and 100% within two predictive standard deviations (n=9) (records: pred-0000000084, pred-0000000170, pred-0000000178, pred-0000000257, pred-0000000336, pred-0000000564, … +3 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 3/7; second half: workshop.ledger 4/8, workshop.run 3/8, workshop.inspect 1/8 (total-variation distance 0.20) (records: dec-0000000066, dec-0000000543, dec-0000000621, dec-0000001161)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 22 of 23 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000160, lu-0000000161, lu-0000000242, lu-0000000320, lu-0000000321, lu-0000000399, … +16 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.002000458185099951}, weight change {}, losses {'surprise': 0.12166414022297514} (records: lu-0000001184)
- [FACT] Mean absolute error of resolved predictions: 1.16 over the earlier half, 2.21 over the later half (records: pred-0000000084, pred-0000000170, pred-0000000178, pred-0000000336, pred-0000000564, pred-0000000643)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 3/14, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000162, mu-0000000243, mu-0000000322, mu-0000000401, mu-0000000475, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001185)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 9, learning updates 23, meta updates 15, obstacles 0 (records: run directory)
