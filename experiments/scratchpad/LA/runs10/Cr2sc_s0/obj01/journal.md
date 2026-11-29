# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001207)
- [FACT] Latest independently verified result: status pending, value 42 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001202)
- [FACT] Resources used: duration_s 729.365 of 2.592e+06; money 0 (no limit set); compute_s 142.956 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 9/15, workshop.ledger 5/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001182)
- [FACT] operation “workshop.run” chosen 9 time(s) (records: dec-0000000240, dec-0000000318, dec-0000000400, dec-0000000478, dec-0000000557, dec-0000000710, … +3 more)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000066, dec-0000000154, dec-0000000946, dec-0000001025, dec-0000001182)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000633)

## 3. What succeeded
- [FACT] 15 executed action(s) finished with status ok: workshop.run 9/15, workshop.ledger 5/15, workshop.inspect 1/15 (records: ev-0000000069, ev-0000000157, ev-0000000243, ev-0000000321, ev-0000000403, ev-0000000481, … +9 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000088, ev-0000000170)
- [FACT] 10 delayed outcome(s) matured for “workshop.run” actions: total 46, mean 4.6, range 0–13 (0 measured by the verifier) (records: ev-0000000258, ev-0000000327, ev-0000000341, ev-0000000421, ev-0000000499, ev-0000000577, … +4 more)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 12 registered prediction(s) have been resolved; mean absolute error 3.81; 50% within one and 83% within two predictive standard deviations (n=12) (records: pred-0000000089, pred-0000000171, pred-0000000259, pred-0000000328, pred-0000000342, pred-0000000422, … +6 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.ledger 2/7; second half: workshop.run 4/8, workshop.ledger 3/8, workshop.inspect 1/8 (total-variation distance 0.21) (records: dec-0000000066, dec-0000000557, dec-0000000633, dec-0000001182)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000073, lu-0000000160, lu-0000000246, lu-0000000324, lu-0000000325, lu-0000000406, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.008307230308794385}, weight change {}, losses {'surprise': 0.21390295771623982} (records: lu-0000001205)
- [FACT] Mean absolute error of resolved predictions: 3.91 over the earlier half, 3.71 over the later half (records: pred-0000000089, pred-0000000171, pred-0000000259, pred-0000000500, pred-0000000578, pred-0000000733)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000073, lu-0000000160, lu-0000000246, lu-0000000324, pred-0000000500, pred-0000000578)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 5/14, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000161, mu-0000000247, mu-0000000326, mu-0000000408, mu-0000000486, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001206)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 12, learning updates 25, meta updates 15, obstacles 0 (records: run directory)
