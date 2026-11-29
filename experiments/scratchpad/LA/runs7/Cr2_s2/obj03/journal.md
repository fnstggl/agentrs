# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-2-2-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 38 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001221)
- [FACT] Latest independently verified result: status pending, value 2 against target 38, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001216)
- [FACT] Resources used: duration_s 453.045 of 2.592e+06; money 0 (no limit set); compute_s 141.668 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 10/15, workshop.run 4/15, workshop.inspect 1/15 (records: dec-0000000067, dec-0000001194)
- [FACT] operation “workshop.ledger” chosen 10 time(s) (records: dec-0000000067, dec-0000000154, dec-0000000329, dec-0000000578, dec-0000000734, dec-0000000888, … +4 more)
- [FACT] operation “workshop.run” chosen 4 time(s) (records: dec-0000000416, dec-0000000499, dec-0000000655, dec-0000000810)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000242)

## 3. What succeeded
- [FACT] 15 executed action(s) finished with status ok: workshop.ledger 10/15, workshop.run 4/15, workshop.inspect 1/15 (records: ev-0000000070, ev-0000000157, ev-0000000245, ev-0000000332, ev-0000000419, ev-0000000502, … +9 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000263)
- [FACT] 3 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000088, ev-0000000169, ev-0000000347)
- [FACT] 5 delayed outcome(s) matured for “workshop.run” actions: total 2, mean 0.4, range 0–2 (0 measured by the verifier) (records: ev-0000000435, ev-0000000439, ev-0000000519, ev-0000000676, ev-0000000830)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 0.77; 89% within one and 89% within two predictive standard deviations (n=9) (records: pred-0000000089, pred-0000000170, pred-0000000264, pred-0000000348, pred-0000000436, pred-0000000440, … +3 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 4/7, workshop.run 2/7, workshop.inspect 1/7; second half: workshop.ledger 6/8, workshop.run 2/8 (total-variation distance 0.18) (records: dec-0000000067, dec-0000000578, dec-0000000655, dec-0000001194)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 9/18, heads 9/18 (records: lu-0000000160, lu-0000000161, lu-0000000248, lu-0000000249, lu-0000000335, lu-0000000422, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.002845431937241941}, weight change {}, losses {'surprise': 0.1537747809444241} (records: lu-0000001219)
- [FACT] Mean absolute error of resolved predictions: 0.939 over the earlier half, 0.634 over the later half (records: pred-0000000089, pred-0000000170, pred-0000000264, pred-0000000436, pred-0000000440, pred-0000000520)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000160, lu-0000000161, lu-0000000248, lu-0000000249, pred-0000000436, pred-0000000440)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 5/15, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 5/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000162, mu-0000000250, mu-0000000336, mu-0000000424, mu-0000000506, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001220)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 9, learning updates 25, meta updates 15, obstacles 0 (records: run directory)
