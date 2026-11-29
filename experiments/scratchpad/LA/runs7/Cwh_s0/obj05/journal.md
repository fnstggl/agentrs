# CAM Live research journal — run obj05

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-5` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001192)
- [FACT] Latest independently verified result: status pending, value 19 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001187)
- [FACT] Resources used: duration_s 1306.91 of 2.592e+06; money 0 (no limit set); compute_s 179.111 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: dec-0000000064, dec-0000001167)
- [FACT] operation “workshop.ledger” chosen 8 time(s) (records: dec-0000000064, dec-0000000393, dec-0000000622, dec-0000000861, dec-0000000937, dec-0000001013, … +2 more)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000153, dec-0000000235, dec-0000000315, dec-0000000543, dec-0000000698, dec-0000000777)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000467)

## 3. What succeeded
- [FACT] 15 executed action(s) finished with status ok: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: ev-0000000067, ev-0000000156, ev-0000000238, ev-0000000318, ev-0000000396, ev-0000000470, … +9 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000087)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 25, mean 3.57, range 0–6 (0 measured by the verifier) (records: ev-0000000167, ev-0000000175, ev-0000000255, ev-0000000336, ev-0000000564, ev-0000000719, … +1 more)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 2.79; 50% within one and 75% within two predictive standard deviations (n=8) (records: pred-0000000088, pred-0000000168, pred-0000000176, pred-0000000256, pred-0000000337, pred-0000000565, … +2 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 6/8, workshop.run 2/8 (total-variation distance 0.46) (records: dec-0000000064, dec-0000000543, dec-0000000622, dec-0000001167)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.46 ≥ 0.25); the records do not say why (basis: dec-0000000064, dec-0000000543, dec-0000000622, dec-0000001167)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 25 of 26 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 9/19, heads 9/19, semantic_adapters 1/19 (records: lu-0000000071, lu-0000000072, lu-0000000159, lu-0000000241, lu-0000000321, lu-0000000322, … +19 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.0017288141330920465}, weight change {}, losses {'surprise': 0.10951749123093227} (records: lu-0000001190)
- [FACT] Mean absolute error of resolved predictions: 3.11 over the earlier half, 2.48 over the later half (records: pred-0000000088, pred-0000000168, pred-0000000176, pred-0000000337, pred-0000000565, pred-0000000720)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000071, lu-0000000072, lu-0000000159, lu-0000000241, pred-0000000337, pred-0000000565)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000160, mu-0000000242, mu-0000000323, mu-0000000401, mu-0000000474, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000001191)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 8, learning updates 26, meta updates 15, obstacles 0 (records: run directory)
