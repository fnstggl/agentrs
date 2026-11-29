# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001199)
- [FACT] Latest independently verified result: status pending, value 25 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001194)
- [FACT] Resources used: duration_s 546.474 of 2.592e+06; money 0 (no limit set); compute_s 125.148 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: dec-0000000065, dec-0000001174)
- [FACT] operation “workshop.ledger” chosen 8 time(s) (records: dec-0000000065, dec-0000000629, dec-0000000707, dec-0000000864, dec-0000000941, dec-0000001020, … +2 more)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000154, dec-0000000234, dec-0000000391, dec-0000000471, dec-0000000551, dec-0000000785)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000312)

## 3. What succeeded
- [FACT] 15 executed action(s) finished with status ok: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: ev-0000000068, ev-0000000157, ev-0000000237, ev-0000000315, ev-0000000394, ev-0000000474, … +9 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000088)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 33, mean 4.71, range 0–13 (0 measured by the verifier) (records: ev-0000000170, ev-0000000176, ev-0000000254, ev-0000000412, ev-0000000491, ev-0000000571, … +1 more)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 3.22; 25% within one and 88% within two predictive standard deviations (n=8) (records: pred-0000000089, pred-0000000171, pred-0000000177, pred-0000000255, pred-0000000413, pred-0000000492, … +2 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.ledger 1/7, workshop.inspect 1/7; second half: workshop.ledger 7/8, workshop.run 1/8 (total-variation distance 0.73) (records: dec-0000000065, dec-0000000551, dec-0000000629, dec-0000001174)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.73 ≥ 0.25); the records do not say why (basis: dec-0000000065, dec-0000000551, dec-0000000629, dec-0000001174)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/16, heads 8/16 (records: lu-0000000072, lu-0000000073, lu-0000000160, lu-0000000240, lu-0000000318, lu-0000000319, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.00288617885546286}, weight change {}, losses {'surprise': 0.14903904071430196} (records: lu-0000001197)
- [FACT] Mean absolute error of resolved predictions: 1.53 over the earlier half, 4.92 over the later half (records: pred-0000000089, pred-0000000171, pred-0000000177, pred-0000000413, pred-0000000492, pred-0000000572)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 7/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 7/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000161, mu-0000000241, mu-0000000320, mu-0000000399, mu-0000000478, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001198)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 8, learning updates 24, meta updates 15, obstacles 0 (records: run directory)
