# CAM Live research journal — run obj04

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-1-1-4` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 76 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001199)
- [FACT] Latest independently verified result: status pending, value 8 against target 76, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001194)
- [FACT] Resources used: duration_s 594.651 of 2.592e+06; money 0 (no limit set); compute_s 173.259 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001174)
- [FACT] operation “workshop.ledger” chosen 8 time(s) (records: dec-0000000066, dec-0000000391, dec-0000000468, dec-0000000703, dec-0000000861, dec-0000000938, … +2 more)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000153, dec-0000000234, dec-0000000544, dec-0000000623, dec-0000000780, dec-0000001016)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000313)

## 3. What succeeded
- [FACT] 15 executed action(s) finished with status ok: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: ev-0000000069, ev-0000000156, ev-0000000237, ev-0000000316, ev-0000000394, ev-0000000471, … +9 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000081)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 9, mean 1.29, range 0–5 (0 measured by the verifier) (records: ev-0000000173, ev-0000000175, ev-0000000255, ev-0000000564, ev-0000000644, ev-0000000802, … +1 more)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 1.29; 88% within one and 88% within two predictive standard deviations (n=8) (records: pred-0000000082, pred-0000000174, pred-0000000176, pred-0000000256, pred-0000000565, pred-0000000645, … +2 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.ledger 5/8, workshop.run 3/8 (total-variation distance 0.20) (records: dec-0000000066, dec-0000000544, dec-0000000623, dec-0000001174)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/15, heads 7/15, semantic_adapters 1/15 (records: lu-0000000159, lu-0000000240, lu-0000000241, lu-0000000319, lu-0000000320, lu-0000000397, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.004202186652063525}, weight change {}, losses {'surprise': 0.16206677691231167} (records: lu-0000001197)
- [FACT] Mean absolute error of resolved predictions: 0.775 over the earlier half, 1.81 over the later half (records: pred-0000000082, pred-0000000174, pred-0000000176, pred-0000000565, pred-0000000645, pred-0000000803)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 4/14, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000160, mu-0000000242, mu-0000000321, mu-0000000398, mu-0000000476, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001198)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 8, learning updates 24, meta updates 15, obstacles 0 (records: run directory)
