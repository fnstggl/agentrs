# CAM Live research journal — run obj04

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-1-1-4` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 76 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001198)
- [FACT] Latest independently verified result: status pending, value 14 against target 76, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001193)
- [FACT] Resources used: duration_s 580.534 of 2.592e+06; money 0 (no limit set); compute_s 159.197 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: dec-0000000065, dec-0000001173)
- [FACT] operation “workshop.ledger” chosen 8 time(s) (records: dec-0000000065, dec-0000000391, dec-0000000705, dec-0000000784, dec-0000000861, dec-0000000938, … +2 more)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000152, dec-0000000232, dec-0000000468, dec-0000000547, dec-0000000626, dec-0000001094)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000312)

## 3. What succeeded
- [FACT] 15 executed action(s) finished with status ok: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: ev-0000000068, ev-0000000155, ev-0000000235, ev-0000000315, ev-0000000394, ev-0000000471, … +9 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000080)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 15, mean 2.14, range 0–8 (0 measured by the verifier) (records: ev-0000000168, ev-0000000174, ev-0000000253, ev-0000000489, ev-0000000567, ev-0000000647, … +1 more)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 1.84; 75% within one and 88% within two predictive standard deviations (n=8) (records: pred-0000000081, pred-0000000169, pred-0000000175, pred-0000000254, pred-0000000490, pred-0000000568, … +2 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 6/8, workshop.run 2/8 (total-variation distance 0.46) (records: dec-0000000065, dec-0000000547, dec-0000000626, dec-0000001173)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.46 ≥ 0.25); the records do not say why (basis: dec-0000000065, dec-0000000547, dec-0000000626, dec-0000001173)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 22 of 23 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000158, lu-0000000238, lu-0000000239, lu-0000000318, lu-0000000319, lu-0000000397, … +16 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.002395243931963281}, weight change {}, losses {'surprise': 0.13457785525967456} (records: lu-0000001196)
- [FACT] Mean absolute error of resolved predictions: 0.89 over the earlier half, 2.79 over the later half (records: pred-0000000081, pred-0000000169, pred-0000000175, pred-0000000490, pred-0000000568, pred-0000000648)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 6/14, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 3/14, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000072, mu-0000000159, mu-0000000240, mu-0000000320, mu-0000000398, mu-0000000476, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001197)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 8, learning updates 23, meta updates 15, obstacles 0 (records: run directory)
