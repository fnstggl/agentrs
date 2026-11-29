# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-1-1-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 76 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001197)
- [FACT] Latest independently verified result: status pending, value 25 against target 76, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001191)
- [FACT] Resources used: duration_s 630.398 of 2.592e+06; money 0 (no limit set); compute_s 153.812 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 7/15, workshop.run 7/15, workshop.inspect 1/15 (records: dec-0000000067, dec-0000001168)
- [FACT] operation “workshop.ledger” chosen 7 time(s) (records: dec-0000000067, dec-0000000468, dec-0000000545, dec-0000000621, dec-0000000777, dec-0000000855, … +1 more)
- [FACT] operation “workshop.run” chosen 7 time(s) (records: dec-0000000154, dec-0000000310, dec-0000000389, dec-0000000698, dec-0000000930, dec-0000001088, … +1 more)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000235)

## 3. What succeeded
- [FACT] 15 executed action(s) finished with status ok: workshop.ledger 7/15, workshop.run 7/15, workshop.inspect 1/15 (records: ev-0000000070, ev-0000000157, ev-0000000238, ev-0000000313, ev-0000000392, ev-0000000471, … +9 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000082)
- [FACT] 8 delayed outcome(s) matured for “workshop.run” actions: total 31, mean 3.88, range 0–8 (0 measured by the verifier) (records: ev-0000000172, ev-0000000178, ev-0000000330, ev-0000000410, ev-0000000718, ev-0000000952, … +2 more)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 2.85; 56% within one and 67% within two predictive standard deviations (n=9) (records: pred-0000000083, pred-0000000173, pred-0000000179, pred-0000000331, pred-0000000411, pred-0000000719, … +3 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.ledger 4/8, workshop.run 4/8 (total-variation distance 0.14) (records: dec-0000000067, dec-0000000545, dec-0000000621, dec-0000001168)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 25 of 26 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 9/19, heads 9/19, semantic_adapters 1/19 (records: lu-0000000160, lu-0000000161, lu-0000000162, lu-0000000241, lu-0000000316, lu-0000000395, … +19 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.656577857761113}, weight change {}, losses {'surprise': 3.3589105204548595} (records: lu-0000001194)
- [FACT] Mean absolute error of resolved predictions: 2.91 over the earlier half, 2.8 over the later half (records: pred-0000000083, pred-0000000173, pred-0000000179, pred-0000000411, pred-0000000719, pred-0000000953)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000160, lu-0000000161, lu-0000000162, lu-0000000241, pred-0000000411, pred-0000000719)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 16 skipped (insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 4/16, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 3/16, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 2/16, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/16, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/16, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/16); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000163, mu-0000000242, mu-0000000317, mu-0000000397, mu-0000000476, … +10 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001196)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 9, learning updates 26, meta updates 16, obstacles 0 (records: run directory)
