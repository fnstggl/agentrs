# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001051)
- [FACT] Latest independently verified result: status pending, value 18 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001045)
- [FACT] Resources used: duration_s 574.812 of 2.592e+06; money 0 (no limit set); compute_s 98.6965 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 7/15, workshop.ledger 7/15, workshop.inspect 1/15 (records: dec-0000000037, dec-0000001022)
- [FACT] operation “workshop.run” chosen 7 time(s) (records: dec-0000000037, dec-0000000158, dec-0000000707, dec-0000000785, dec-0000000865, dec-0000000943, … +1 more)
- [FACT] operation “workshop.ledger” chosen 7 time(s) (records: dec-0000000094, dec-0000000227, dec-0000000295, dec-0000000361, dec-0000000426, dec-0000000490, … +1 more)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000558)

## 3. What succeeded
- [FACT] 15 executed action(s) finished with status ok: workshop.run 7/15, workshop.ledger 7/15, workshop.inspect 1/15 (records: ev-0000000040, ev-0000000097, ev-0000000161, ev-0000000230, ev-0000000298, ev-0000000364, … +9 more)
- [FACT] 8 delayed outcome(s) matured for “workshop.run” actions: total 20, mean 2.5, range 0–8 (0 measured by the verifier) (records: ev-0000000051, ev-0000000053, ev-0000000176, ev-0000000727, ev-0000000807, ev-0000000885, … +2 more)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 2.41; 57% within one and 86% within two predictive standard deviations (n=7) (records: pred-0000000052, pred-0000000177, pred-0000000728, pred-0000000808, pred-0000000886, pred-0000000964, … +1 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 5/7, workshop.run 2/7; second half: workshop.run 5/8, workshop.ledger 2/8, workshop.inspect 1/8 (total-variation distance 0.46) (records: dec-0000000037, dec-0000000426, dec-0000000490, dec-0000001022)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.46 ≥ 0.25); the records do not say why (basis: dec-0000000037, dec-0000000426, dec-0000000490, dec-0000001022)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 22 of 22 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000100, lu-0000000164, lu-0000000233, lu-0000000234, lu-0000000235, lu-0000000301, … +16 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.23880520846050024}, weight change {}, losses {'surprise': 3.0303232949695222} (records: lu-0000001048)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 16 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 8/16, no_policy_update_recorded 3/16, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/16, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/16, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/16, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/16); latest bootstrap mix 1.0 (records: mu-0000000043, mu-0000000101, mu-0000000165, mu-0000000236, mu-0000000302, mu-0000000368, … +10 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001050)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 7, learning updates 22, meta updates 16, obstacles 0 (records: run directory)
