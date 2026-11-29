# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 80 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000762)
- [FACT] Latest independently verified result: status pending, value 14 against target 80, uncertainty 0; excluded: none. 13 signed verifications so far (records: ev-0000000757)
- [FACT] Resources used: duration_s 477.353 of 2.592e+06; money 0 (no limit set); compute_s 125.973 (no limit set); max_external_actions 0 (no limit set); max_decisions 12 of 12 (records: state.json)

## 2. What it has attempted
- [FACT] 12 decisions recorded (by data provenance: staging 12); chosen operations: workshop.ledger 6/12, workshop.run 5/12, workshop.inspect 1/12 (records: dec-0000000049, dec-0000000740)
- [FACT] operation “workshop.ledger” chosen 6 time(s) (records: dec-0000000049, dec-0000000118, dec-0000000250, dec-0000000318, dec-0000000684, dec-0000000740)
- [FACT] operation “workshop.run” chosen 5 time(s) (records: dec-0000000384, dec-0000000445, dec-0000000504, dec-0000000565, dec-0000000624)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000184)

## 3. What succeeded
- [FACT] 12 executed action(s) finished with status ok: workshop.ledger 6/12, workshop.run 5/12, workshop.inspect 1/12 (records: ev-0000000052, ev-0000000121, ev-0000000187, ev-0000000253, ev-0000000321, ev-0000000387, … +6 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000198)
- [FACT] 4 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000063, ev-0000000128, ev-0000000264, ev-0000000328)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 22, mean 3.67, range 3–5 (0 measured by the verifier) (records: ev-0000000396, ev-0000000402, ev-0000000462, ev-0000000521, ev-0000000581, ev-0000000641)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 11 registered prediction(s) have been resolved; mean absolute error 1.04; 91% within one and 100% within two predictive standard deviations (n=11) (records: pred-0000000064, pred-0000000129, pred-0000000199, pred-0000000265, pred-0000000329, pred-0000000397, … +5 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 4/6, workshop.inspect 1/6, workshop.run 1/6; second half: workshop.run 4/6, workshop.ledger 2/6 (total-variation distance 0.50) (records: dec-0000000049, dec-0000000384, dec-0000000445, dec-0000000740)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.50 ≥ 0.25); the records do not say why (basis: dec-0000000049, dec-0000000384, dec-0000000445, dec-0000000740)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 19 of 20 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000056, lu-0000000124, lu-0000000190, lu-0000000256, lu-0000000257, lu-0000000258, … +13 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.011448675090782102}, weight change {}, losses {'surprise': 0.25475824499965344} (records: lu-0000000760)
- [FACT] Mean absolute error of resolved predictions: 0.82 over the earlier half, 1.22 over the later half (records: pred-0000000064, pred-0000000129, pred-0000000199, pred-0000000397, pred-0000000403, pred-0000000463)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 12 skipped (insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 9/12, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 2/12, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/12); latest bootstrap mix 1.0 (records: mu-0000000057, mu-0000000125, mu-0000000191, mu-0000000259, mu-0000000325, mu-0000000391, … +6 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000761)
- [FACT] Record counts — decisions 12, experiments 0, resolved predictions 11, learning updates 20, meta updates 12, obstacles 0 (records: run directory)
