# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 80 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000755)
- [FACT] Latest independently verified result: status pending, value 8 against target 80, uncertainty 0; excluded: none. 13 signed verifications so far (records: ev-0000000750)
- [FACT] Resources used: duration_s 389.894 of 2.592e+06; money 0 (no limit set); compute_s 94.0413 (no limit set); max_external_actions 0 (no limit set); max_decisions 12 of 12 (records: state.json)

## 2. What it has attempted
- [FACT] 12 decisions recorded (by data provenance: staging 12); chosen operations: workshop.ledger 7/12, workshop.run 4/12, workshop.inspect 1/12 (records: dec-0000000052, dec-0000000732)
- [FACT] operation “workshop.ledger” chosen 7 time(s) (records: dec-0000000052, dec-0000000118, dec-0000000251, dec-0000000497, dec-0000000619, dec-0000000676, … +1 more)
- [FACT] operation “workshop.run” chosen 4 time(s) (records: dec-0000000319, dec-0000000380, dec-0000000438, dec-0000000555)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000183)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000004, exp-0000000581)

## 3. What succeeded
- [FACT] 12 executed action(s) finished with status ok: workshop.ledger 7/12, workshop.run 4/12, workshop.inspect 1/12 (records: ev-0000000055, ev-0000000121, ev-0000000186, ev-0000000254, ev-0000000322, ev-0000000383, … +6 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000194)
- [FACT] 3 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000069, ev-0000000132, ev-0000000268)
- [FACT] 5 delayed outcome(s) matured for “workshop.run” actions: total 8, mean 1.6, range 0–4 (0 measured by the verifier) (records: ev-0000000333, ev-0000000337, ev-0000000397, ev-0000000454, ev-0000000576)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 1.32; 89% within one and 89% within two predictive standard deviations (n=9) (records: pred-0000000070, pred-0000000133, pred-0000000195, pred-0000000269, pred-0000000334, pred-0000000338, … +3 more)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000004, exp-0000000581)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/6, workshop.run 2/6, workshop.inspect 1/6; second half: workshop.ledger 4/6, workshop.run 2/6 (total-variation distance 0.17) (records: dec-0000000052, dec-0000000380, dec-0000000438, dec-0000000732)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 19 of 20 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000124, lu-0000000189, lu-0000000190, lu-0000000257, lu-0000000258, lu-0000000325, … +13 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.006537097153770474}, weight change {}, losses {'surprise': 0.21100704890241567} (records: lu-0000000753)
- [FACT] Mean absolute error of resolved predictions: 0.913 over the earlier half, 1.64 over the later half (records: pred-0000000070, pred-0000000133, pred-0000000195, pred-0000000334, pred-0000000338, pred-0000000398)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 12 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 9/12, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/12, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/12); latest bootstrap mix 1.0 (records: mu-0000000059, mu-0000000125, mu-0000000191, mu-0000000259, mu-0000000326, mu-0000000388, … +6 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000754)
- [FACT] Record counts — decisions 12, experiments 2, resolved predictions 9, learning updates 20, meta updates 12, obstacles 0 (records: run directory)
