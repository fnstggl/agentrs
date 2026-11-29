# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001196)
- [FACT] Latest independently verified result: status pending, value 21 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001191)
- [FACT] Resources used: duration_s 622.403 of 2.592e+06; money 0 (no limit set); compute_s 131.082 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 7/15, workshop.ledger 6/15, workshop.inspect 2/15 (records: dec-0000000067, dec-0000001171)
- [FACT] operation “workshop.run” chosen 7 time(s) (records: dec-0000000067, dec-0000000226, dec-0000000379, dec-0000000460, dec-0000000624, dec-0000000782, … +1 more)
- [FACT] operation “workshop.ledger” chosen 6 time(s) (records: dec-0000000149, dec-0000000547, dec-0000000703, dec-0000000860, dec-0000001012, dec-0000001171)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000304, dec-0000000935)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000004, exp-0000000492)

## 3. What succeeded
- [FACT] 15 executed action(s) finished with status ok: workshop.run 7/15, workshop.ledger 6/15, workshop.inspect 2/15 (records: ev-0000000070, ev-0000000152, ev-0000000229, ev-0000000307, ev-0000000382, ev-0000000463, … +9 more)
- [FACT] 8 delayed outcome(s) matured for “workshop.run” actions: total 30, mean 3.75, range 0–7 (0 measured by the verifier) (records: ev-0000000087, ev-0000000091, ev-0000000246, ev-0000000400, ev-0000000487, ev-0000000644, … +2 more)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 3.42; 62% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000088, pred-0000000092, pred-0000000247, pred-0000000401, pred-0000000488, pred-0000000645, … +2 more)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000004, exp-0000000492)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 4/8, workshop.run 3/8, workshop.inspect 1/8 (total-variation distance 0.21) (records: dec-0000000067, dec-0000000547, dec-0000000624, dec-0000001171)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/16, experiential 8/16 (records: lu-0000000074, lu-0000000155, lu-0000000156, lu-0000000232, lu-0000000310, lu-0000000385, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.003997895885759127}, weight change {}, losses {'surprise': 0.16688694339065765} (records: lu-0000001194)
- [FACT] Mean absolute error of resolved predictions: 3 over the earlier half, 3.84 over the later half (records: pred-0000000088, pred-0000000092, pred-0000000247, pred-0000000488, pred-0000000645, pred-0000000803)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 8/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 7/15); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000157, mu-0000000233, mu-0000000311, mu-0000000387, mu-0000000468, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001195)
- [FACT] Record counts — decisions 15, experiments 2, resolved predictions 8, learning updates 25, meta updates 15, obstacles 0 (records: run directory)
