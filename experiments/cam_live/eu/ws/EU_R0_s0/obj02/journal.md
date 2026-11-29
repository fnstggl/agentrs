# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001205)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001200)
- [FACT] Resources used: duration_s 516.909 of 2.592e+06; money 0 (no limit set); compute_s 205.125 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 10/15, workshop.run 4/15, workshop.inspect 1/15 (records: dec-0000000067, dec-0000001180)
- [FACT] operation “workshop.ledger” chosen 10 time(s) (records: dec-0000000067, dec-0000000157, dec-0000000637, dec-0000000715, dec-0000000792, dec-0000000871, … +4 more)
- [FACT] operation “workshop.run” chosen 4 time(s) (records: dec-0000000245, dec-0000000400, dec-0000000479, dec-0000000559)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000324)
- [FACT] 1 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000004)

## 3. What succeeded
- [FACT] 15 executed action(s) finished with status ok: workshop.ledger 10/15, workshop.run 4/15, workshop.inspect 1/15 (records: ev-0000000070, ev-0000000160, ev-0000000248, ev-0000000327, ev-0000000403, ev-0000000482, … +9 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000088, ev-0000000172)
- [FACT] 5 delayed outcome(s) matured for “workshop.run” actions: total 16, mean 3.2, range 0–4 (0 measured by the verifier) (records: ev-0000000263, ev-0000000267, ev-0000000420, ev-0000000500, ev-0000000579)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 1.9; 57% within one and 100% within two predictive standard deviations (n=7) (records: pred-0000000089, pred-0000000173, pred-0000000264, pred-0000000268, pred-0000000421, pred-0000000501, … +1 more)
- [FACT] 1 experiment(s) have no assessment by the learner yet (records: exp-0000000004)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 8/8 (total-variation distance 0.71) (records: dec-0000000067, dec-0000000559, dec-0000000637, dec-0000001180)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.71 ≥ 0.25); the records do not say why (basis: dec-0000000067, dec-0000000559, dec-0000000637, dec-0000001180)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/17, heads 8/17, semantic_adapters 1/17 (records: lu-0000000074, lu-0000000163, lu-0000000164, lu-0000000251, lu-0000000330, lu-0000000331, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.0033088227947988547}, weight change {}, losses {'surprise': 0.15906658114737562} (records: lu-0000001203)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 15/15); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000165, mu-0000000252, mu-0000000332, mu-0000000407, mu-0000000487, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001204)
- [FACT] Record counts — decisions 15, experiments 1, resolved predictions 7, learning updates 25, meta updates 15, obstacles 0 (records: run directory)
