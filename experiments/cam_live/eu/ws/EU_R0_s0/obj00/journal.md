# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001115)
- [FACT] Latest independently verified result: status pending, value 28 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001110)
- [FACT] Resources used: duration_s 514.059 of 2.592e+06; money 0 (no limit set); compute_s 92.9166 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: dec-0000000037, dec-0000001089)
- [FACT] operation “workshop.ledger” chosen 8 time(s) (records: dec-0000000037, dec-0000000097, dec-0000000535, dec-0000000690, dec-0000000769, dec-0000000933, … +2 more)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000158, dec-0000000300, dec-0000000377, dec-0000000455, dec-0000000614, dec-0000000845)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000224)
- [FACT] 1 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000878)

## 3. What succeeded
- [FACT] 15 executed action(s) finished with status ok: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: ev-0000000040, ev-0000000100, ev-0000000161, ev-0000000227, ev-0000000303, ev-0000000380, … +9 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000052, ev-0000000111)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 36, mean 5.14, range 2–9 (0 measured by the verifier) (records: ev-0000000174, ev-0000000176, ev-0000000385, ev-0000000463, ev-0000000477, ev-0000000698, … +1 more)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 2.18; 75% within one and 88% within two predictive standard deviations (n=8) (records: pred-0000000053, pred-0000000112, pred-0000000175, pred-0000000386, pred-0000000464, pred-0000000478, … +2 more)
- [FACT] 1 experiment(s) have no assessment by the learner yet (records: exp-0000000878)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 6/8, workshop.run 2/8 (total-variation distance 0.46) (records: dec-0000000037, dec-0000000455, dec-0000000535, dec-0000001089)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.46 ≥ 0.25); the records do not say why (basis: dec-0000000037, dec-0000000455, dec-0000000535, dec-0000001089)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 22 of 22 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000103, lu-0000000164, lu-0000000230, lu-0000000231, lu-0000000232, lu-0000000306, … +16 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.006146104468853733}, weight change {}, losses {'surprise': 0.2009494685109161} (records: lu-0000001113)
- [FACT] Mean absolute error of resolved predictions: 1.5 over the earlier half, 2.86 over the later half (records: pred-0000000053, pred-0000000112, pred-0000000175, pred-0000000464, pred-0000000478, pred-0000000699)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 6/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 5/15, no_policy_update_recorded 3/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000043, mu-0000000104, mu-0000000165, mu-0000000233, mu-0000000307, mu-0000000384, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001114)
- [FACT] Record counts — decisions 15, experiments 1, resolved predictions 8, learning updates 22, meta updates 15, obstacles 0 (records: run directory)
