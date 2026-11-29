# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 80 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000642)
- [FACT] Latest independently verified result: status pending, value 12 against target 80, uncertainty 0; excluded: none. 13 signed verifications so far (records: ev-0000000637)
- [FACT] Resources used: duration_s 478.844 of 2.592e+06; money 0 (no limit set); compute_s 73.095 (no limit set); max_external_actions 0 (no limit set); max_decisions 12 of 12 (records: state.json)

## 2. What it has attempted
- [FACT] 12 decisions recorded (by data provenance: staging 12); chosen operations: workshop.run 6/12, workshop.ledger 5/12, workshop.inspect 1/12 (records: dec-0000000021, dec-0000000618)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000021, dec-0000000156, dec-0000000217, dec-0000000274, dec-0000000505, dec-0000000618)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000057, dec-0000000331, dec-0000000392, dec-0000000449, dec-0000000563)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000100)

## 3. What succeeded
- [FACT] 12 executed action(s) finished with status ok: workshop.run 6/12, workshop.ledger 5/12, workshop.inspect 1/12 (records: ev-0000000024, ev-0000000060, ev-0000000103, ev-0000000159, ev-0000000220, ev-0000000277, … +6 more)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 31, mean 4.43, range 0–9 (0 measured by the verifier) (records: ev-0000000031, ev-0000000033, ev-0000000174, ev-0000000282, ev-0000000340, ev-0000000522, … +1 more)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 6 registered prediction(s) have been resolved; mean absolute error 2.54; 83% within one and 100% within two predictive standard deviations (n=6) (records: pred-0000000032, pred-0000000175, pred-0000000283, pred-0000000341, pred-0000000523, pred-0000000636)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/6, workshop.ledger 1/6, workshop.inspect 1/6; second half: workshop.ledger 4/6, workshop.run 2/6 (total-variation distance 0.50) (records: dec-0000000021, dec-0000000274, dec-0000000331, dec-0000000618)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.50 ≥ 0.25); the records do not say why (basis: dec-0000000021, dec-0000000274, dec-0000000331, dec-0000000618)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 18 of 18 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 6/12, heads 6/12 (records: lu-0000000063, lu-0000000106, lu-0000000162, lu-0000000163, lu-0000000164, lu-0000000223, … +12 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.6601478680048561}, weight change {}, losses {'surprise': 3.3828497650657163} (records: lu-0000000640)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 12 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 5/12, no_policy_update_recorded 3/12, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 3/12, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/12); latest bootstrap mix 1.0 (records: mu-0000000027, mu-0000000064, mu-0000000107, mu-0000000165, mu-0000000224, mu-0000000281, … +6 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000641)
- [FACT] Record counts — decisions 12, experiments 0, resolved predictions 6, learning updates 18, meta updates 12, obstacles 0 (records: run directory)
