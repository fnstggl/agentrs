# CAM Live research journal — run obj05

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-5` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001194)
- [FACT] Latest independently verified result: status pending, value 50 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001188)
- [FACT] Resources used: duration_s 919.675 of 2.592e+06; money 0 (no limit set); compute_s 168.8 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 10/15, workshop.ledger 4/15, workshop.inspect 1/15 (records: dec-0000000067, dec-0000001164)
- [FACT] operation “workshop.run” chosen 10 time(s) (records: dec-0000000067, dec-0000000149, dec-0000000382, dec-0000000461, dec-0000000539, dec-0000000619, … +4 more)
- [FACT] operation “workshop.ledger” chosen 4 time(s) (records: dec-0000000228, dec-0000000697, dec-0000001010, dec-0000001087)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000304)

## 3. What succeeded
- [FACT] 15 executed action(s) finished with status ok: workshop.run 10/15, workshop.ledger 4/15, workshop.inspect 1/15 (records: ev-0000000070, ev-0000000152, ev-0000000231, ev-0000000307, ev-0000000385, ev-0000000464, … +9 more)
- [FACT] 11 delayed outcome(s) matured for “workshop.run” actions: total 53, mean 4.82, range 2–9 (0 measured by the verifier) (records: ev-0000000083, ev-0000000091, ev-0000000169, ev-0000000403, ev-0000000481, ev-0000000559, … +5 more)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 11 registered prediction(s) have been resolved; mean absolute error 1.73; 91% within one and 100% within two predictive standard deviations (n=11) (records: pred-0000000084, pred-0000000092, pred-0000000170, pred-0000000404, pred-0000000482, pred-0000000560, … +5 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.ledger 1/7, workshop.inspect 1/7; second half: workshop.run 5/8, workshop.ledger 3/8 (total-variation distance 0.23) (records: dec-0000000067, dec-0000000539, dec-0000000619, dec-0000001164)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/16, experiential 8/16 (records: lu-0000000074, lu-0000000155, lu-0000000234, lu-0000000310, lu-0000000311, lu-0000000388, … +17 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.506406186346806}, weight change {}, losses {'surprise': 3.1911374017868055} (records: lu-0000001191)
- [FACT] Mean absolute error of resolved predictions: 1.14 over the earlier half, 2.22 over the later half (records: pred-0000000084, pred-0000000092, pred-0000000170, pred-0000000560, pred-0000000641, pred-0000000797)
- [FACT] Meta-learning of the reward function: 2 update(s) applied, 14 skipped (insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 4/14, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000156, mu-0000000235, mu-0000000312, mu-0000000390, mu-0000000468, … +10 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001193)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 11, learning updates 25, meta updates 16, obstacles 0 (records: run directory)
