# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001192)
- [FACT] Latest independently verified result: status pending, value 15 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001187)
- [FACT] Resources used: duration_s 562.851 of 2.592e+06; money 0 (no limit set); compute_s 141.462 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: dec-0000000067, dec-0000001166)
- [FACT] operation “workshop.ledger” chosen 8 time(s) (records: dec-0000000067, dec-0000000546, dec-0000000624, dec-0000000780, dec-0000000856, dec-0000000934, … +2 more)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000155, dec-0000000236, dec-0000000315, dec-0000000393, dec-0000000702, dec-0000001088)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000471)

## 3. What succeeded
- [FACT] 15 executed action(s) finished with status ok: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: ev-0000000070, ev-0000000158, ev-0000000239, ev-0000000318, ev-0000000396, ev-0000000474, … +9 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000086)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 18, mean 2.57, range 0–5 (0 measured by the verifier) (records: ev-0000000176, ev-0000000178, ev-0000000257, ev-0000000335, ev-0000000414, ev-0000000722, … +1 more)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 1.71; 62% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000087, pred-0000000177, pred-0000000179, pred-0000000258, pred-0000000336, pred-0000000415, … +2 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 6/8, workshop.run 2/8 (total-variation distance 0.46) (records: dec-0000000067, dec-0000000546, dec-0000000624, dec-0000001166)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.46 ≥ 0.25); the records do not say why (basis: dec-0000000067, dec-0000000546, dec-0000000624, dec-0000001166)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/16, heads 8/16 (records: lu-0000000161, lu-0000000162, lu-0000000242, lu-0000000243, lu-0000000321, lu-0000000399, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.0030275998793463862}, weight change {}, losses {'surprise': 0.147515019102501} (records: lu-0000001190)
- [FACT] Mean absolute error of resolved predictions: 1.59 over the earlier half, 1.82 over the later half (records: pred-0000000087, pred-0000000177, pred-0000000179, pred-0000000336, pred-0000000415, pred-0000000723)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 4/15, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000163, mu-0000000244, mu-0000000322, mu-0000000401, mu-0000000478, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001191)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 8, learning updates 24, meta updates 15, obstacles 0 (records: run directory)
