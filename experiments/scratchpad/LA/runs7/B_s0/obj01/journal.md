# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001192)
- [FACT] Latest independently verified result: status pending, value 40 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001187)
- [FACT] Resources used: duration_s 555.655 of 2.592e+06; money 0 (no limit set); compute_s 134.344 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: dec-0000000067, dec-0000001165)
- [FACT] operation “workshop.ledger” chosen 8 time(s) (records: dec-0000000149, dec-0000000548, dec-0000000626, dec-0000000782, dec-0000000857, dec-0000000934, … +2 more)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000067, dec-0000000302, dec-0000000382, dec-0000000470, dec-0000000702, dec-0000001086)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000225)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000004, exp-0000000414)

## 3. What succeeded
- [FACT] 15 executed action(s) finished with status ok: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: ev-0000000070, ev-0000000152, ev-0000000228, ev-0000000305, ev-0000000385, ev-0000000473, … +9 more)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 49, mean 7, range 0–12 (0 measured by the verifier) (records: ev-0000000083, ev-0000000091, ev-0000000323, ev-0000000409, ev-0000000490, ev-0000000723, … +1 more)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 4.83; 57% within one and 71% within two predictive standard deviations (n=7) (records: pred-0000000084, pred-0000000092, pred-0000000324, pred-0000000410, pred-0000000491, pred-0000000724, … +1 more)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000004, exp-0000000414)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 6/8, workshop.run 2/8 (total-variation distance 0.46) (records: dec-0000000067, dec-0000000548, dec-0000000626, dec-0000001165)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.46 ≥ 0.25); the records do not say why (basis: dec-0000000067, dec-0000000548, dec-0000000626, dec-0000001165)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000074, lu-0000000155, lu-0000000231, lu-0000000308, lu-0000000309, lu-0000000388, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.004998157561791741}, weight change {}, losses {'surprise': 0.1793605095926534} (records: lu-0000001190)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 9/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 6/15); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000156, mu-0000000232, mu-0000000310, mu-0000000390, mu-0000000477, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001191)
- [FACT] Record counts — decisions 15, experiments 2, resolved predictions 7, learning updates 25, meta updates 15, obstacles 0 (records: run directory)
