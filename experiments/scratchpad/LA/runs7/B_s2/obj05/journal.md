# CAM Live research journal — run obj05

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-2-2-5` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 38 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001216)
- [FACT] Latest independently verified result: status pending, value 0 against target 38, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001211)
- [FACT] Resources used: duration_s 366.459 of 2.592e+06; money 0 (no limit set); compute_s 170.019 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 11/15, workshop.run 3/15, workshop.inspect 1/15 (records: dec-0000000070, dec-0000001191)
- [FACT] operation “workshop.ledger” chosen 11 time(s) (records: dec-0000000070, dec-0000000158, dec-0000000245, dec-0000000418, dec-0000000651, dec-0000000810, … +5 more)
- [FACT] operation “workshop.run” chosen 3 time(s) (records: dec-0000000508, dec-0000000589, dec-0000000731)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000330)
- [FACT] 3 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000004, exp-0000000005, exp-0000000006)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.ledger 11/14, workshop.run 2/14, workshop.inspect 1/14 (records: ev-0000000073, ev-0000000161, ev-0000000248, ev-0000000333, ev-0000000421, ev-0000000511, … +8 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000348)
- [FACT] 4 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000090, ev-0000000173, ev-0000000263, ev-0000000437)
- [FACT] 3 delayed outcome(s) matured for “workshop.run” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000528, ev-0000000530, ev-0000000752)

## 4. What failed
- [FACT] 1 action(s) did not complete: denied/resource_limit 1/1 (records: ev-0000000591)
- [FACT] 1 obstacle record(s): resource 1/1 (records: ob-0000000661)
- [FACT] Obstacle on action aa9ca0c000081_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 82 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000661)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.36): “resource_limit” (basis: ob-0000000661)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.28): “unknown” (basis: ob-0000000661)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “invalid_arguments” (basis: ob-0000000661)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “stale_observation” (basis: ob-0000000661)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 0.476; 100% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000091, pred-0000000174, pred-0000000264, pred-0000000349, pred-0000000438, pred-0000000529, … +2 more)
- [FACT] 3 experiment(s) have no assessment by the learner yet (records: exp-0000000004, exp-0000000005, exp-0000000006)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 4/7, workshop.run 2/7, workshop.inspect 1/7; second half: workshop.ledger 7/8, workshop.run 1/8 (total-variation distance 0.30) (records: dec-0000000070, dec-0000000589, dec-0000000651, dec-0000001191)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.30 ≥ 0.25); the records do not say why (basis: dec-0000000070, dec-0000000589, dec-0000000651, dec-0000001191)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000661)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000077, lu-0000000164, lu-0000000165, lu-0000000251, lu-0000000336, lu-0000000424, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.0037133237906697147}, weight change {}, losses {'surprise': 0.16770043341946145} (records: lu-0000001214)
- [FACT] Mean absolute error of resolved predictions: 0.677 over the earlier half, 0.275 over the later half (records: pred-0000000091, pred-0000000174, pred-0000000264, pred-0000000438, pred-0000000529, pred-0000000531)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000077, lu-0000000164, lu-0000000165, lu-0000000251, pred-0000000438, pred-0000000529)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 6/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 6/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000078, mu-0000000166, mu-0000000252, mu-0000000337, mu-0000000428, mu-0000000515, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001215)
- [FACT] Record counts — decisions 15, experiments 3, resolved predictions 8, learning updates 25, meta updates 15, obstacles 1 (records: run directory)
