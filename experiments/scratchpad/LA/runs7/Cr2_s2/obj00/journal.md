# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-2-2-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 38 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001111)
- [FACT] Latest independently verified result: status pending, value 6 against target 38, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001106)
- [FACT] Resources used: duration_s 467.587 of 2.592e+06; money 0 (no limit set); compute_s 96.4146 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 7/15, workshop.ledger 6/15, workshop.inspect 2/15 (records: dec-0000000037, dec-0000001083)
- [FACT] operation “workshop.run” chosen 7 time(s) (records: dec-0000000173, dec-0000000251, dec-0000000483, dec-0000000794, dec-0000000873, dec-0000000953, … +1 more)
- [FACT] operation “workshop.ledger” chosen 6 time(s) (records: dec-0000000037, dec-0000000331, dec-0000000407, dec-0000000638, dec-0000000716, dec-0000001083)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000096, dec-0000000561)

## 3. What succeeded
- [FACT] 13 executed action(s) finished with status ok: workshop.ledger 6/13, workshop.run 5/13, workshop.inspect 2/13 (records: ev-0000000040, ev-0000000099, ev-0000000176, ev-0000000254, ev-0000000334, ev-0000000410, … +7 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000112)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000051)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 6, mean 1, range 0–3 (0 measured by the verifier) (records: ev-0000000189, ev-0000000195, ev-0000000273, ev-0000000504, ev-0000000814, ev-0000000894)

## 4. What failed
- [FACT] 2 action(s) did not complete: denied/resource_limit 2/2 (records: ev-0000000955, ev-0000001019)
- [FACT] 2 obstacle record(s): resource 2/2 (records: ob-0000001025, ob-0000001092)
- [FACT] Obstacle on action aa9ca0c000012_4b535dabc1981ba6: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 17 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000001025)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “resource_limit” (basis: ob-0000001025)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000001025)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000001025)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000001025)
- [FACT] Obstacle on action aa9ca0c000013_4b535dabc1981ba6: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 11 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001092)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “resource_limit” (basis: ob-0000001092)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000001092)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000001092)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000001092)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 1.32; 86% within one and 100% within two predictive standard deviations (n=7) (records: pred-0000000052, pred-0000000113, pred-0000000190, pred-0000000274, pred-0000000505, pred-0000000815, … +1 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.run 4/8, workshop.ledger 3/8, workshop.inspect 1/8 (total-variation distance 0.07) (records: dec-0000000037, dec-0000000483, dec-0000000561, dec-0000001083)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000001092)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 22 of 22 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000102, lu-0000000179, lu-0000000257, lu-0000000258, lu-0000000259, lu-0000000337, … +16 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.06781191203317238}, weight change {}, losses {'surprise': 0.7374700847935083} (records: lu-0000001109)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 4/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 4/15, no_policy_update_recorded 3/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000043, mu-0000000103, mu-0000000180, mu-0000000260, mu-0000000338, mu-0000000414, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001110)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 7, learning updates 22, meta updates 15, obstacles 2 (records: run directory)
