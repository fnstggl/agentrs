# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 34 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000364)
- [FACT] Latest independently verified result: status pending, value 0 against target 34, uncertainty 0; excluded: none. 7 signed verifications so far (records: ev-0000000359)
- [FACT] Resources used: duration_s 301.258 of 2.592e+06; money 0 (no limit set); compute_s 39.8968 (no limit set); max_external_actions 0 (no limit set); max_decisions 5 of 5 (records: state.json)

## 2. What it has attempted
- [FACT] 5 decisions recorded (by data provenance: staging 5); chosen operations: workshop.run 4/5, workshop.inspect 1/5 (records: dec-0000000037, dec-0000000328)
- [FACT] operation “workshop.run” chosen 4 time(s) (records: dec-0000000037, dec-0000000170, dec-0000000247, dec-0000000328)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000096)

## 3. What succeeded
- [FACT] 5 executed action(s) finished with status ok: workshop.run 4/5, workshop.inspect 1/5 (records: ev-0000000040, ev-0000000099, ev-0000000173, ev-0000000250, ev-0000000331)
- [FACT] 5 delayed outcome(s) matured for “workshop.run” actions: total 10, mean 2, range 0–4 (0 measured by the verifier) (records: ev-0000000052, ev-0000000104, ev-0000000257, ev-0000000336, ev-0000000357)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 4 registered prediction(s) have been resolved; mean absolute error 1.39; 100% within one and 100% within two predictive standard deviations (n=4) (records: pred-0000000053, pred-0000000258, pred-0000000337, pred-0000000358)

## 6. How its approach changed
- [FACT] Only 5 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 8 of 8 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 2/4, heads 2/4 (records: lu-0000000102, lu-0000000176, lu-0000000253, lu-0000000254, lu-0000000255, lu-0000000334, … +2 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.06239525771171173}, weight change {}, losses {'surprise': 1.5827448971898739} (records: lu-0000000362)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 5 skipped (no_policy_update_recorded 3/5, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 2/5); latest bootstrap mix 1.0 (records: mu-0000000043, mu-0000000103, mu-0000000177, mu-0000000256, mu-0000000335)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000000363)
- [FACT] Record counts — decisions 5, experiments 0, resolved predictions 4, learning updates 8, meta updates 5, obstacles 0 (records: run directory)
