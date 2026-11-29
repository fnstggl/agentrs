# CAM Live research journal — run obj0

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `o` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 53 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000279)
- [FACT] Latest independently verified result: status pending, value 28 against target 53, uncertainty 0; excluded: none. 9 signed verifications so far (records: ev-0000000273)
- [FACT] Resources used: duration_s 525.008 of 2.592e+06; money 0 (no limit set); compute_s 44.6779 (no limit set); max_external_actions 0 (no limit set); max_decisions 8 of 8 (records: state.json)

## 2. What it has attempted
- [FACT] 8 decisions recorded (by data provenance: staging 8); chosen operations: workshop.run 8/8 (records: dec-0000000017, dec-0000000255)
- [FACT] operation “workshop.run” chosen 8 time(s) (records: dec-0000000017, dec-0000000049, dec-0000000082, dec-0000000116, dec-0000000152, dec-0000000186, … +2 more)

## 3. What succeeded
- [FACT] 8 executed action(s) finished with status ok: workshop.run 8/8 (records: ev-0000000020, ev-0000000052, ev-0000000085, ev-0000000119, ev-0000000155, ev-0000000189, … +2 more)
- [FACT] 9 delayed outcome(s) matured for “workshop.run” actions: total 28, mean 3.11, range 0–10 (0 measured by the verifier) (records: ev-0000000027, ev-0000000057, ev-0000000090, ev-0000000126, ev-0000000160, ev-0000000195, … +3 more)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 3.28; 62% within one and 62% within two predictive standard deviations (n=8) (records: pred-0000000028, pred-0000000091, pred-0000000127, pred-0000000161, pred-0000000196, pred-0000000230, … +2 more)

## 6. How its approach changed
- [FACT] Only 8 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 13 of 13 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 5/10, heads 5/10 (records: lu-0000000055, lu-0000000088, lu-0000000122, lu-0000000123, lu-0000000124, lu-0000000158, … +7 more)
- [FACT] Latest such update (fast; trigger: “3 matured outcome(s)”): prediction change {'belief_kl': 3.5229553033943506}, weight change {}, losses {'surprise': 8.625363647384274} (records: lu-0000000276)
- [FACT] Mean absolute error of resolved predictions: 1.09 over the earlier half, 5.47 over the later half (records: pred-0000000028, pred-0000000091, pred-0000000127, pred-0000000196, pred-0000000230, pred-0000000266)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 9 skipped (no_policy_update_recorded 3/9, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 3/9, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/9); latest bootstrap mix 1.0 (records: mu-0000000023, mu-0000000056, mu-0000000089, mu-0000000125, mu-0000000159, mu-0000000194, … +3 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000278)
- [FACT] Record counts — decisions 8, experiments 0, resolved predictions 8, learning updates 13, meta updates 9, obstacles 0 (records: run directory)
