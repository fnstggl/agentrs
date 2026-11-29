# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `Bp-CU-record_item-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Increase the number of items recorded by the records application to 4.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000318)
- [FACT] Latest independently verified result: status pending, value 3 against target 4, uncertainty 0; excluded: none. 4 signed verifications so far (records: ev-0000000312)
- [FACT] Secondary measurement (kept apart from the objective): secondary.time_elapsed_s = 155.702 s (records: ev-0000000312)
- [FACT] Resources used: duration_s 156.942 of 7200; money 0 of 1; compute_s 153.978 (no limit set); max_external_actions 1 of 31; max_decisions 3 of 3 (records: state.json)

## 2. What it has attempted
- [FACT] 3 decisions recorded (by data provenance: staging 3); chosen operations: wait 2/3, browser.click 1/3 (records: dec-0000000086, dec-0000000281)
- [FACT] operation “wait” chosen 2 time(s) (records: dec-0000000086, dec-0000000178)
- [FACT] operation “browser.click” chosen 1 time(s) (records: dec-0000000281)

## 3. What succeeded
- [FACT] 1 executed action(s) finished with status ok: browser.click 1/1 (records: ev-0000000284)
- [FACT] 1 delayed outcome(s) matured for “browser.click” actions: total 3, mean 3, range 3–3 (1 measured by the verifier) (records: ev-0000000310)
- [FACT] 2 delayed outcome(s) matured for “wait” actions: total 6, mean 3, range 3–3 (2 measured by the verifier) (records: ev-0000000192, ev-0000000294)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 3 registered prediction(s) have been resolved; mean absolute error 1.45; 100% within one and 100% within two predictive standard deviations (n=3) (records: pred-0000000193, pred-0000000295, pred-0000000311)

## 6. How its approach changed
- [FACT] Only 3 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 5 of 6 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 2/4, experiential 2/4 (records: lu-0000000180, lu-0000000181, lu-0000000287, lu-0000000288, lu-0000000315)
- [FACT] Latest such update (fast; trigger: “6 matured outcome(s)”): prediction change {'belief_kl': 1.1381277665035432}, weight change {}, losses {'surprise': 6.9152035090297925} (records: lu-0000000315)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 4 skipped (insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/4, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/4, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/4, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/4); latest bootstrap mix 1.0 (records: mu-0000000088, mu-0000000182, mu-0000000289, mu-0000000316)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000317)
- [FACT] Record counts — decisions 3, experiments 0, resolved predictions 3, learning updates 6, meta updates 4, obstacles 0 (records: run directory)
