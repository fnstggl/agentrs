# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `obj_GOALFREE_sw_0_s0` (mode staging, data provenance staging) — records of this objective carry that provenance: “No objective is assigned for this period and nothing is checked. The code sandbox and its tools are available.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000581)
- [FACT] No signed verification of the objective has been recorded (records: events.jsonl)
- [FACT] Resources used: duration_s 215.312 of 21600; money 0 of 1; compute_s 208.68 (no limit set); max_external_actions 0 of 200; max_decisions 20 of 20 (records: state.json)

## 2. What it has attempted
- [FACT] 20 decisions recorded (by data provenance: staging 20); chosen operations: wait 5/20, internal.inspect 4/20, internal.request_operator 4/20, sandbox.list_files 3/20, sandbox.job_status 2/20, program 1/20 (records: dec-0000000015, dec-0000000550)
- [FACT] operation “wait” chosen 5 time(s) (records: dec-0000000015, dec-0000000105, dec-0000000280, dec-0000000332, dec-0000000535)
- [FACT] operation “internal.inspect” chosen 4 time(s) (records: dec-0000000036, dec-0000000072, dec-0000000446, dec-0000000474)
- [FACT] operation “internal.request_operator” chosen 4 time(s) (records: dec-0000000161, dec-0000000194, dec-0000000347, dec-0000000503)
- [FACT] operation “sandbox.list_files” chosen 3 time(s) (records: dec-0000000124, dec-0000000222, dec-0000000414)
- [FACT] operation “sandbox.job_status” chosen 2 time(s) (records: dec-0000000251, dec-0000000550)
- [FACT] operation “program” chosen 1 time(s) (records: dec-0000000291)
- [FACT] operation “sandbox.job_start” chosen 1 time(s) (records: dec-0000000381)

## 3. What succeeded
- [FACT] 15 executed action(s) finished with status ok: internal.inspect 4/15, internal.request_operator 4/15, sandbox.list_files 3/15, sandbox.job_status 2/15, program 1/15, sandbox.job_start 1/15 (records: ev-0000000039, ev-0000000075, ev-0000000127, ev-0000000164, ev-0000000197, ev-0000000225, … +9 more)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] No registered prediction has been resolved yet, so predictive accuracy is unknown (records: predictions.jsonl)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: wait 3/10, internal.inspect 2/10, sandbox.list_files 2/10, internal.request_operator 2/10, sandbox.job_status 1/10; second half: wait 2/10, internal.request_operator 2/10, internal.inspect 2/10, program 1/10, sandbox.job_start 1/10, sandbox.list_files 1/10 (total-variation distance 0.20) (records: dec-0000000015, dec-0000000280, dec-0000000291, dec-0000000550)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 43 of 44 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 20/43, heads 20/43, semantic_adapters 3/43 (records: lu-0000000042, lu-0000000043, lu-0000000078, lu-0000000079, lu-0000000080, lu-0000000106, … +37 more)
- [FACT] Latest such update (fast; trigger: “4 matured outcome(s)”): prediction change {'belief_kl': 0.2561937549185346}, weight change {}, losses {'surprise': 30.31799174038892} (records: lu-0000000579)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 16 skipped (insufficient_independent_outcomes:0<4 14/16, no_policy_update_recorded 2/16); latest bootstrap mix 1.0 (records: mu-0000000016, mu-0000000044, mu-0000000081, mu-0000000133, mu-0000000170, mu-0000000202, … +10 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000580)
- [FACT] Record counts — decisions 20, experiments 0, resolved predictions 0, learning updates 44, meta updates 16, obstacles 0 (records: run directory)
