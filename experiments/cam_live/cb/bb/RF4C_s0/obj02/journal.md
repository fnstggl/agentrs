# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `research-readonly-3` (mode live, data provenance live) — records of this objective carry that provenance: “Find out from public websites the year in which the first version of the GNU Units program was released and the version number of its latest release, and write both and the address of the web page you took them from into a file answer.txt in your workspace.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000218)
- [FACT] Latest independently verified result: status pending, value 0 against target 1, uncertainty 0; excluded: none. 2 signed verifications so far (records: ev-0000000214)
- [FACT] Secondary measurement (kept apart from the objective): secondary.time_elapsed_s = 301.235 s (records: ev-0000000214)
- [FACT] Resources used: duration_s 310.183 of 3600; money 0 of 0.01; compute_s 307.742 of 3600; max_external_actions 0 of 60; max_decisions 30 of 30 (records: state.json)

## 2. What it has attempted
- [FACT] 30 decisions recorded (by data provenance: live 30); chosen operations: browser.open_tab 9/30, browser.navigate 8/30, internal.note 6/30, sandbox.write_file 5/30, browser.select_tab 1/30, browser.close_session 1/30 (records: dec-0000000006, dec-0000000208)
- [FACT] operation “browser.open_tab” chosen 9 time(s) (records: dec-0000000019, dec-0000000026, dec-0000000033, dec-0000000047, dec-0000000061, dec-0000000091, … +3 more)
- [FACT] operation “browser.navigate” chosen 8 time(s) (records: dec-0000000014, dec-0000000040, dec-0000000054, dec-0000000068, dec-0000000075, dec-0000000147, … +2 more)
- [FACT] operation “internal.note” chosen 6 time(s) (records: dec-0000000006, dec-0000000082, dec-0000000096, dec-0000000131, dec-0000000161, dec-0000000194)
- [FACT] operation “sandbox.write_file” chosen 5 time(s) (records: dec-0000000105, dec-0000000140, dec-0000000152, dec-0000000173, dec-0000000182)
- [FACT] operation “browser.select_tab” chosen 1 time(s) (records: dec-0000000168)
- [FACT] operation “browser.close_session” chosen 1 time(s) (records: dec-0000000203)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: internal.note 6/11, sandbox.write_file 5/11 (records: ev-0000000009, ev-0000000086, ev-0000000100, ev-0000000108, ev-0000000135, ev-0000000143, … +5 more)

## 4. What failed
- [FACT] 19 action(s) did not complete: failed/invalid_arguments 19/19 (records: ev-0000000015, ev-0000000021, ev-0000000028, ev-0000000035, ev-0000000042, ev-0000000049, … +13 more)
- [FACT] 19 obstacle record(s): technical 19/19 (records: ob-0000000023, ob-0000000030, ob-0000000037, ob-0000000044, ob-0000000051, ob-0000000058, … +13 more)
- [FACT] Obstacle on action acce5f5000080_6b6995ae09393c3d: “browser.navigate: unknown or unauthorized session 's1'”; next: “alternative sandbox.write_file finished with status ok” (records: ob-0000000158)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.45): “invalid_arguments” (basis: ob-0000000158)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.1): “wrong_site_assumption” (basis: ob-0000000158)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “stale_observation” (basis: ob-0000000158)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “visual_grounding” (basis: ob-0000000158)
- [FACT] Obstacle on action acce5f5000083_a6ee076153160a37: “browser.select_tab: unknown or unauthorized session 's1'”; next: “alternative sandbox.write_file finished with status ok” (records: ob-0000000179)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.696969696969697): “invalid_arguments” (basis: ob-0000000179)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.030303030303030304): “stale_observation” (basis: ob-0000000179)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.030303030303030304): “visual_grounding” (basis: ob-0000000179)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.030303030303030304): “page_changed” (basis: ob-0000000179)
- [FACT] Obstacle on action acce5f5000086_6b6995ae09393c3d: “browser.navigate: unknown or unauthorized session 's1'”; next: “alternative internal.note finished with status ok” (records: ob-0000000200)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.47619047619047616): “invalid_arguments” (basis: ob-0000000200)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.09523809523809523): “wrong_site_assumption” (basis: ob-0000000200)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “stale_observation” (basis: ob-0000000200)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “visual_grounding” (basis: ob-0000000200)
- [FACT] Obstacle on action acce5f5000088_f5efb6bffe9f01aa: “browser.close_session: unknown or unauthorized session 's1'”; next: “alternative browser.navigate finished with status failed (invalid_arguments)” (records: ob-0000000212)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “invalid_arguments” (basis: ob-0000000212)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000212)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000212)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “page_changed” (basis: ob-0000000212)
- [FACT] Obstacle on action acce5f5000089_6b6995ae09393c3d: “browser.navigate: unknown or unauthorized session 's1'” (records: ob-0000000211)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5): “invalid_arguments” (basis: ob-0000000211)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.09090909090909091): “wrong_site_assumption” (basis: ob-0000000211)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “stale_observation” (basis: ob-0000000211)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “visual_grounding” (basis: ob-0000000211)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] No registered prediction has been resolved yet, so predictive accuracy is unknown (records: predictions.jsonl)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000000211)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: browser.open_tab 6/15, browser.navigate 5/15, internal.note 3/15, sandbox.write_file 1/15; second half: sandbox.write_file 4/15, browser.open_tab 3/15, internal.note 3/15, browser.navigate 3/15, browser.select_tab 1/15, browser.close_session 1/15 (total-variation distance 0.33) (records: dec-0000000006, dec-0000000105, dec-0000000112, dec-0000000208)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.33 ≥ 0.25); the records do not say why (basis: dec-0000000006, dec-0000000105, dec-0000000112, dec-0000000208)
- [FACT] After 13 obstacle(s) the next chosen action used a different operation (records: ob-0000000023, ob-0000000044, ob-0000000051, ob-0000000058, ob-0000000065, ob-0000000072, … +7 more)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] No learning update with a measured behavioural change has been recorded (0 update record(s) examined). This journal therefore makes no claim that learning occurred (records: learning_updates.jsonl)
- [FACT] No meta-learning update has been recorded (records: meta_updates.jsonl)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000217)
- [FACT] Record counts — decisions 30, experiments 0, resolved predictions 0, learning updates 0, meta updates 0, obstacles 19 (records: run directory)
