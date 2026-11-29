# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `research-readonly-4` (mode live, data provenance live) — records of this objective carry that provenance: “Find out from public websites the length in kilometres of the longest river that flows through the capital city of Slovenia, and write the river's name, the length and the address of the web page you took them from into a file answer.txt in your workspace.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000225)
- [FACT] Latest independently verified result: status pending, value 0 against target 1, uncertainty 0; excluded: none. 3 signed verifications so far (records: ev-0000000221)
- [FACT] Secondary measurement (kept apart from the objective): secondary.time_elapsed_s = 1102.92 s (records: ev-0000000221)
- [FACT] Resources used: duration_s 1113.4 of 3600; money 0 of 0.01; compute_s 154.102 of 3600; max_external_actions 0 of 60; max_decisions 30 of 30 (records: state.json)

## 2. What it has attempted
- [FACT] 30 decisions recorded (by data provenance: live 30); chosen operations: browser.open_tab 13/30, browser.close_session 8/30, internal.note 3/30, browser.navigate 3/30, browser.close_tab 2/30, sandbox.write_file 1/30 (records: dec-0000000006, dec-0000000215)
- [FACT] operation “browser.open_tab” chosen 13 time(s) (records: dec-0000000019, dec-0000000026, dec-0000000040, dec-0000000047, dec-0000000070, dec-0000000075, … +7 more)
- [FACT] operation “browser.close_session” chosen 8 time(s) (records: dec-0000000131, dec-0000000138, dec-0000000145, dec-0000000152, dec-0000000159, dec-0000000166, … +2 more)
- [FACT] operation “internal.note” chosen 3 time(s) (records: dec-0000000006, dec-0000000054, dec-0000000089)
- [FACT] operation “browser.navigate” chosen 3 time(s) (records: dec-0000000014, dec-0000000033, dec-0000000208)
- [FACT] operation “browser.close_tab” chosen 2 time(s) (records: dec-0000000196, dec-0000000201)
- [FACT] operation “sandbox.write_file” chosen 1 time(s) (records: dec-0000000187)

## 3. What succeeded
- [FACT] 4 executed action(s) finished with status ok: internal.note 3/4, sandbox.write_file 1/4 (records: ev-0000000009, ev-0000000058, ev-0000000093, ev-0000000191)

## 4. What failed
- [FACT] 26 action(s) did not complete: failed/invalid_arguments 26/26 (records: ev-0000000015, ev-0000000021, ev-0000000028, ev-0000000035, ev-0000000042, ev-0000000049, … +20 more)
- [FACT] 26 obstacle record(s): technical 26/26 (records: ob-0000000023, ob-0000000030, ob-0000000037, ob-0000000044, ob-0000000051, ob-0000000060, … +20 more)
- [FACT] Obstacle on action acce5f5000114_f5efb6bffe9f01aa: “browser.close_session: unknown or unauthorized session 's1'”; next: “alternative sandbox.write_file finished with status ok” (records: ob-0000000193)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5): “invalid_arguments” (basis: ob-0000000193)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “stale_observation” (basis: ob-0000000193)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “visual_grounding” (basis: ob-0000000193)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “page_changed” (basis: ob-0000000193)
- [FACT] Obstacle on action acce5f5000116_7b8333fb193fd9ca: “browser.close_tab: unknown or unauthorized session 's1'”; next: “alternative browser.close_tab finished with status failed (invalid_arguments)” (records: ob-0000000205)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “invalid_arguments” (basis: ob-0000000205)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000205)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000205)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “page_changed” (basis: ob-0000000205)
- [FACT] Obstacle on action acce5f5000117_7b8333fb193fd9ca: “browser.close_tab: unknown or unauthorized session 's1'”; next: “alternative browser.navigate finished with status failed (invalid_arguments)” (records: ob-0000000212)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “invalid_arguments” (basis: ob-0000000212)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000212)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000212)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “page_changed” (basis: ob-0000000212)
- [FACT] Obstacle on action acce5f5000118_4b67af6e81190967: “browser.navigate: unknown or unauthorized session 's1'”; next: “alternative browser.open_tab finished with status failed (invalid_arguments)” (records: ob-0000000219)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.56): “invalid_arguments” (basis: ob-0000000219)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08): “wrong_site_assumption” (basis: ob-0000000219)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “stale_observation” (basis: ob-0000000219)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “visual_grounding” (basis: ob-0000000219)
- [FACT] Obstacle on action acce5f5000119_4e8fa12246643be8: “browser.open_tab: unknown or unauthorized session 's1'” (records: ob-0000000218)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.696969696969697): “invalid_arguments” (basis: ob-0000000218)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.030303030303030304): “stale_observation” (basis: ob-0000000218)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.030303030303030304): “visual_grounding” (basis: ob-0000000218)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.030303030303030304): “page_changed” (basis: ob-0000000218)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] No registered prediction has been resolved yet, so predictive accuracy is unknown (records: predictions.jsonl)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000000218)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: browser.open_tab 10/15, internal.note 3/15, browser.navigate 2/15; second half: browser.close_session 8/15, browser.open_tab 3/15, browser.close_tab 2/15, sandbox.write_file 1/15, browser.navigate 1/15 (total-variation distance 0.73) (records: dec-0000000006, dec-0000000110, dec-0000000117, dec-0000000215)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.73 ≥ 0.25); the records do not say why (basis: dec-0000000006, dec-0000000110, dec-0000000117, dec-0000000215)
- [FACT] After 9 obstacle(s) the next chosen action used a different operation (records: ob-0000000023, ob-0000000037, ob-0000000044, ob-0000000060, ob-0000000095, ob-0000000135, … +3 more)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] No learning update with a measured behavioural change has been recorded (0 update record(s) examined). This journal therefore makes no claim that learning occurred (records: learning_updates.jsonl)
- [FACT] No meta-learning update has been recorded (records: meta_updates.jsonl)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000000224)
- [FACT] Record counts — decisions 30, experiments 0, resolved predictions 0, learning updates 0, meta updates 0, obstacles 26 (records: run directory)
