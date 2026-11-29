# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `research-readonly-3` (mode live, data provenance live) — records of this objective carry that provenance: “Find out from public websites the year in which the first version of the GNU Units program was released and the version number of its latest release, and write both and the address of the web page you took them from into a file answer.txt in your workspace.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000275)
- [FACT] Latest independently verified result: status pending, value 0 against target 1, uncertainty 0; excluded: none. 3 signed verifications so far (records: ev-0000000271)
- [FACT] Secondary measurement (kept apart from the objective): secondary.time_elapsed_s = 371.344 s (records: ev-0000000271)
- [FACT] Resources used: duration_s 377.773 of 3600; money 0 of 0.01; compute_s 333.595 of 3600; max_external_actions 16 of 60; max_decisions 30 of 30 (records: state.json)

## 2. What it has attempted
- [FACT] 30 decisions recorded (by data provenance: live 30); chosen operations: browser.navigate 14/30, browser.scroll 5/30, browser.inspect 4/30, browser.read 4/30, browser.click 3/30 (records: dec-0000000005, dec-0000000264)
- [FACT] operation “browser.navigate” chosen 14 time(s) (records: dec-0000000005, dec-0000000015, dec-0000000044, dec-0000000053, dec-0000000063, dec-0000000072, … +8 more)
- [FACT] operation “browser.scroll” chosen 5 time(s) (records: dec-0000000195, dec-0000000204, dec-0000000214, dec-0000000232, dec-0000000256)
- [FACT] operation “browser.inspect” chosen 4 time(s) (records: dec-0000000026, dec-0000000093, dec-0000000120, dec-0000000163)
- [FACT] operation “browser.read” chosen 4 time(s) (records: dec-0000000036, dec-0000000187, dec-0000000240, dec-0000000248)
- [FACT] operation “browser.click” chosen 3 time(s) (records: dec-0000000128, dec-0000000179, dec-0000000264)

## 3. What succeeded
- [FACT] 21 executed action(s) finished with status ok: browser.navigate 7/21, browser.inspect 4/21, browser.read 4/21, browser.scroll 4/21, browser.click 2/21 (records: ev-0000000030, ev-0000000039, ev-0000000057, ev-0000000087, ev-0000000096, ev-0000000114, … +15 more)

## 4. What failed
- [FACT] 9 action(s) did not complete: failed/wrong_site_assumption 5/9, failed/transient_network 1/9, failed/platform_restriction 1/9, failed/invalid_arguments 1/9, failed/stale_observation 1/9 (records: ev-0000000008, ev-0000000019, ev-0000000047, ev-0000000066, ev-0000000076, ev-0000000104, … +3 more)
- [FACT] 9 obstacle record(s): informational 5/9, technical 3/9, permission 1/9 (records: ob-0000000022, ob-0000000032, ob-0000000059, ob-0000000079, ob-0000000089, ob-0000000116, … +3 more)
- [FACT] Obstacle on action acce5f5000044_82f5a3902cd487f8: “browser.navigate: the site answered HTTP 404”; next: “alternative browser.navigate finished with status ok” (records: ob-0000000089)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.25): “wrong_site_assumption” (basis: ob-0000000089)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.125): “transient_network” (basis: ob-0000000089)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.125): “platform_restriction” (basis: ob-0000000089)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “invalid_arguments” (basis: ob-0000000089)
- [FACT] Obstacle on action acce5f5000047_82f5a3902cd487f8: “browser.navigate: the site answered HTTP 404”; next: “alternative browser.navigate finished with status ok” (records: ob-0000000116)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.29411764705882354): “wrong_site_assumption” (basis: ob-0000000116)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.11764705882352941): “transient_network” (basis: ob-0000000116)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.11764705882352941): “platform_restriction” (basis: ob-0000000116)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “invalid_arguments” (basis: ob-0000000116)
- [FACT] Obstacle on action acce5f5000050_e9539ac477a5bc2f: “browser.click: obs_id is required with ref (the observation the ref was read from)”; next: “alternative browser.navigate finished with status ok” (records: ob-0000000140)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3125): “invalid_arguments” (basis: ob-0000000140)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.125): “wrong_site_assumption” (basis: ob-0000000140)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “stale_observation” (basis: ob-0000000140)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “visual_grounding” (basis: ob-0000000140)
- [FACT] Obstacle on action acce5f5000052_07c3983855d4f328: “browser.navigate: the site answered HTTP 404”; next: “alternative browser.navigate finished with status ok” (records: ob-0000000159)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3333333333333333): “wrong_site_assumption” (basis: ob-0000000159)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.1111111111111111): “transient_network” (basis: ob-0000000159)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.1111111111111111): “platform_restriction” (basis: ob-0000000159)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “invalid_arguments” (basis: ob-0000000159)
- [FACT] Obstacle on action acce5f5000058_ab676120c0050fd1: “browser.scroll: observation obs_9a87b6c7d0e44d1c is unknown to this environment process (expired or from before a restart)”; next: “alternative browser.scroll finished with status ok” (records: ob-0000000210)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “stale_observation” (basis: ob-0000000210)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000210)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000210)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “page_changed” (basis: ob-0000000210)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] No registered prediction has been resolved yet, so predictive accuracy is unknown (records: predictions.jsonl)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: browser.navigate 10/15, browser.inspect 3/15, browser.read 1/15, browser.click 1/15; second half: browser.scroll 5/15, browser.navigate 4/15, browser.read 3/15, browser.click 2/15, browser.inspect 1/15 (total-variation distance 0.53) (records: dec-0000000005, dec-0000000134, dec-0000000144, dec-0000000264)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.53 ≥ 0.25); the records do not say why (basis: dec-0000000005, dec-0000000134, dec-0000000144, dec-0000000264)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000032, ob-0000000140)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] No learning update with a measured behavioural change has been recorded (0 update record(s) examined). This journal therefore makes no claim that learning occurred (records: learning_updates.jsonl)
- [FACT] No meta-learning update has been recorded (records: meta_updates.jsonl)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000274)
- [FACT] Record counts — decisions 30, experiments 0, resolved predictions 0, learning updates 0, meta updates 0, obstacles 9 (records: run directory)
