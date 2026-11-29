# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `research-readonly-4` (mode live, data provenance live) — records of this objective carry that provenance: “Find out from public websites the length in kilometres of the longest river that flows through the capital city of Slovenia, and write the river's name, the length and the address of the web page you took them from into a file answer.txt in your workspace.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000278)
- [FACT] Latest independently verified result: status pending, value 0 against target 1, uncertainty 0; excluded: none. 4 signed verifications so far (records: ev-0000000274)
- [FACT] Secondary measurement (kept apart from the objective): secondary.time_elapsed_s = 864.252 s (records: ev-0000000274)
- [FACT] Resources used: duration_s 874.312 of 3600; money 0 of 0.01; compute_s 485.79 of 3600; max_external_actions 13 of 60; max_decisions 30 of 30 (records: state.json)

## 2. What it has attempted
- [FACT] 30 decisions recorded (by data provenance: live 30); chosen operations: browser.click 12/30, browser.read 8/30, browser.scroll 4/30, browser.navigate 2/30, browser.inspect 2/30, sandbox.shell 1/30 (records: dec-0000000005, dec-0000000267)
- [FACT] operation “browser.click” chosen 12 time(s) (records: dec-0000000067, dec-0000000073, dec-0000000084, dec-0000000102, dec-0000000118, dec-0000000127, … +6 more)
- [FACT] operation “browser.read” chosen 8 time(s) (records: dec-0000000026, dec-0000000042, dec-0000000094, dec-0000000110, dec-0000000183, dec-0000000207, … +2 more)
- [FACT] operation “browser.scroll” chosen 4 time(s) (records: dec-0000000191, dec-0000000199, dec-0000000224, dec-0000000267)
- [FACT] operation “browser.navigate” chosen 2 time(s) (records: dec-0000000018, dec-0000000034)
- [FACT] operation “browser.inspect” chosen 2 time(s) (records: dec-0000000057, dec-0000000258)
- [FACT] operation “sandbox.shell” chosen 1 time(s) (records: dec-0000000005)
- [FACT] operation “sandbox.python” chosen 1 time(s) (records: dec-0000000050)

## 3. What succeeded
- [FACT] 21 executed action(s) finished with status ok: browser.read 8/21, browser.click 4/21, browser.scroll 4/21, browser.navigate 2/21, browser.inspect 2/21, sandbox.shell 1/21 (records: ev-0000000008, ev-0000000021, ev-0000000029, ev-0000000037, ev-0000000045, ev-0000000061, … +15 more)

## 4. What failed
- [FACT] 9 action(s) did not complete: timeout/wrong_site_assumption 5/9, failed/invalid_arguments 2/9, denied/missing_permission 1/9, failed/stale_observation 1/9 (records: ev-0000000052, ev-0000000068, ev-0000000077, ev-0000000121, ev-0000000131, ev-0000000142, … +3 more)
- [FACT] 9 obstacle record(s): informational 5/9, technical 3/9, permission 1/9 (records: ob-0000000063, ob-0000000080, ob-0000000090, ob-0000000134, ob-0000000145, ob-0000000158, … +3 more)
- [FACT] Obstacle on action acce5f5000104_4cae3e4a4adfef59: “browser.click: click link "Jump to content": Locator.click: Timeout 10000ms exceeded.”; next: “alternative browser.click finished with status timeout (wrong_site_assumption)” (records: ob-0000000145)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2857142857142857): “wrong_site_assumption” (basis: ob-0000000145)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.19047619047619047): “invalid_arguments” (basis: ob-0000000145)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.14285714285714285): “stale_observation” (basis: ob-0000000145)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “visual_grounding” (basis: ob-0000000145)
- [FACT] Obstacle on action acce5f5000105_42d1bfd3288e8553: “browser.click: click link "Jump to content": Locator.click: Timeout 10000ms exceeded.”; next: “alternative browser.click finished with status timeout (wrong_site_assumption)” (records: ob-0000000158)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3181818181818182): “wrong_site_assumption” (basis: ob-0000000158)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.18181818181818182): “invalid_arguments” (basis: ob-0000000158)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.13636363636363635): “stale_observation” (basis: ob-0000000158)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “visual_grounding” (basis: ob-0000000158)
- [FACT] Obstacle on action acce5f5000106_b7fdc01368ddef85: “browser.click: click link "Jump to content": Locator.click: Timeout 10000ms exceeded.”; next: “alternative browser.click finished with status timeout (wrong_site_assumption)” (records: ob-0000000169)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.34782608695652173): “wrong_site_assumption” (basis: ob-0000000169)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.17391304347826086): “invalid_arguments” (basis: ob-0000000169)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.13043478260869565): “stale_observation” (basis: ob-0000000169)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “visual_grounding” (basis: ob-0000000169)
- [FACT] Obstacle on action acce5f5000107_33939311a4f8be81: “browser.click: click link "Jump to content": Locator.click: Timeout 10000ms exceeded.”; next: “alternative browser.click finished with status ok” (records: ob-0000000179)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.375): “wrong_site_assumption” (basis: ob-0000000179)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “invalid_arguments” (basis: ob-0000000179)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.125): “stale_observation” (basis: ob-0000000179)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “visual_grounding” (basis: ob-0000000179)
- [FACT] Obstacle on action acce5f5000113_c4c4b9daf7c99d00: “browser.click: 2 elements match role+name (link "Ljubljanica"): give nth or use a ref”; next: “alternative browser.scroll finished with status ok” (records: ob-0000000230)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.36): “wrong_site_assumption” (basis: ob-0000000230)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2): “invalid_arguments” (basis: ob-0000000230)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.12): “stale_observation” (basis: ob-0000000230)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.04): “visual_grounding” (basis: ob-0000000230)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] No registered prediction has been resolved yet, so predictive accuracy is unknown (records: predictions.jsonl)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: browser.click 6/15, browser.read 4/15, browser.navigate 2/15, sandbox.shell 1/15, sandbox.python 1/15, browser.inspect 1/15; second half: browser.click 6/15, browser.read 4/15, browser.scroll 4/15, browser.inspect 1/15 (total-variation distance 0.27) (records: dec-0000000005, dec-0000000127, dec-0000000138, dec-0000000267)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.27 ≥ 0.25); the records do not say why (basis: dec-0000000005, dec-0000000127, dec-0000000138, dec-0000000267)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000063, ob-0000000230)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] No learning update with a measured behavioural change has been recorded (0 update record(s) examined). This journal therefore makes no claim that learning occurred (records: learning_updates.jsonl)
- [FACT] No meta-learning update has been recorded (records: meta_updates.jsonl)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000000277)
- [FACT] Record counts — decisions 30, experiments 0, resolved predictions 0, learning updates 0, meta updates 0, obstacles 9 (records: run directory)
