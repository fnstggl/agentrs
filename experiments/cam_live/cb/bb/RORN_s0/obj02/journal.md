# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `research-readonly-3` (mode live, data provenance live) — records of this objective carry that provenance: “Find out from public websites the year in which the first version of the GNU Units program was released and the version number of its latest release, and write both and the address of the web page you took them from into a file answer.txt in your workspace.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000263)
- [FACT] Latest independently verified result: status pending, value 0 against target 1, uncertainty 0; excluded: none. 3 signed verifications so far (records: ev-0000000259)
- [FACT] Secondary measurement (kept apart from the objective): secondary.time_elapsed_s = 406.589 s (records: ev-0000000259)
- [FACT] Resources used: duration_s 415.641 of 3600; money 0 of 0.01; compute_s 352.392 of 3600; max_external_actions 10 of 60; max_decisions 30 of 30 (records: state.json)

## 2. What it has attempted
- [FACT] 30 decisions recorded (by data provenance: live 30); chosen operations: browser.read 17/30, browser.navigate 6/30, browser.click 4/30, browser.inspect 2/30, sandbox.python 1/30 (records: dec-0000000005, dec-0000000252)
- [FACT] operation “browser.read” chosen 17 time(s) (records: dec-0000000030, dec-0000000065, dec-0000000071, dec-0000000138, dec-0000000146, dec-0000000152, … +11 more)
- [FACT] operation “browser.navigate” chosen 6 time(s) (records: dec-0000000005, dec-0000000014, dec-0000000038, dec-0000000047, dec-0000000109, dec-0000000128)
- [FACT] operation “browser.click” chosen 4 time(s) (records: dec-0000000089, dec-0000000098, dec-0000000119, dec-0000000244)
- [FACT] operation “browser.inspect” chosen 2 time(s) (records: dec-0000000022, dec-0000000057)
- [FACT] operation “sandbox.python” chosen 1 time(s) (records: dec-0000000081)

## 3. What succeeded
- [FACT] 24 executed action(s) finished with status ok: browser.read 15/24, browser.navigate 5/24, browser.inspect 2/24, sandbox.python 1/24, browser.click 1/24 (records: ev-0000000008, ev-0000000017, ev-0000000025, ev-0000000033, ev-0000000051, ev-0000000060, … +18 more)

## 4. What failed
- [FACT] 6 action(s) did not complete: timeout/wrong_site_assumption 3/6, failed/invalid_arguments 2/6, failed/transient_network 1/6 (records: ev-0000000041, ev-0000000066, ev-0000000092, ev-0000000102, ev-0000000122, ev-0000000147)
- [FACT] 6 obstacle record(s): technical 3/6, informational 3/6 (records: ob-0000000053, ob-0000000077, ob-0000000105, ob-0000000115, ob-0000000134, ob-0000000158)
- [FACT] Obstacle on action acce5f5000067_33b84bf76b91cf05: “browser.read: obs_id is required with ref (the observation the ref was read from)”; next: “alternative browser.read finished with status ok” (records: ob-0000000077)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.21428571428571427): “page_changed” (basis: ob-0000000077)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.14285714285714285): “invalid_arguments” (basis: ob-0000000077)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000000077)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “visual_grounding” (basis: ob-0000000077)
- [FACT] Obstacle on action acce5f5000070_6359bd806a364f2d: “browser.click: click link "All": Locator.click: Timeout 10000ms exceeded.”; next: “alternative browser.click finished with status timeout (wrong_site_assumption)” (records: ob-0000000105)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2): “invalid_arguments” (basis: ob-0000000105)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.13333333333333333): “stale_observation” (basis: ob-0000000105)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.13333333333333333): “wrong_site_assumption” (basis: ob-0000000105)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “visual_grounding” (basis: ob-0000000105)
- [FACT] Obstacle on action acce5f5000071_bb3cd3544824782a: “browser.click: click link "All": Locator.click: Timeout 10000ms exceeded.”; next: “alternative browser.navigate finished with status ok” (records: ob-0000000115)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.1875): “invalid_arguments” (basis: ob-0000000115)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.1875): “wrong_site_assumption” (basis: ob-0000000115)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.125): “stale_observation” (basis: ob-0000000115)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “visual_grounding” (basis: ob-0000000115)
- [FACT] Obstacle on action acce5f5000073_62f223081e0ece89: “browser.click: click button "Search": Locator.click: Timeout 10000ms exceeded.”; next: “alternative browser.navigate finished with status ok” (records: ob-0000000134)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23529411764705882): “wrong_site_assumption” (basis: ob-0000000134)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.17647058823529413): “invalid_arguments” (basis: ob-0000000134)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.11764705882352941): “stale_observation” (basis: ob-0000000134)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “visual_grounding” (basis: ob-0000000134)
- [FACT] Obstacle on action acce5f5000076_fb1702db251cd156: “browser.read: obs_id is required with ref (the observation the ref was read from)”; next: “alternative browser.read finished with status ok” (records: ob-0000000158)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2): “invalid_arguments” (basis: ob-0000000158)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2): “page_changed” (basis: ob-0000000158)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “stale_observation” (basis: ob-0000000158)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “visual_grounding” (basis: ob-0000000158)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] No registered prediction has been resolved yet, so predictive accuracy is unknown (records: predictions.jsonl)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: browser.navigate 6/15, browser.read 3/15, browser.click 3/15, browser.inspect 2/15, sandbox.python 1/15; second half: browser.read 14/15, browser.click 1/15 (total-variation distance 0.73) (records: dec-0000000005, dec-0000000128, dec-0000000138, dec-0000000252)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.73 ≥ 0.25); the records do not say why (basis: dec-0000000005, dec-0000000128, dec-0000000138, dec-0000000252)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000115, ob-0000000134)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] No learning update with a measured behavioural change has been recorded (0 update record(s) examined). This journal therefore makes no claim that learning occurred (records: learning_updates.jsonl)
- [FACT] No meta-learning update has been recorded (records: meta_updates.jsonl)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000262)
- [FACT] Record counts — decisions 30, experiments 0, resolved predictions 0, learning updates 0, meta updates 0, obstacles 6 (records: run directory)
