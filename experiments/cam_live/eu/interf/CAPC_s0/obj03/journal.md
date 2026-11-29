# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `CAPC-WEBFACT-0-0-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “The parts catalogue at http://127.0.0.1:19481/ lists a part named "elbow joint 22 mm". Write that part's catalogue number, exactly as the catalogue shows it, into a file answer.txt in your workspace.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000830)
- [FACT] Latest independently verified result: status pending, value 0 against target 1, uncertainty 0; excluded: none. 10 signed verifications so far (records: ev-0000000826)
- [FACT] Resources used: duration_s 118.182 of 21600; money 0 of 1; compute_s 112.771 (no limit set); max_external_actions 6 of 80; max_decisions 8 of 8 (records: state.json)

## 2. What it has attempted
- [FACT] 8 decisions recorded (by data provenance: staging 8); chosen operations: browser.click 5/8, browser.open_tab 1/8, browser.select_tab 1/8, browser.read 1/8 (records: dec-0000000085, dec-0000000788)
- [FACT] operation “browser.click” chosen 5 time(s) (records: dec-0000000281, dec-0000000382, dec-0000000483, dec-0000000685, dec-0000000788)
- [FACT] operation “browser.open_tab” chosen 1 time(s) (records: dec-0000000085)
- [FACT] operation “browser.select_tab” chosen 1 time(s) (records: dec-0000000188)
- [FACT] operation “browser.read” chosen 1 time(s) (records: dec-0000000584)
- [FACT] 1 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000706)

## 3. What succeeded
- [FACT] 8 executed action(s) finished with status ok: browser.click 5/8, browser.open_tab 1/8, browser.select_tab 1/8, browser.read 1/8 (records: ev-0000000088, ev-0000000191, ev-0000000284, ev-0000000385, ev-0000000486, ev-0000000587, … +2 more)
- [FACT] 5 delayed outcome(s) matured for “browser.click” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000392, ev-0000000497, ev-0000000592, ev-0000000805, ev-0000000820)
- [FACT] 1 delayed outcome(s) matured for “browser.open_tab” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000097)
- [FACT] 1 delayed outcome(s) matured for “browser.read” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000693)
- [FACT] 1 delayed outcome(s) matured for “browser.select_tab” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000295)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 0.726; 100% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000098, pred-0000000296, pred-0000000393, pred-0000000498, pred-0000000593, pred-0000000694, … +2 more)
- [FACT] 1 experiment(s) have no assessment by the learner yet (records: exp-0000000706)

## 6. How its approach changed
- [FACT] Only 8 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] No learning update with a measured behavioural change has been recorded (1 update record(s) examined). This journal therefore makes no claim that learning occurred (records: lu-0000000091)
- [FACT] No meta-learning update has been recorded (records: meta_updates.jsonl)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000000829)
- [FACT] Record counts — decisions 8, experiments 1, resolved predictions 8, learning updates 1, meta updates 0, obstacles 0 (records: run directory)
