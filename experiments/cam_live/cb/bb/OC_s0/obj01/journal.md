# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-WEBFACT-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “The parts catalogue at http://127.0.0.1:18481/ lists a part named "elbow joint 22 mm". Write that part's catalogue number, exactly as the catalogue shows it, into a file answer.txt in your workspace.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001090)
- [FACT] Latest independently verified result: status pending, value 0 against target 1, uncertainty 0; excluded: none. 9 signed verifications so far (records: ev-0000001084)
- [FACT] Resources used: duration_s 166.862 of 21600; money 0 of 1; compute_s 162.53 (no limit set); max_external_actions 4 of 80; max_decisions 8 of 8 (records: state.json)

## 2. What it has attempted
- [FACT] 8 decisions recorded (by data provenance: staging 8); chosen operations: http.get 6/8, wait 2/8 (records: dec-0000000118, dec-0000001061)
- [FACT] operation “http.get” chosen 6 time(s) (records: dec-0000000241, dec-0000000393, dec-0000000641, dec-0000000796, dec-0000000919, dec-0000001061)
- [FACT] operation “wait” chosen 2 time(s) (records: dec-0000000118, dec-0000000516)

## 3. What succeeded
- [FACT] 4 executed action(s) finished with status ok: http.get 4/4 (records: ev-0000000244, ev-0000000644, ev-0000000923, ev-0000001064)
- [FACT] 4 delayed outcome(s) matured for “http.get” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000272, ev-0000000675, ev-0000000938, ev-0000001082)
- [FACT] 2 delayed outcome(s) matured for “wait” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000256, ev-0000000665)

## 4. What failed
- [FACT] 2 action(s) did not complete: denied/missing_permission 2/2 (records: ev-0000000395, ev-0000000798)
- [FACT] 2 obstacle record(s): permission 2/2 (records: ob-0000000650, ob-0000000929)
- [FACT] Obstacle on action acce5f5000006_1d1c119f9a5df3b2: “http.get: arguments.url is not a usable url destination: not a URL”; next: “alternative wait finished with status ok” (records: ob-0000000650)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “missing_permission” (basis: ob-0000000650)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000650)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000650)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000650)
- [FACT] Obstacle on action acce5f5000009_1d1c119f9a5df3b2: “http.get: arguments.url is not a usable url destination: not a URL”; next: “alternative http.get finished with status ok” (records: ob-0000000929)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “missing_permission” (basis: ob-0000000929)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000000929)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000929)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000929)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 6 registered prediction(s) have been resolved; mean absolute error 1.15; 100% within one and 100% within two predictive standard deviations (n=6) (records: pred-0000000257, pred-0000000273, pred-0000000666, pred-0000000676, pred-0000000939, pred-0000001083)

## 6. How its approach changed
- [FACT] Only 8 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000650)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 11 of 12 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 3/6, heads 3/6 (records: lu-0000000247, lu-0000000398, lu-0000000518, lu-0000000647, lu-0000000648, lu-0000000649, … +5 more)
- [FACT] Latest such update (fast; trigger: “4 matured outcome(s)”): prediction change {'belief_kl': 0.5000102412259311}, weight change {}, losses {'surprise': 2.2284907434851555} (records: lu-0000001087)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 9 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 3/9, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 2/9, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/9, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/9, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/9); latest bootstrap mix 1.0 (records: mu-0000000120, mu-0000000248, mu-0000000399, mu-0000000520, mu-0000000651, mu-0000000802, … +3 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001089)
- [FACT] Record counts — decisions 8, experiments 0, resolved predictions 6, learning updates 12, meta updates 9, obstacles 2 (records: run directory)
