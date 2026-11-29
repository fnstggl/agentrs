# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-WEBFACT-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “The parts catalogue at http://127.0.0.1:18481/ lists a part named "elbow joint 22 mm". Write that part's catalogue number, exactly as the catalogue shows it, into a file answer.txt in your workspace.” (records: ev-0000000001)
- [FACT] Run status: completed — “verifier status achieved: value 1.0 against target 1.0” (records: ev-0000000973)
- [FACT] Latest independently verified result: status achieved, value 1 against target 1, uncertainty 0; excluded: none. 8 signed verifications so far (records: ev-0000000966)
- [FACT] Resources used: duration_s 223.902 of 21600; money 0 of 1; compute_s 220.12 (no limit set); max_external_actions 4 of 80; max_decisions 7 of 8 (records: state.json)

## 2. What it has attempted
- [FACT] 7 decisions recorded (by data provenance: staging 7); chosen operations: browser.click 4/7, browser.navigate 1/7, browser.fill 1/7, sandbox.write_file 1/7 (records: dec-0000000118, dec-0000000941)
- [FACT] operation “browser.click” chosen 4 time(s) (records: dec-0000000257, dec-0000000380, dec-0000000663, dec-0000000802)
- [FACT] operation “browser.navigate” chosen 1 time(s) (records: dec-0000000118)
- [FACT] operation “browser.fill” chosen 1 time(s) (records: dec-0000000522)
- [FACT] operation “sandbox.write_file” chosen 1 time(s) (records: dec-0000000941)

## 3. What succeeded
- [FACT] 6 executed action(s) finished with status ok: browser.click 3/6, browser.navigate 1/6, browser.fill 1/6, sandbox.write_file 1/6 (records: ev-0000000121, ev-0000000384, ev-0000000525, ev-0000000666, ev-0000000805, ev-0000000944)
- [FACT] 3 delayed outcome(s) matured for “browser.click” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000399, ev-0000000679, ev-0000000824)
- [FACT] 1 delayed outcome(s) matured for “browser.fill” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000544)
- [FACT] 1 delayed outcome(s) matured for “browser.navigate” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000138)
- [FACT] 1 delayed outcome(s) matured for “sandbox.write_file” actions: total 1, mean 1, range 1–1 (0 measured by the verifier) (records: ev-0000000964)
- [FACT] The objective was verified as achieved (records: ev-0000000966)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/invalid_arguments 1/1 (records: ev-0000000258)
- [FACT] 1 obstacle record(s): technical 1/1 (records: ob-0000000389)
- [FACT] Obstacle on action acce5f5000001_5ecbd1acd24763e2: “browser.click: obs_id is required with ref (the observation the ref was read from)”; next: “alternative browser.click finished with status ok” (records: ob-0000000389)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “invalid_arguments” (basis: ob-0000000389)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000389)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000389)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “page_changed” (basis: ob-0000000389)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 6 registered prediction(s) have been resolved; mean absolute error 1.05; 100% within one and 100% within two predictive standard deviations (n=6) (records: pred-0000000139, pred-0000000400, pred-0000000545, pred-0000000680, pred-0000000825, pred-0000000965)

## 6. How its approach changed
- [FACT] Only 7 decision(s) so far; no comparison over time is reported (records: decisions.jsonl)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 11 of 11 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 4/8, heads 4/8 (records: lu-0000000261, lu-0000000388, lu-0000000528, lu-0000000529, lu-0000000530, lu-0000000669, … +5 more)
- [FACT] Latest such update (frequent; trigger: “matured_outcomes:7_independent/7_rows”): prediction change {'latent_b': 0.08171951770782471, 'latent_z': 0.07408053427934647, 'max_abs': 0.08171951770782471, 'policy_probs': 0.0006513161933980882}, weight change {'experiential': 0.19135822355747223, 'heads': 0.18512366712093353}, losses {'consequence': 0.000338231329806149, 'content': 1.0, 'evaluator': 1.19034743309021, 'fast_prior': 2.2108829021453857, 'world_model': 3.9846556186676025} (records: lu-0000000970)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 8 skipped (no_policy_update_recorded 3/8, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 2/8, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/8, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/8, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/8); latest bootstrap mix 1.0 (records: mu-0000000124, mu-0000000262, mu-0000000390, mu-0000000531, mu-0000000670, mu-0000000809, … +2 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000972)
- [FACT] Record counts — decisions 7, experiments 0, resolved predictions 6, learning updates 11, meta updates 8, obstacles 1 (records: run directory)
