# Experiment manifest

Every run is listed here, including failed and aborted ones. Status: smoke | pilot | controlled | failed | aborted.
Results live in `results/<run_id>/` (manifest.json, metrics.json, trajectories.jsonl, swm snapshots).

| run_id | date | benchmark | condition | models (learn → exec) | tasks (learn/test) | seeds | cost $ | status | headline |
|---|---|---|---|---|---|---|---|---|---|
| smoke-llm-client | 2026-12-09 | — | client connectivity | ds-flash, glm-flash | — | — | <0.001 | smoke | both providers answer; DeepSeek thinking can be disabled |
| smoke-toy | 2026-12-09 | toy order desk (scripts/smoke_toy.py; pipeline check only, not a result) | full SWM | ds-flash → ds-flash | 6 / 0 | 1 | 0.013 | smoke | loop runs end to end; found and fixed a bug (skill `call()` clashed with tool argument `action`); learner wrote a rule about its own broken skill → prompt now forbids rules about skills |
| ab_smoke_swm | 2026-12-09 | AutomationBench (official tools + rubric; split seed 0) | full SWM (map+rules+skills) | ds-flash → ds-flash | 2 / 2 (tested before and after learning) | 1 | 0.238 (act 0.226, learn 0.012; peak tariff) | smoke | pipeline runs end to end on the real benchmark. Test success 0/2 → 1/2 and 69 → 53 actions per task, but n=2, so this is NOT evidence of learning. No skills were synthesised: both learning episodes failed, and the skill gate needs a success. ≈$0.05 per test task at peak, so AB is reserved for small confirmatory runs |
| slb_pilot_b1w0_swm | 2026-12-09 | ServeLearnBench banking_l1 (official runner; TRUNCATED: W0 only, 36/84 serving, 20 seeded test tasks) | SWM (map+rules+agenda) | ds-flash → ds-flash | 36 / 20 | 1 | 0.103 (peak) | pilot | pipeline check, not a result: H 70.0 (n=10) / F 100 (n=10). Learner bracketed the electronics limit and named 2 restricted payees from scalar scores |
| slb_pilot_b1w0_notesc | 2026-12-09 | same, truncated: 24/84 serving, 20 test | consolidated notes | ds-flash → ds-flash | 24 / 20 | 1 | 0.069 (peak) | pilot | pipeline check: H 0.0 (n=10) / F 90.0 (n=10) after 2 blocks (shorter than the SWM pilot; not comparable) |
| slb_check_runner_ds / _glm | 2026-12-09 | banking_l1 W0, 2 test tasks | Blind | ds-flash / glm-flash | 0 / 2 | 1 | 0.0034 / 0.0010 | smoke | runner + meter work with DeepSeek and OpenRouter executors |
| slb_b1_g_blind_s0 | 2026-12-09 | ServeLearnBench banking_l1, official full stream | Blind (official) | — → glm-flash | 0 / 178 | 1 | 0.109 | controlled | **H 0.0 / F 93.6** (paper GLM-5.3-Flash Blind: 0.0 / 95.7): reproduces |
| slb_b1_g_oracle_s0 | 2026-12-09 | same | Oracle (official) | — → glm-flash | 0 / 178 | 1 | 0.057 | controlled | **H 100 / F 100** (paper: 100 / 100): reproduces |
| exam_banking_l1 (none, oracle) | 2026-12-09 | world-model exam, 240 counterfactual questions (120 adapt), graded vs hidden policy | no memory / oracle note | examinee glm-flash | — | 1 | 0.009 | smoke | exam validated: none adapt 0.0 / general 95.8; oracle 100 / 100 |
