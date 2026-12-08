# E-B10 — Continual RL on causal worlds, levels 1-5 (§15) (registered design, not yet run)

| field | value |
|---|---|
| experiment id | E-B10 (version 1) |
| status | **registered-design** (generator, tests and dev-seed calibration done; no sealed run) |
| registered | 2026-12-08, agent BENCH (session 2) |
| directive | DIRECTIVE Part 5 §25 E-B10; §11 metrics; §27 baselines and matching; §28 evaluation |
| generator | `src/clr/bench/eb10_continual_rl.py` (FAMILY E-B10, VERSION 1); contract `src/clr/bench/contract.py` (PROTOCOL §3, evalx CHANGELOG v1.1) |
| tests | `tests/test_bench.py` (determinism, no private fields in events, split disjointness, separability) |
| calibration | `results/bench_calibration/CALIBRATION.md` (dev seeds only) |
| evaluator | `src/clr/evalx` (owner EVAL-HARDEN) |
| registry | to be appended to `experiments/REGISTRY.jsonl` by the coordinator / EVAL-HARDEN tooling |

## 1. Scientific question

With matched environment-interaction and planning budgets, do continual world-model agents retain and transfer control competence as privileges are removed: (1) known parents and ids, (2) unknown ids, (3) unknown parents with observable context, (4) partially observable, (5) delayed, stochastic, changing mechanisms?

## 2. Hidden structure

Documented in the module docstring of `src/clr/bench/eb10_continual_rl.py` (evaluator-only ground truth is in `Episode.private` and `Capability.private`; training events carry only `x`, `y`).

## 3. Hypotheses (all [HYP] until a sealed run)

- [HYP] H10a: model-based agents beat model-free FQI on unseen objective combinations at every level (IMPL-W: 0.81-0.90 vs 0.15-0.17 at their level-3-like setting [EMP-ours, single team]).
- [HYP] H10b (revised at design stage): L1 >= L3 >= L4 >= L5 in normalised return, and every agent loses >= 0.2 at level 5 relative to level 3; level 2 (no context, history only) sits below level 3 for agents that do not infer mechanisms from history (offline-proxy dev calibration: transition R^2 L1 0.86, L2 0.38, L3 0.86, L4 0.58, L5 0.56 for RF ridge [EMP-ours, dev seeds 0-2]).
- [HYP] H10c: at level 2 (no ids, history) only agents that infer the current mechanisms from recent transitions keep forgetting <= 0.05.

## 4. Refutation criteria (pre-registered)

- H10a refuted if FQI >= the best model-based agent on unseen objectives at >= 3 levels.
- H10b refuted if any agent's level-5 return is within 0.05 of its level-3 return, or if L4 > L3 + 0.05 for the best agent.

## 5. Metrics (PROTOCOL §5, computed only by the evaluator)

§5 C, D, G, F per level (never pooled across levels): normalised return R[t, i] on trained (variant, objective) tasks and unseen objectives; offline proxy (train_events) transition R^2 for model screening; budget compliance (env steps, model rows per action).

## 6. Baselines to screen (§27)

OA (Losse-FTL + CEM), ridge world model + CEM, MLP + replay world model + CEM, MLP fine-tune + CEM, FQI (model-free), random policy, true-model planner (normaliser, privileged), X3 FML + CEM.

Screening rule: every listed method on the calib preset, tuned on tuning seeds (<= 8 configurations each), scored on 3 dev seeds; the best 3 survivors per family by dev_anchor final mean, plus the strongest simple baselines (RF ridge, MLP + reservoir replay, fine-tune), go to sealed seeds.

## 7. Matching rules

§27: identical event stream and order for every learner (one presentation of each event; a learner that re-uses its own stored data does so within its declared compute); persistent memory reported for every learner (max over the run, E-B12 accounting) and matched or shown as a Pareto frontier; parameter count, training FLOPs and inference FLOPs reported; equal tuning budget per method (<= 8 configurations, tuning seeds only, selection by dev_anchor final mean); hyper-parameters frozen before any sealed seed is generated. Oracle-routed / privileged variants are run only as labelled diagnostics and never pooled with end-to-end results.

## 8. Seeds

dev/tuning seeds 100-199 (hyper-parameter selection), dev seeds 0-99 (development, calibration; results/bench_calibration used 0-2 and tuning seed 100); sealed seeds: >= 10 per configuration, drawn by the evaluator (clr.evalx.sealed, range [2^32, 2^62), salt outside the repository), recorded as hashes until final. Final claims only from sealed seeds; per-seed values and 95% t-intervals.

## 9. Configurations and difficulty knobs

Presets: L1 ... L5; interactive budgets in protocol['interactive'] (train_rounds 3, n_par 2, ep_len 24, CEM 80 x 8 x 3).

| knob | default | meaning |
|---|---|---|
| `level` | `3` | 1..5 (see docstring) |
| `n_state` | `6` | observed variables |
| `n_action` | `2` | actions |
| `n_mech` | `8` | mechanism library size |
| `n_variants` | `6` | variant pool (recurring) |
| `n_tasks` | `24` | tasks |
| `n_train` | `240` | proxy transitions per task |
| `ep_len` | `24` | episode length (proxy and interactive) |
| `p_do` | `0.2` | probability of do() per variable per step in the exploration policy |
| `code_noise` | `0.3` | noise on codes (level 4) |
| `train_rounds` | `3` | interactive: training rounds per task |
| `n_par` | `2` | interactive: parallel envs per round |
| `planner_pop` | `80` | CEM population (planning budget) |
| `planner_horizon` | `8` | CEM horizon |
| `planner_iters` | `3` | CEM iterations |
| `n_unseen` | `6` | unseen objective tasks |
| `ctrl_tasks` | `20` | interactive control tasks |

## 10. Compute budget

offline proxy < 5 CPU-s per run; interactive: ~1-3 CPU-min per agent per level per seed at the default budget (20 tasks x 3 rounds x 2 envs x 24 steps); total < 15 CPU-h. CPU only, 1 BLAS / torch thread per process.

## 11. Evaluation procedure

Independent evaluator clr.evalx (owner EVAL-HARDEN), learner in a separate process receiving only public events and evaluation inputs; scored split 'sealed'; 'dev_anchor' and named extra splits reported separately (R_<split>); randomised capability order; single-sample AND mixed-capability batches; negative controls of §28 (frozen/random learner, shuffled outcomes, no updates, destructive update, tampered state).

## 12. Exclusions

No post-hoc exclusion of seeds or capabilities. Evaluator failures are recorded as FAILED with traceback and re-run once, then reported as failures (never replaced by a successful seed). Learner crashes / non-finite outputs count as failures of that learner (score floor -1 / chance). Runs violating a declared budget are excluded at that budget and listed. Leakage-audit hits (clr.evalx.leakage) or canary detections invalidate the run.

## 13. Notes

Known limitation: clr.planning.run_control_stream passes [o, a, ctx] to agents; at levels 2, 4, 5 an agent that needs history must keep it internally (stateful act()). The evaluator may extend AgentView with the observation history; until then levels 2, 4, 5 are run with stateful agents only.

## Deviations

- D0 (2026-12-08, design stage, before any sealed seed): hypotheses H10b were revised after the dev-seed calibration of the two simple learners contradicted the first formulation; original wording: 'H10b: normalised return decreases monotonically with level; at level 5 every agent loses >= 0.2 relative to level 3.'. The revision is flagged in-line. No sealed data were generated.
