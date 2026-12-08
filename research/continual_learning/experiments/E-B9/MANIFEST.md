# E-B9 — Novel causal compositions with sealed evaluation worlds (registered design, not yet run)

| field | value |
|---|---|
| experiment id | E-B9 (version 1) |
| status | **registered-design** (generator, tests and dev-seed calibration done; no sealed run) |
| registered | 2026-12-08, agent BENCH (session 2) |
| directive | DIRECTIVE Part 5 §25 E-B9; §11 metrics; §27 baselines and matching; §28 evaluation |
| generator | `src/clr/bench/eb09_novel_causal.py` (FAMILY E-B9, VERSION 1); contract `src/clr/bench/contract.py` (PROTOCOL §3, evalx CHANGELOG v1.1) |
| tests | `tests/test_bench.py` (determinism, no private fields in events, split disjointness, separability) |
| calibration | `results/bench_calibration/CALIBRATION.md` (dev seeds only) |
| evaluator | `src/clr/evalx` (owner EVAL-HARDEN) |
| registry | to be appended to `experiments/REGISTRY.jsonl` by the coordinator / EVAL-HARDEN tooling |

## 1. Scientific question

Does cumulative learning on a subset of causal mechanism combinations make never-seen combinations (including mechanisms appearing in new variables) solvable zero-shot or with fewer samples, in independently generated sealed evaluation worlds?

## 2. Hidden structure

Documented in the module docstring of `src/clr/bench/eb09_novel_causal.py` (evaluator-only ground truth is in `Episode.private` and `Capability.private`; training events carry only `x`, `y`).

## 3. Hypotheses (all [HYP] until a sealed run)

- [HYP] H9a: factored mechanism learners that exploit per-variable observations reach novel_sealed zero-shot R^2 >= 0.8 (IMPL-W reported 0.854 with exact codes [EMP-ours, single team]); monolithic learners stay <= 0.5 with noisy codes.
- [HYP] H9b: few-shot: cumulative learners reach the fresh learner's final few-shot score with at most half of the adaptation events.
- [HYP] H9c: novelslot worlds remain < 0.5 for every learner that does not share mechanisms across variables.

## 4. Refutation criteria (pre-registered)

- H9a refuted if the best monolithic learner is within 0.05 of the best factored learner on novel_sealed.
- H9b refuted if cumulative few-shot <= fresh few-shot (95% CI) for the best learner.

## 5. Metrics (PROTOCOL §5, computed only by the evaluator)

§5 G (zero-shot and few-shot on novel_dev / novel_sealed / novelslot), §5 C, §5 D; optional identification (clr.worlds.effect_matrix edge AUROC) reported as association unless interventional.

## 6. Baselines to screen (§27)

RF ridge, MLP + replay, Losse-FTL (OA world model), X3 FML, MechLibLearner (clr.planning), oracle-structure factored model (diagnostic).

Screening rule: every listed method on the calib preset, tuned on tuning seeds (<= 8 configurations each), scored on 3 dev seeds; the best 3 survivors per family by dev_anchor final mean, plus the strongest simple baselines (RF ridge, MLP + reservoir replay, fine-tune), go to sealed seeds.

## 7. Matching rules

§27: identical event stream and order for every learner (one presentation of each event; a learner that re-uses its own stored data does so within its declared compute); persistent memory reported for every learner (max over the run, E-B12 accounting) and matched or shown as a Pareto frontier; parameter count, training FLOPs and inference FLOPs reported; equal tuning budget per method (<= 8 configurations, tuning seeds only, selection by dev_anchor final mean); hyper-parameters frozen before any sealed seed is generated. Oracle-routed / privileged variants are run only as labelled diagnostics and never pooled with end-to-end results.

## 8. Seeds

dev/tuning seeds 100-199 (hyper-parameter selection), dev seeds 0-99 (development, calibration; results/bench_calibration used 0-2 and tuning seed 100); sealed seeds: >= 10 per configuration, drawn by the evaluator (clr.evalx.sealed, range [2^32, 2^62), salt outside the repository), recorded as hashes until final. Final claims only from sealed seeds; per-seed values and 95% t-intervals.

## 9. Configurations and difficulty knobs

Presets: calib (noisy codes 0.3, iid), codes (exact codes, privileged cue), no_context, observational.

| knob | default | meaning |
|---|---|---|
| `n_state` | `6` | observed variables |
| `n_action` | `2` | actions |
| `n_mech` | `8` | library size M |
| `n_hidden` | `0` | hidden AR(1) confounders (targets then depend on unobserved state; oracle privileged) |
| `delay` | `0` | action delay (the action queue is unobserved here; use E-B10 level 5 for delayed outcomes) |
| `regime` | `iid` | 'iid' | 'interventional' | 'observational' training data |
| `context` | `noisy_codes` | 'codes' | 'noisy_codes' | 'none' |
| `code_noise` | `0.3` | noise std on codes (unit-norm) |
| `n_train_variants` | `12` | trained variants |
| `n_tasks` | `36` | training tasks (variants recur) |
| `n_train` | `200` | samples per task |
| `n_novel` | `6` | novel-composition worlds per pool (dev and sealed) |
| `n_novelslot` | `4` | novel-slot worlds |
| `k_shot` | `2` | adaptation events per novel world |
| `noise` | `0.02` | transition noise of the world |

## 10. Compute budget

< 5 CPU-s per run (calib); total < 2 CPU-h. CPU only, 1 BLAS / torch thread per process.

## 11. Evaluation procedure

Independent evaluator clr.evalx (owner EVAL-HARDEN), learner in a separate process receiving only public events and evaluation inputs; scored split 'sealed'; 'dev_anchor' and named extra splits reported separately (R_<split>); randomised capability order; single-sample AND mixed-capability batches; negative controls of §28 (frozen/random learner, shuffled outcomes, no updates, destructive update, tampered state).

## 12. Exclusions

No post-hoc exclusion of seeds or capabilities. Evaluator failures are recorded as FAILED with traceback and re-run once, then reported as failures (never replaced by a successful seed). Learner crashes / non-finite outputs count as failures of that learner (score floor -1 / chance). Runs violating a declared budget are excluded at that budget and listed. Leakage-audit hits (clr.evalx.leakage) or canary detections invalidate the run.

## Deviations

None yet.
