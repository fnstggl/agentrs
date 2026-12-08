# E-B7 — Feature expansion beyond the initial feature map (registered design, not yet run)

| field | value |
|---|---|
| experiment id | E-B7 (version 1) |
| status | **registered-design** (generator, tests and dev-seed calibration done; no sealed run) |
| registered | 2026-12-08, agent BENCH (session 2) |
| directive | DIRECTIVE Part 5 §25 E-B7; §11 metrics; §27 baselines and matching; §28 evaluation |
| generator | `src/clr/bench/eb07_feature_expansion.py` (FAMILY E-B7, VERSION 1); contract `src/clr/bench/contract.py` (PROTOCOL §3, evalx CHANGELOG v1.1) |
| tests | `tests/test_bench.py` (determinism, no private fields in events, split disjointness, separability) |
| calibration | `results/bench_calibration/CALIBRATION.md` (dev seeds only) |
| evaluator | `src/clr/evalx` (owner EVAL-HARDEN) |
| registry | to be appended to `experiments/REGISTRY.jsonl` by the coordinator / EVAL-HARDEN tooling |

## 1. Scientific question

When new nonlinear relationships appear that the declared initial feature map cannot represent, which expansion strategy acquires them while retaining phase-1 capabilities, and at what archive and memory cost?

## 2. Hidden structure

Documented in the module docstring of `src/clr/bench/eb07_feature_expansion.py` (evaluator-only ground truth is in `Episode.private` and `Capability.private`; training events carry only `x`, `y`).

## 3. Hypotheses (all [HYP] until a sealed run)

- [HYP] H7a: a fixed representation retains phase 1 but its phase-2 score stays <= the certified initial-map ceiling (private f0_ceiling; affine map: ~0.44 on dev seeds).
- [HYP] H7b: exact backfill equals joint retraining on the expanded features within float64 tolerance (relative difference < 1e-8); zero-filled expansion matches it only when the new features are exactly zero on all historical inputs (history_mode 'zero' with gated features) and is biased in 'overlap'.
- [HYP] H7c: protected residual modules keep phase 1 bitwise but reach a lower phase-2 score than exact backfill.

## 4. Refutation criteria (pre-registered)

- H7b refuted for an implementation if exact backfill differs from joint retraining by > 1e-8 relative on any prediction, or if zero-fill >= backfill on phase-1 retention in 'overlap'.
- H7a refuted if a fixed representation exceeds its private f0_ceiling by > 0.05 (would indicate an error in the certificate).

## 5. Metrics (PROTOCOL §5, computed only by the evaluator)

§5 C (phase-1 retention after phase 2), §5 D (phase-2 acquisition), §5 G (shell capability), §5 B (protected drift for residual modules), archive bytes and growth.

## 6. Baselines to screen (§27)

fixed representation, zero-filled expansion, exact backfill (clr.analytic.ExpandableRidge 'backfill'), approximate backfill (sketch / subsample), protected residual modules (ExpandableRidge 'residual'), joint retraining (reference), MLP + replay, X1 / X2 growth.

Screening rule: every listed method on the calib preset, tuned on tuning seeds (<= 8 configurations each), scored on 3 dev seeds; the best 3 survivors per family by dev_anchor final mean, plus the strongest simple baselines (RF ridge, MLP + reservoir replay, fine-tune), go to sealed seeds.

## 7. Matching rules

§27: identical event stream and order for every learner (one presentation of each event; a learner that re-uses its own stored data does so within its declared compute); persistent memory reported for every learner (max over the run, E-B12 accounting) and matched or shown as a Pareto frontier; parameter count, training FLOPs and inference FLOPs reported; equal tuning budget per method (<= 8 configurations, tuning seeds only, selection by dev_anchor final mean); hyper-parameters frozen before any sealed seed is generated. Oracle-routed / privileged variants are run only as labelled diagnostics and never pooled with end-to-end results.

## 8. Seeds

dev/tuning seeds 100-199 (hyper-parameter selection), dev seeds 0-99 (development, calibration; results/bench_calibration used 0-2 and tuning seed 100); sealed seeds: >= 10 per configuration, drawn by the evaluator (clr.evalx.sealed, range [2^32, 2^62), salt outside the repository), recorded as hashes until final. Final claims only from sealed seeds; per-seed values and 95% t-intervals.

## 9. Configurations and difficulty knobs

Presets: calib (history_mode zero, omega 3), overlap (alpha 0.15), harder (omega 5, d_x 6).

| knob | default | meaning |
|---|---|---|
| `d_x` | `4` | input dim |
| `omega` | `3.0` | frequency of the new sinusoidal relationships |
| `n_terms` | `6` | sinusoidal terms in h |
| `n_pairs` | `2` | pairwise product terms in h |
| `beta` | `0.5` | product-term weight |
| `r1` | `1.0` | inner box radius (phase 1) |
| `r2` | `1.6` | gate fully on beyond this radius |
| `r3` | `2.6` | outer shell radius |
| `history_mode` | `zero` | 'zero' (h exactly 0 on phase-1 inputs) or 'overlap' (weakly present) |
| `alpha_overlap` | `0.15` | gate value inside the inner box for history_mode='overlap' |
| `n_phase1` | `12` | phase-1 tasks (linear regime) |
| `n_phase2` | `8` | phase-2 tasks (new nonlinear relationships) |
| `initial_map` | `affine` | declared initial feature map: 'affine' or 'relu<D>' |

## 10. Compute budget

< 2 CPU-s per run; total < 1 CPU-h. CPU only, 1 BLAS / torch thread per process.

## 11. Evaluation procedure

Independent evaluator clr.evalx (owner EVAL-HARDEN), learner in a separate process receiving only public events and evaluation inputs; scored split 'sealed'; 'dev_anchor' and named extra splits reported separately (R_<split>); randomised capability order; single-sample AND mixed-capability batches; negative controls of §28 (frozen/random learner, shuffled outcomes, no updates, destructive update, tampered state).

## 12. Exclusions

No post-hoc exclusion of seeds or capabilities. Evaluator failures are recorded as FAILED with traceback and re-run once, then reported as failures (never replaced by a successful seed). Learner crashes / non-finite outputs count as failures of that learner (score floor -1 / chance). Runs violating a declared budget are excluded at that budget and listed. Leakage-audit hits (clr.evalx.leakage) or canary detections invalidate the run.

## Deviations

None yet.
