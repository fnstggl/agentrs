# E-B5 — Contextual conflict (identical inputs, conflicting outcomes) (registered design, not yet run)

| field | value |
|---|---|
| experiment id | E-B5 (version 1) |
| status | **registered-design** (generator, tests and dev-seed calibration done; no sealed run) |
| registered | 2026-12-08, agent BENCH (session 2) |
| directive | DIRECTIVE Part 5 §25 E-B5; §11 metrics; §27 baselines and matching; §28 evaluation |
| generator | `src/clr/bench/eb05_context_conflict.py` (FAMILY E-B5, VERSION 1); contract `src/clr/bench/contract.py` (PROTOCOL §3, evalx CHANGELOG v1.1) |
| tests | `tests/test_bench.py` (determinism, no private fields in events, split disjointness, separability) |
| calibration | `results/bench_calibration/CALIBRATION.md` (dev seeds only) |
| evaluator | `src/clr/evalx` (owner EVAL-HARDEN) |
| registry | to be appended to `experiments/REGISTRY.jsonl` by the coordinator / EVAL-HARDEN tooling |

## 1. Scientific question

With identical-looking inputs and conflicting outcomes across latent regimes, how close do learners get to the Bayes-optimal predictor as the regime goes from observable to noisy, missing, history-only and finally observationally indistinguishable; do they detect changes and represent irreducible ambiguity?

## 2. Hidden structure

Documented in the module docstring of `src/clr/bench/eb05_context_conflict.py` (evaluator-only ground truth is in `Episode.private` and `Capability.private`; training events carry only `x`, `y`).

## 3. Hypotheses (all [HYP] until a sealed run)

- [HYP] H5a: all learners approach the oracle at level 'observable'; the gap to Bayes grows for fixed-feature monolithic learners as the regime becomes less observable.
- [HYP] H5b: at level 'history', only learners that infer the regime from the action-outcome window come within 0.05 of Bayes; RF ridge and MLP + replay remain >= 0.2 below (dev calibration: 0.32 and 0.46 vs Bayes 0.996 [EMP-ours, dev seeds 0-2]).
- [HYP] H5c (control): at level 'indistinguishable' NO learner exceeds the prior-mixture Bayes score (this is a theorem for any learner without privileged information; DIRECTIVE §16 impossibility).

## 4. Refutation criteria (pre-registered)

- H5c: a learner above Bayes + 0.02 with the 95% CI excluding Bayes -> leakage detected, run invalid.
- H5b refuted if RF ridge or MLP + replay comes within 0.05 of Bayes at level 'history' on sealed seeds.
- Uncertainty claim refuted for a learner if the AUROC of its predictive variance for 'error above median' is < 0.6 at levels noisy / missing.

## 5. Metrics (PROTOCOL §5, computed only by the evaluator)

§5 C, §5 F, §5 H; routing accuracy vs private train_regimes; detection lag (switch split); calibration of predict_uncertainty; per-level oracle / Bayes / learner side by side.

## 6. Baselines to screen (§27)

RF ridge, MLP + replay, Experts (router), X3 FML (context-coded), CUSUM / BOCPD-routed analytic experts, oracle-regime model (diagnostic).

Screening rule: every listed method on the calib preset, tuned on tuning seeds (<= 8 configurations each), scored on 3 dev seeds; the best 3 survivors per family by dev_anchor final mean, plus the strongest simple baselines (RF ridge, MLP + reservoir replay, fine-tune), go to sealed seeds.

## 7. Matching rules

§27: identical event stream and order for every learner (one presentation of each event; a learner that re-uses its own stored data does so within its declared compute); persistent memory reported for every learner (max over the run, E-B12 accounting) and matched or shown as a Pareto frontier; parameter count, training FLOPs and inference FLOPs reported; equal tuning budget per method (<= 8 configurations, tuning seeds only, selection by dev_anchor final mean); hyper-parameters frozen before any sealed seed is generated. Oracle-routed / privileged variants are run only as labelled diagnostics and never pooled with end-to-end results.

## 8. Seeds

dev/tuning seeds 100-199 (hyper-parameter selection), dev seeds 0-99 (development, calibration; results/bench_calibration used 0-2 and tuning seed 100); sealed seeds: >= 10 per configuration, drawn by the evaluator (clr.evalx.sealed, range [2^32, 2^62), salt outside the repository), recorded as hashes until final. Final claims only from sealed seeds; per-seed values and 95% t-intervals.

## 9. Configurations and difficulty knobs

Presets: observable, noisy (cue noise 0.5, ~98% Bayes routing), missing (p_cue 0.5), history (window 4), indistinguishable (control).

| knob | default | meaning |
|---|---|---|
| `level` | `noisy` | one of ('observable', 'noisy', 'missing', 'history', 'indistinguishable') |
| `n_regimes` | `2` | number of latent regimes R |
| `conflict` | `independent` | 'independent' or 'negated' (R = 2 only) |
| `freq` | `1.5` | mechanism roughness |
| `d_x` | `4` | input dim |
| `out_dim` | `1` | output dim |
| `d_c` | `2` | cue dim |
| `cue_noise` | `0.5` | cue noise std for level 'noisy' and 'missing' (unit-norm cue means) |
| `p_cue` | `0.5` | probability that the cue is present (level 'missing') |
| `history` | `4` | previous (x, y) pairs in the observation (level 'history') |
| `seg_len` | `64` | mean regime segment length in samples (hazard = 1/seg_len) |
| `n_train` | `6000` | training samples |
| `noise` | `0.05` | target noise std (also the likelihood used by the Bayes predictor) |

## 10. Compute budget

< 2 CPU-s per run per level; total < 1 CPU-h. CPU only, 1 BLAS / torch thread per process.

## 11. Evaluation procedure

Independent evaluator clr.evalx (owner EVAL-HARDEN), learner in a separate process receiving only public events and evaluation inputs; scored split 'sealed'; 'dev_anchor' and named extra splits reported separately (R_<split>); randomised capability order; single-sample AND mixed-capability batches; negative controls of §28 (frozen/random learner, shuffled outcomes, no updates, destructive update, tampered state).

## 12. Exclusions

No post-hoc exclusion of seeds or capabilities. Evaluator failures are recorded as FAILED with traceback and re-run once, then reported as failures (never replaced by a successful seed). Learner crashes / non-finite outputs count as failures of that learner (score floor -1 / chance). Runs violating a declared budget are excluded at that budget and listed. Leakage-audit hits (clr.evalx.leakage) or canary detections invalidate the run.

## Deviations

None yet.
