# E-B4 — Hidden recurring mechanisms (no identities) (registered design, not yet run)

| field | value |
|---|---|
| experiment id | E-B4 (version 1) |
| status | **registered-design** (generator, tests and dev-seed calibration done; no sealed run) |
| registered | 2026-12-08, agent BENCH (session 2) |
| directive | DIRECTIVE Part 5 §25 E-B4; §11 metrics; §27 baselines and matching; §28 evaluation |
| generator | `src/clr/bench/eb04_hidden_mech.py` (FAMILY E-B4, VERSION 1); contract `src/clr/bench/contract.py` (PROTOCOL §3, evalx CHANGELOG v1.1) |
| tests | `tests/test_bench.py` (determinism, no private fields in events, split disjointness, separability) |
| calibration | `results/bench_calibration/CALIBRATION.md` (dev seeds only) |
| evaluator | `src/clr/evalx` (owner EVAL-HARDEN) |
| registry | to be appended to `experiments/REGISTRY.jsonl` by the coordinator / EVAL-HARDEN tooling |

## 1. Scientific question

Can a learner discover, reuse and distinguish a finite library of hidden mechanisms that are randomly composed across tasks and output slots, without mechanism identities, and does its learned module count track the true count K?

## 2. Hidden structure

Documented in the module docstring of `src/clr/bench/eb04_hidden_mech.py` (evaluator-only ground truth is in `Episode.private` and `Capability.private`; training events carry only `x`, `y`).

## 3. Hypotheses (all [HYP] until a sealed run)

- [HYP] H4a: monolithic learners (RF ridge, MLP + replay) stay >= 0.1 below the public-information Bayes predictor on trained assignments and score < 0.3 on novelslot capabilities (no sharing of a mechanism across slots).
- [HYP] H4b: a mechanism-discovering factored learner reaches within 0.05 of Bayes on trained assignments AND novel compositions, with K <= module count <= 2K.
- [HYP] H4c: with cue_mode 'none' every learner is bounded by the prior-mixture Bayes predictor.

## 4. Refutation criteria (pre-registered)

- H4a refuted if a monolithic learner is within 0.05 of Bayes on novelslot.
- H4b refuted for a learner if module count is outside [K, 2K] on >= 5 of 10 sealed seeds, or its novel-composition score is > 0.1 below its trained-assignment score.
- Any learner above private Bayes by > 0.02 (CI excluding) -> leakage investigation.

## 5. Metrics (PROTOCOL §5, computed only by the evaluator)

§5 C, §5 G (novel_*, novelslot_*), §5 D, module count vs private n_mech_true, routing accuracy vs private bayes_routing_acc (permutation-matched), growth vs tasks.

## 6. Baselines to screen (§27)

RF ridge, MLP + replay, DER++, Experts (Gaussian router), X3 FML, X2 LACE, H1 HDAM, PSM, oracle-assignment factored model (diagnostic upper bound).

Screening rule: every listed method on the calib preset, tuned on tuning seeds (<= 8 configurations each), scored on 3 dev seeds; the best 3 survivors per family by dev_anchor final mean, plus the strongest simple baselines (RF ridge, MLP + reservoir replay, fine-tune), go to sealed seeds.

## 7. Matching rules

§27: identical event stream and order for every learner (one presentation of each event; a learner that re-uses its own stored data does so within its declared compute); persistent memory reported for every learner (max over the run, E-B12 accounting) and matched or shown as a Pareto frontier; parameter count, training FLOPs and inference FLOPs reported; equal tuning budget per method (<= 8 configurations, tuning seeds only, selection by dev_anchor final mean); hyper-parameters frozen before any sealed seed is generated. Oracle-routed / privileged variants are run only as labelled diagnostics and never pooled with end-to-end results.

## 8. Seeds

dev/tuning seeds 100-199 (hyper-parameter selection), dev seeds 0-99 (development, calibration; results/bench_calibration used 0-2 and tuning seed 100); sealed seeds: >= 10 per configuration, drawn by the evaluator (clr.evalx.sealed, range [2^32, 2^62), salt outside the repository), recorded as hashes until final. Final claims only from sealed seeds; per-seed values and 95% t-intervals.

## 9. Configurations and difficulty knobs

Presets: calib (3 slots, K = 6, cue noise 0.2 -> ~95% Bayes routing), full (4 slots, K = 10, 200 tasks), no_cue, hard_cue (cue noise 0.35 -> ~76% Bayes routing).

| knob | default | meaning |
|---|---|---|
| `n_slots` | `3` | output slots p |
| `d_s` | `3` | input dims per slot |
| `n_mech` | `6` | true mechanism count K |
| `freq` | `1.5` | mechanism roughness |
| `d_c` | `4` | cue dimension |
| `cue_mode` | `noisy` | 'noisy' | 'exact' | 'none' |
| `cue_noise` | `0.2` | cue noise std (unit-norm cue means, K=6, d_c=4, seed 0): 0.1 -> ~100% Bayes routing, 0.2 (default) -> ~95%, 0.35 -> ~76%, 0.6 -> ~53% |
| `n_pool_assignments` | `10` | recurring assignment pool used for training tasks |
| `n_novel` | `6` | novel-composition and novel-slot capabilities (each) |
| `n_tasks` | `40` | training tasks |
| `n_train` | `64` | samples per task |
| `noise` | `0.02` | target noise std |

## 10. Compute budget

calib < 2 CPU-s (analytic) / < 5 CPU-s (MLP) per run; full preset < 2 CPU-min; total < 3 CPU-h. CPU only, 1 BLAS / torch thread per process.

## 11. Evaluation procedure

Independent evaluator clr.evalx (owner EVAL-HARDEN), learner in a separate process receiving only public events and evaluation inputs; scored split 'sealed'; 'dev_anchor' and named extra splits reported separately (R_<split>); randomised capability order; single-sample AND mixed-capability batches; negative controls of §28 (frozen/random learner, shuffled outcomes, no updates, destructive update, tampered state).

## 12. Exclusions

No post-hoc exclusion of seeds or capabilities. Evaluator failures are recorded as FAILED with traceback and re-run once, then reported as failures (never replaced by a successful seed). Learner crashes / non-finite outputs count as failures of that learner (score floor -1 / chance). Runs violating a declared budget are excluded at that budget and listed. Leakage-audit hits (clr.evalx.leakage) or canary detections invalidate the run.

## Deviations

None yet.
