# E-B1 — Exact compatible learning with known intrinsic rank (registered design, not yet run)

| field | value |
|---|---|
| experiment id | E-B1 (version 1) |
| status | **registered-design** (generator, tests and dev-seed calibration done; no sealed run) |
| registered | 2026-12-08, agent BENCH (session 2) |
| directive | DIRECTIVE Part 5 §25 E-B1; §11 metrics; §27 baselines and matching; §28 evaluation |
| generator | `src/clr/bench/eb01_exact.py` (FAMILY E-B1, VERSION 1); contract `src/clr/bench/contract.py` (PROTOCOL §3, evalx CHANGELOG v1.1) |
| tests | `tests/test_bench.py` (determinism, no private fields in events, split disjointness, separability) |
| calibration | `results/bench_calibration/CALIBRATION.md` (dev seeds only) |
| evaluator | `src/clr/evalx` (owner EVAL-HARDEN) |
| registry | to be appended to `experiments/REGISTRY.jsonl` by the coordinator / EVAL-HARDEN tooling |

## 1. Scientific question

On fully compatible linear streams with known, growing intrinsic rank, does a continual learner (i) reproduce the joint least-squares solution, (ii) track the intrinsic rank, and (iii) stay plastic for LATE, LOW-ENERGY, independent directions (energy 1e-6 relative to ordinary directions)?

## 2. Hidden structure

Documented in the module docstring of `src/clr/bench/eb01_exact.py` (evaluator-only ground truth is in `Episode.private` and `Capability.private`; training events carry only `x`, `y`).

## 3. Hypotheses (all [HYP] until a sealed run)

- [HYP] H1a: exact sufficient-statistic / minimum-norm learners (lam <= 1e-10 or a rank rule calibrated to float64 rounding) reach R^2 >= 0.999 on every task, low-energy task and the span capability (noise 0).
- [HYP] H1b: shrinkage-based learners (ridge lam >= 1e-3 on random features) and hard ICL with a fixed relative rank threshold >= 1e-6 keep ordinary tasks (R^2 >= 0.99) but lose low-energy tasks (R^2 < 0.5). Dev calibration already shows this for RF ridge [EMP-ours, dev seeds, results/bench_calibration].
- [HYP] H1c: gradient learners (fine-tune, MLP + reservoir replay) do not reach R^2 >= 0.9 on low-energy tasks at matched data.

## 4. Refutation criteria (pre-registered)

- H1a refuted for a learner if its low-energy-task sealed R^2 < 0.99 on >= 2 of 10 sealed seeds (noise = 0), or its span R^2 < 0.999.
- H1b refuted if RF ridge (lam = 1e-3, D = 512) reaches mean low-energy sealed R^2 >= 0.9.
- Rank tracking refuted for a rank-reporting learner if diagnostics()['rank'] differs from private rank_after_task at any boundary on >= 2 sealed seeds.

## 5. Metrics (PROTOCOL §5, computed only by the evaluator)

§5 B (drift of span predictions vs the float64 minimum-norm joint reference: abs, rel, bitwise flag, cond), §5 C on task capabilities, §5 D (acquisition of each task; low-energy tasks reported separately), rank diagnostic vs private['rank_after_task'], unit_probe split.

## 6. Baselines to screen (§27)

joint minimum-norm LS (reference, not continual), cumulative ridge / RLS (lam sweep incl. 1e-12), hard ICL and relaxed ICL (src/clr/icl), GPM-disp / OGD-disp on a linear model, fine-tune, MLP + reservoir replay, architecture variants that claim exactness (X1 AEN, H1 HDAM, H3).

Screening rule: every listed method on the calib preset, tuned on tuning seeds (<= 8 configurations each), scored on 3 dev seeds; the best 3 survivors per family by dev_anchor final mean, plus the strongest simple baselines (RF ridge, MLP + reservoir replay, fine-tune), go to sealed seeds.

## 7. Matching rules

§27: identical event stream and order for every learner (one presentation of each event; a learner that re-uses its own stored data does so within its declared compute); persistent memory reported for every learner (max over the run, E-B12 accounting) and matched or shown as a Pareto frontier; parameter count, training FLOPs and inference FLOPs reported; equal tuning budget per method (<= 8 configurations, tuning seeds only, selection by dev_anchor final mean); hyper-parameters frozen before any sealed seed is generated. Oracle-routed / privileged variants are run only as labelled diagnostics and never pooled with end-to-end results.

## 8. Seeds

dev/tuning seeds 100-199 (hyper-parameter selection), dev seeds 0-99 (development, calibration; results/bench_calibration used 0-2 and tuning seed 100); sealed seeds: >= 10 per configuration, drawn by the evaluator (clr.evalx.sealed, range [2^32, 2^62), salt outside the repository), recorded as hashes until final. Final claims only from sealed seeds; per-seed values and 95% t-intervals.

## 9. Configurations and difficulty knobs

Presets: calib (d = 64, 30 tasks, 6 low-energy tasks, energy 1e-6), full (d = 256, 200 tasks, 20 low-energy, energy 1e-8, cond 1e3), hard_noise (noise 0.01: low-energy directions become statistically hard), easy_low (energy 1e-4).

| knob | default | meaning |
|---|---|---|
| `d_in` | `64` | ambient input dimension d (must exceed the final rank) |
| `out_dim` | `3` | outputs k of W* |
| `n_tasks` | `30` | number of tasks (the last n_low_tasks of them are low-energy tasks) |
| `new_dims` | `2` | new independent directions introduced by each ordinary task |
| `reuse_dims` | `2` | previously introduced directions re-used by each ordinary task (compatibility, overlap) |
| `energy_spread` | `100.0` | ordinary direction energies log-uniform in [1/energy_spread, 1] (conditioning) |
| `n_low_tasks` | `6` | late low-energy tasks at the end of the stream |
| `low_dims` | `1` | new directions per low-energy task |
| `low_energy` | `1e-06` | variance of the low-energy directions. Dev seed 100, RF ridge D=512: 1e-4 is still learned at lam=1e-3; 1e-6 (default) is lost for every lam in {1e-3, 0.1, 10} while ordinary tasks stay at R^2 ~ 1; 1e-8 stresses float64 rank decisions |
| `noise` | `0.0` | target noise std (0 = exact regime; > 0 makes low-energy directions statistically hard) |
| `n_train` | `48` | training samples per task |
| `n_eval` | `128` | samples per evaluation split |
| `batch` | `16` | rows per event |

## 10. Compute budget

calib preset: < 1 CPU-s per (learner, seed) for analytic learners; full preset (d = 256, 200 tasks) < 2 CPU-min per run; total < 2 CPU-h for 10 sealed seeds x ~10 learners. CPU only, 1 BLAS / torch thread per process.

## 11. Evaluation procedure

Independent evaluator clr.evalx (owner EVAL-HARDEN), learner in a separate process receiving only public events and evaluation inputs; scored split 'sealed'; 'dev_anchor' and named extra splits reported separately (R_<split>); randomised capability order; single-sample AND mixed-capability batches; negative controls of §28 (frozen/random learner, shuffled outcomes, no updates, destructive update, tampered state).

## 12. Exclusions

No post-hoc exclusion of seeds or capabilities. Evaluator failures are recorded as FAILED with traceback and re-run once, then reported as failures (never replaced by a successful seed). Learner crashes / non-finite outputs count as failures of that learner (score floor -1 / chance). Runs violating a declared budget are excluded at that budget and listed. Leakage-audit hits (clr.evalx.leakage) or canary detections invalidate the run.

## Deviations

None yet.
