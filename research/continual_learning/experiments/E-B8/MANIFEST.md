# E-B8 — Long-horizon plasticity (100 / 1,000 / 10,000 shifts) (registered design, not yet run)

| field | value |
|---|---|
| experiment id | E-B8 (version 1) |
| status | **registered-design** (generator, tests and dev-seed calibration done; no sealed run) |
| registered | 2026-12-08, agent BENCH (session 2) |
| directive | DIRECTIVE Part 5 §25 E-B8; §11 metrics; §27 baselines and matching; §28 evaluation |
| generator | `src/clr/bench/eb08_long_horizon.py` (FAMILY E-B8, VERSION 1); contract `src/clr/bench/contract.py` (PROTOCOL §3, evalx CHANGELOG v1.1) |
| tests | `tests/test_bench.py` (determinism, no private fields in events, split disjointness, separability) |
| calibration | `results/bench_calibration/CALIBRATION.md` (dev seeds only) |
| evaluator | `src/clr/evalx` (owner EVAL-HARDEN) |
| registry | to be appended to `experiments/REGISTRY.jsonl` by the coordinator / EVAL-HARDEN tooling |

## 1. Scientific question

Do learners sustain plasticity across 100, 1,000 and 10,000 task shifts with few samples per task: acquisition relative to a matched fresh learner, reuse of repeated and long-delayed tasks, and acquisition of mechanisms introduced late?

## 2. Hidden structure

Documented in the module docstring of `src/clr/bench/eb08_long_horizon.py` (evaluator-only ground truth is in `Episode.private` and `Capability.private`; training events carry only `x`, `y`).

## 3. Hypotheses (all [HYP] until a sealed run)

- [HYP] H8a (revised at design stage, see Deviations): fixed-feature exact analytic learners lose acquisition over long horizons once the stationary target exceeds their feature capacity (capacity saturation, not optimisation): late < 0.9 x early at 10,000 shifts and new_mech acquisition near 0. Dev calibration, RF ridge D = 512: early 0.76, late 0.55, new_mech -0.05 [EMP-ours, dev seeds 0-2].
- [HYP] H8b (revised at design stage): MLP + reservoir replay with 4 gradient steps per event does NOT lose plasticity at this scale (late >= early - 0.02 at 10,000 shifts; dev: early 0.90, late 0.91); a loss-of-plasticity claim for any method requires the h10000 preset with input-distribution shifts added (open design item, Q-BENCH-3).
- [HYP] H8c: on repeat and delayed tasks, retention-capable learners start above a fresh learner (positive forward transfer); on new_mech tasks the advantage vanishes.

## 4. Refutation criteria (pre-registered)

- H8a refuted for an analytic learner if its late acquisition >= 0.95 x early at 10,000 shifts (95% CI) without growing its feature map.
- H8b refuted if MLP + replay late acquisition < early - 0.05 (95% CI) at 10,000 shifts.

## 5. Metrics (PROTOCOL §5, computed only by the evaluator)

§5 D (acquisition, learning-curve AUC, early/middle/late, ratio to fresh learner on protocol fresh_tasks), §5 C, §5 G; every metric per task type (repeat, delayed, novel, new_mech).

## 6. Baselines to screen (§27)

RF ridge, RLS, fine-tune, replay, CBP, ReDo, shrink-perturb, DER++, X1 AEN, H1 HDAM, fresh learner (matched).

Screening rule: every listed method on the calib preset, tuned on tuning seeds (<= 8 configurations each), scored on 3 dev seeds; the best 3 survivors per family by dev_anchor final mean, plus the strongest simple baselines (RF ridge, MLP + reservoir replay, fine-tune), go to sealed seeds.

## 7. Matching rules

§27: identical event stream and order for every learner (one presentation of each event; a learner that re-uses its own stored data does so within its declared compute); persistent memory reported for every learner (max over the run, E-B12 accounting) and matched or shown as a Pareto frontier; parameter count, training FLOPs and inference FLOPs reported; equal tuning budget per method (<= 8 configurations, tuning seeds only, selection by dev_anchor final mean); hyper-parameters frozen before any sealed seed is generated. Oracle-routed / privileged variants are run only as labelled diagnostics and never pooled with end-to-end results.

## 8. Seeds

dev/tuning seeds 100-199 (hyper-parameter selection), dev seeds 0-99 (development, calibration; results/bench_calibration used 0-2 and tuning seed 100); sealed seeds: >= 10 per configuration, drawn by the evaluator (clr.evalx.sealed, range [2^32, 2^62), salt outside the repository), recorded as hashes until final. Final claims only from sealed seeds; per-seed values and 95% t-intervals.

## 9. Configurations and difficulty knobs

Presets: h100, h1000, h10000.

| knob | default | meaning |
|---|---|---|
| `n_shifts` | `100` | number of tasks (100 / 1,000 / 10,000) |
| `n_train` | `32` | samples per task (budget per shift) |
| `d_x` | `4` | input dim |
| `n_mech0` | `6` | initial library size |
| `n_new_mech` | `4` | mechanisms introduced later |
| `p_new` | `0.05` | per-shift probability of introducing a new mechanism |
| `new_mech_after` | `20` | no new mechanism before |
| `k_active` | `2` | mechanisms per task |
| `p_repeat` | `0.25` | probability of an exact recent repeat |
| `recent` | `10` | window for repeats |
| `p_delayed` | `0.2` | probability of delayed reuse |
| `delay_min` | `30` | minimum age (in shifts) of the task copied by a delayed reuse |
| `freq` | `1.5` | mechanism roughness |
| `n_eval_caps` | `200` | max capabilities materialised |
| `n_fresh` | `20` | tasks with a matched fresh-learner baseline |

## 10. Compute budget

h100 < 10 CPU-s, h1000 < 2 CPU-min, h10000 < 30 CPU-min per run (prequential evaluation subsampled at 10,000); total < 20 CPU-h; 10,000-shift runs only for screened survivors. CPU only, 1 BLAS / torch thread per process.

## 11. Evaluation procedure

Independent evaluator clr.evalx (owner EVAL-HARDEN), learner in a separate process receiving only public events and evaluation inputs; scored split 'sealed'; 'dev_anchor' and named extra splits reported separately (R_<split>); randomised capability order; single-sample AND mixed-capability batches; negative controls of §28 (frozen/random learner, shuffled outcomes, no updates, destructive update, tampered state).

## 12. Exclusions

No post-hoc exclusion of seeds or capabilities. Evaluator failures are recorded as FAILED with traceback and re-run once, then reported as failures (never replaced by a successful seed). Learner crashes / non-finite outputs count as failures of that learner (score floor -1 / chance). Runs violating a declared budget are excluded at that budget and listed. Leakage-audit hits (clr.evalx.leakage) or canary detections invalidate the run.

## Deviations

- D0 (2026-12-08, design stage, before any sealed seed): hypotheses H8a, H8b were revised after the dev-seed calibration of the two simple learners contradicted the first formulation; original wording: 'H8a: cumulative analytic learners keep late acquisition >= 0.95 x early acquisition at every horizon (no optimisation-induced plasticity loss) but saturate on new_mech tasks when the feature map cannot represent the new mechanism. H8b: MLP + replay shows late acquisition < early - 0.05 at 10,000 shifts (loss of plasticity) unless a plasticity method (CBP, ReDo, shrink-perturb) is added.'. The revision is flagged in-line. No sealed data were generated.
