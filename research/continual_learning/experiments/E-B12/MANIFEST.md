# E-B12 — Fixed-memory Pareto frontier (registered design, not yet run)

| field | value |
|---|---|
| experiment id | E-B12 (version 1) |
| status | **registered-design** (generator, tests and dev-seed calibration done; no sealed run) |
| registered | 2026-12-08, agent BENCH (session 2) |
| directive | DIRECTIVE Part 5 §25 E-B12; §11 metrics; §27 baselines and matching; §28 evaluation |
| generator | `src/clr/bench/eb12_pareto.py` (FAMILY E-B12, VERSION 1); contract `src/clr/bench/contract.py` (PROTOCOL §3, evalx CHANGELOG v1.1) |
| tests | `tests/test_bench.py` (determinism, no private fields in events, split disjointness, separability) |
| calibration | `results/bench_calibration/CALIBRATION.md` (dev seeds only) |
| evaluator | `src/clr/evalx` (owner EVAL-HARDEN) |
| registry | to be appended to `experiments/REGISTRY.jsonl` by the coordinator / EVAL-HARDEN tooling |

## 1. Scientific question

At each fixed total persistent-memory budget (all statistics, optimiser state, routing state, archives, checkpoints, indexes and parameters), which architecture gives the strongest retention and transfer?

## 2. Hidden structure

Documented in the module docstring of `src/clr/bench/eb12_pareto.py` (evaluator-only ground truth is in `Episode.private` and `Capability.private`; training events carry only `x`, `y`).

## 3. Hypotheses (all [HYP] until a sealed run)

- [HYP] H12a (revised at design stage, see Deviations): with dense O(D^2) statistics, full-covariance analytic learners are dominated at small budgets by compact networks with small replay buffers (dev calibration on base E-B4: MLP + replay >= RF ridge at every budget from 16 KiB to 4 MiB, e.g. 0.12 vs 0.06 at 16 KiB [EMP-ours, dev seeds 0-2]); analytic methods reach the frontier only with structured state (diagonal / block / sparse / low-rank statistics, H1 tensor-product features).
- [HYP] H12b: architectures whose memory grows with the number of facts or tasks (slot memories, raw archives) fall off the frontier on long horizons (base E-B8).

## 4. Refutation criteria (pre-registered)

- H12a refuted if a dense-statistics analytic learner is on the sealed-seed frontier at a budget <= 64 KiB, or if no structured-state analytic variant reaches the frontier at any budget.
- Any run whose max persistent bytes exceed its budget is excluded at that budget (never re-scored).

## 5. Metrics (PROTOCOL §5, computed only by the evaluator)

final sealed mean, worst-capability forgetting, acquisition, novel-composition score per budget; Pareto set over (bytes, score) drawn 'strict' and 'regenerable-excluded'; train / inference FLOPs alongside.

## 6. Baselines to screen (§27)

RF ridge (D sized to budget), RLS, replay (hidden width + buffer sized to budget, fixed 50/50 rule), DER++, H2 slot memory, H1 HDAM, X1 AEN, X3 FML, GPM-disp (bases counted).

Screening rule: every listed method on the calib preset, tuned on tuning seeds (<= 8 configurations each), scored on 3 dev seeds; the best 3 survivors per family by dev_anchor final mean, plus the strongest simple baselines (RF ridge, MLP + reservoir replay, fine-tune), go to sealed seeds.

## 7. Matching rules

§27: identical event stream and order for every learner (one presentation of each event; a learner that re-uses its own stored data does so within its declared compute); persistent memory reported for every learner (max over the run, E-B12 accounting) and matched or shown as a Pareto frontier; parameter count, training FLOPs and inference FLOPs reported; equal tuning budget per method (<= 8 configurations, tuning seeds only, selection by dev_anchor final mean); hyper-parameters frozen before any sealed seed is generated. Oracle-routed / privileged variants are run only as labelled diagnostics and never pooled with end-to-end results.

## 8. Seeds

dev/tuning seeds 100-199 (hyper-parameter selection), dev seeds 0-99 (development, calibration; results/bench_calibration used 0-2 and tuning seed 100); sealed seeds: >= 10 per configuration, drawn by the evaluator (clr.evalx.sealed, range [2^32, 2^62), salt outside the repository), recorded as hashes until final. Final claims only from sealed seeds; per-seed values and 95% t-intervals.

## 9. Configurations and difficulty knobs

Presets: calib (base E-B4), capacity (base E-B2), long (base E-B8); budgets 16 KiB ... 4 MiB.

| knob | default | meaning |
|---|---|---|
| `base` | `E-B4` | base family id |
| `base_config` | `{}` | base family config |
| `budgets_bytes` | `[16384, 65536, 262144, 1048576, 4194304]` | persistent-memory budgets (bytes, max over the run) |

## 10. Compute budget

5 budgets x ~8 architectures x 10 sealed seeds x base cost; total < 5 CPU-h for base E-B4. CPU only, 1 BLAS / torch thread per process.

## 11. Evaluation procedure

Independent evaluator clr.evalx (owner EVAL-HARDEN), learner in a separate process receiving only public events and evaluation inputs; scored split 'sealed'; 'dev_anchor' and named extra splits reported separately (R_<split>); randomised capability order; single-sample AND mixed-capability batches; negative controls of §28 (frozen/random learner, shuffled outcomes, no updates, destructive update, tampered state).

## 12. Exclusions

No post-hoc exclusion of seeds or capabilities. Evaluator failures are recorded as FAILED with traceback and re-run once, then reported as failures (never replaced by a successful seed). Learner crashes / non-finite outputs count as failures of that learner (score floor -1 / chance). Runs violating a declared budget are excluded at that budget and listed. Leakage-audit hits (clr.evalx.leakage) or canary detections invalidate the run.

## Deviations

- D0 (2026-12-08, design stage, before any sealed seed): hypotheses H12a were revised after the dev-seed calibration of the two simple learners contradicted the first formulation; original wording: 'H12a: on structured streams (base E-B4) analytic learners dominate at small budgets (their state is O(D^2) and independent of stream length), replay-based networks at large budgets; the frontiers cross.'. The revision is flagged in-line. No sealed data were generated.
