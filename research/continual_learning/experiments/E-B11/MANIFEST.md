# E-B11 — Persistent parametric learning (save, kill, restart, retrieval disabled) (registered design, not yet run)

| field | value |
|---|---|
| experiment id | E-B11 (version 1) |
| status | **registered-design** (generator, tests and dev-seed calibration done; no sealed run) |
| registered | 2026-12-08, agent BENCH (session 2) |
| directive | DIRECTIVE Part 5 §25 E-B11; §11 metrics; §27 baselines and matching; §28 evaluation |
| generator | `src/clr/bench/eb11_persistence.py` (FAMILY E-B11, VERSION 1); contract `src/clr/bench/contract.py` (PROTOCOL §3, evalx CHANGELOG v1.1) |
| tests | `tests/test_bench.py` (determinism, no private fields in events, split disjointness, separability) |
| calibration | `results/bench_calibration/CALIBRATION.md` (dev seeds only) |
| evaluator | `src/clr/evalx` (owner EVAL-HARDEN) |
| registry | to be appended to `experiments/REGISTRY.jsonl` by the coordinator / EVAL-HARDEN tooling |

## 1. Scientific question

Which improvements survive entirely in persistent model state across a full process kill and restart with external episodic retrieval disabled, compared with the original checkpoint?

## 2. Hidden structure

Documented in the module docstring of `src/clr/bench/eb11_persistence.py` (evaluator-only ground truth is in `Episode.private` and `Capability.private`; training events carry only `x`, `y`).

## 3. Hypotheses (all [HYP] until a sealed run)

- [HYP] H11a: deterministic learners with a complete state_dict reproduce their outputs bitwise after restart under identical thread counts and BLAS kernels (consistent with IMPL-N's separate-process tests and RET-G's determinism findings).
- [HYP] H11b: persistent improvement over the original checkpoint equals the pre-kill improvement (difference < 0.01) for parametric learners; for retrieval-based learners it drops by the share carried by retrieval.

## 4. Refutation criteria (pre-registered)

- H11a: a bitwise mismatch under an identical recorded numerical environment is a learner defect (reported per learner), not a protocol failure.
- H11b refuted for a learner if post-restart improvement < pre-kill improvement - 0.01 (95% CI).

## 5. Metrics (PROTOCOL §5, computed only by the evaluator)

§5 B (bitwise flag, max abs / rel difference, numerical environment), §5 C and D across the restart, §5 E (accessible vs recoverable), persistent improvement = score(after restart, retrieval off) - R_orig.

## 6. Baselines to screen (§27)

every survivor of E-B1..E-B10 screening, plus frozen-encoder kNN retrieval (negative control for retrieval) and a learner restarted without loading state (negative control).

Screening rule: every listed method on the calib preset, tuned on tuning seeds (<= 8 configurations each), scored on 3 dev seeds; the best 3 survivors per family by dev_anchor final mean, plus the strongest simple baselines (RF ridge, MLP + reservoir replay, fine-tune), go to sealed seeds.

## 7. Matching rules

§27: identical event stream and order for every learner (one presentation of each event; a learner that re-uses its own stored data does so within its declared compute); persistent memory reported for every learner (max over the run, E-B12 accounting) and matched or shown as a Pareto frontier; parameter count, training FLOPs and inference FLOPs reported; equal tuning budget per method (<= 8 configurations, tuning seeds only, selection by dev_anchor final mean); hyper-parameters frozen before any sealed seed is generated. Oracle-routed / privileged variants are run only as labelled diagnostics and never pooled with end-to-end results.

## 8. Seeds

dev/tuning seeds 100-199 (hyper-parameter selection), dev seeds 0-99 (development, calibration; results/bench_calibration used 0-2 and tuning seed 100); sealed seeds: >= 10 per configuration, drawn by the evaluator (clr.evalx.sealed, range [2^32, 2^62), salt outside the repository), recorded as hashes until final. Final claims only from sealed seeds; per-seed values and 95% t-intervals.

## 9. Configurations and difficulty knobs

Presets: calib (base E-B4, restarts at 50% and 100%), revision (base E-B6), long (base E-B8, 4 restarts).

| knob | default | meaning |
|---|---|---|
| `base` | `E-B4` | base family id (any supervised E-B family) |
| `base_config` | `{}` | config of the base family |
| `restart_fracs` | `[0.5, 1.0]` | restart points as fractions of the event stream (1.0 = after the last event) |
| `tolerance_abs` | `1e-09` | absolute tolerance reported next to bitwise equality |

## 10. Compute budget

base-family cost x (1 + number of restart points) + process start-up (~2-20 s per restart); total < 2 CPU-h. CPU only, 1 BLAS / torch thread per process.

## 11. Evaluation procedure

Independent evaluator clr.evalx (owner EVAL-HARDEN), learner in a separate process receiving only public events and evaluation inputs; scored split 'sealed'; 'dev_anchor' and named extra splits reported separately (R_<split>); randomised capability order; single-sample AND mixed-capability batches; negative controls of §28 (frozen/random learner, shuffled outcomes, no updates, destructive update, tampered state).

## 12. Exclusions

No post-hoc exclusion of seeds or capabilities. Evaluator failures are recorded as FAILED with traceback and re-run once, then reported as failures (never replaced by a successful seed). Learner crashes / non-finite outputs count as failures of that learner (score floor -1 / chance). Runs violating a declared budget are excluded at that budget and listed. Leakage-audit hits (clr.evalx.leakage) or canary detections invalidate the run.

## 13. Notes

The restart is implemented by the evaluator (PROTOCOL §2). Calibration ran a lightweight version (pickle -> fresh interpreter via subprocess -> load -> predict -> compare) for the two simple learners.

## Deviations

None yet.
