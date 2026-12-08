# E-B6 — Mechanism revision and recurrence (A -> B -> C -> A -> B) (registered design, not yet run)

| field | value |
|---|---|
| experiment id | E-B6 (version 1) |
| status | **registered-design** (generator, tests and dev-seed calibration done; no sealed run) |
| registered | 2026-12-08, agent BENCH (session 2) |
| directive | DIRECTIVE Part 5 §25 E-B6; §11 metrics; §27 baselines and matching; §28 evaluation |
| generator | `src/clr/bench/eb06_revision.py` (FAMILY E-B6, VERSION 1); contract `src/clr/bench/contract.py` (PROTOCOL §3, evalx CHANGELOG v1.1) |
| tests | `tests/test_bench.py` (determinism, no private fields in events, split disjointness, separability) |
| calibration | `results/bench_calibration/CALIBRATION.md` (dev seeds only) |
| evaluator | `src/clr/evalx` (owner EVAL-HARDEN) |
| registry | to be appended to `experiments/REGISTRY.jsonl` by the coordinator / EVAL-HARDEN tooling |

## 1. Scientific question

When dynamics follow A -> B -> C -> A -> B, do learners revise to the current regime, preserve old regimes, and re-use a regime faster when it recurs than when it first appeared?

## 2. Hidden structure

Documented in the module docstring of `src/clr/bench/eb06_revision.py` (evaluator-only ground truth is in `Episode.private` and `Capability.private`; training events carry only `x`, `y`).

## 3. Hypotheses (all [HYP] until a sealed run)

- [HYP] H6a: cumulative ridge (gamma = 1) does not revise: its current-regime score stays below 0.6 after a full switch (compromise solution).
- [HYP] H6b: discounted ridge, fine-tune and replay revise (current-regime >= 0.8) but show savings <= 0.2 on recurrence.
- [HYP] H6c: versioned / mechanism-library learners reactivate old regimes: savings >= 0.5 and recurrence acquisition within reuse_window events; with sparse shifts, unchanged channels are retained (forgetting < 0.02) while changed channels are revised.

## 4. Refutation criteria (pre-registered)

- H6a refuted if gamma = 1 ridge reaches current-regime >= 0.9 at the end of every phase.
- H6c refuted for a learner if savings < 0.2 (95% CI) on sealed seeds, or unchanged-channel forgetting > 0.05 in the sparse preset.

## 5. Metrics (PROTOCOL §5, computed only by the evaluator)

§5 F (current-regime and recurring-old-regime accuracy; revised cells masked from C), §5 C on unchanged channels (sparse), §5 D prequential error curves; savings = 1 - AUC(recurrence) / AUC(first).

## 6. Baselines to screen (§27)

cumulative ridge (gamma 1), discounted ridge (gamma sweep), RLS, fine-tune, replay, DER++, X3 FML, X1 AEN with versioning, change-point-routed analytic experts.

Screening rule: every listed method on the calib preset, tuned on tuning seeds (<= 8 configurations each), scored on 3 dev seeds; the best 3 survivors per family by dev_anchor final mean, plus the strongest simple baselines (RF ridge, MLP + reservoir replay, fine-tune), go to sealed seeds.

## 7. Matching rules

§27: identical event stream and order for every learner (one presentation of each event; a learner that re-uses its own stored data does so within its declared compute); persistent memory reported for every learner (max over the run, E-B12 accounting) and matched or shown as a Pareto frontier; parameter count, training FLOPs and inference FLOPs reported; equal tuning budget per method (<= 8 configurations, tuning seeds only, selection by dev_anchor final mean); hyper-parameters frozen before any sealed seed is generated. Oracle-routed / privileged variants are run only as labelled diagnostics and never pooled with end-to-end results.

## 8. Seeds

dev/tuning seeds 100-199 (hyper-parameter selection), dev seeds 0-99 (development, calibration; results/bench_calibration used 0-2 and tuning seed 100); sealed seeds: >= 10 per configuration, drawn by the evaluator (clr.evalx.sealed, range [2^32, 2^62), salt outside the repository), recorded as hashes until final. Final claims only from sealed seeds; per-seed values and 95% t-intervals.

## 9. Configurations and difficulty knobs

Presets: calib (ABCAB, 960 samples / phase, full shift), sparse (1 of 3 channels changes), cued (noisy regime cue), long (ABCABCABCABC).

| knob | default | meaning |
|---|---|---|
| `schedule` | `ABCAB` | regime letters per phase, e.g. 'ABCAB', 'ABCABCABC', 'ABACADAE' (novel vs recurring) |
| `phase_len` | `960` | samples per phase (shorter = less time to re-acquire) |
| `shift` | `full` | 'full' (all channels change) or 'sparse' (n_shift_channels change per regime) |
| `n_shift_channels` | `1` | channels whose mechanism differs between regimes (shift='sparse') |
| `cue` | `none` | 'none' (silent switches), 'noisy', 'clean' (observable regime cue) |
| `cue_noise` | `0.5` | cue noise std |
| `d_x` | `4` | input dim |
| `out_dim` | `2` | output channels k |
| `freq` | `1.5` | mechanism roughness |
| `noise` | `0.05` | target noise |
| `reuse_window` | `10` | events after a (re)appearance over which reuse speed is measured |

## 10. Compute budget

< 5 CPU-s per run (calib); long preset < 30 CPU-s; total < 1 CPU-h. CPU only, 1 BLAS / torch thread per process.

## 11. Evaluation procedure

Independent evaluator clr.evalx (owner EVAL-HARDEN), learner in a separate process receiving only public events and evaluation inputs; scored split 'sealed'; 'dev_anchor' and named extra splits reported separately (R_<split>); randomised capability order; single-sample AND mixed-capability batches; negative controls of §28 (frozen/random learner, shuffled outcomes, no updates, destructive update, tampered state).

## 12. Exclusions

No post-hoc exclusion of seeds or capabilities. Evaluator failures are recorded as FAILED with traceback and re-run once, then reported as failures (never replaced by a successful seed). Learner crashes / non-finite outputs count as failures of that learner (score floor -1 / chance). Runs violating a declared budget are excluded at that budget and listed. Leakage-audit hits (clr.evalx.leakage) or canary detections invalidate the run.

## Deviations

None yet.
