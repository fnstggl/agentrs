# E-B3 — Generalisation under protected updates (registered design, not yet run)

| field | value |
|---|---|
| experiment id | E-B3 (version 1) |
| status | **registered-design** (generator, tests and dev-seed calibration done; no sealed run) |
| registered | 2026-12-08, agent BENCH (session 2) |
| directive | DIRECTIVE Part 5 §25 E-B3; §11 metrics; §27 baselines and matching; §28 evaluation |
| generator | `src/clr/bench/eb03_protected_gen.py` (FAMILY E-B3, VERSION 1); contract `src/clr/bench/contract.py` (PROTOCOL §3, evalx CHANGELOG v1.1) |
| tests | `tests/test_bench.py` (determinism, no private fields in events, split disjointness, separability) |
| calibration | `results/bench_calibration/CALIBRATION.md` (dev seeds only) |
| evaluator | `src/clr/evalx` (owner EVAL-HARDEN) |
| registry | to be appended to `experiments/REGISTRY.jsonl` by the coordinator / EVAL-HARDEN tooling |

## 1. Scientific question

How large is the gap between exact preservation of protected samples and real capability retention, measured separately on protected samples, fresh old-task samples, boundary regions, unseen input regions and novel task compositions?

## 2. Hidden structure

Documented in the module docstring of `src/clr/bench/eb03_protected_gen.py` (evaluator-only ground truth is in `Episode.private` and `Capability.private`; training events carry only `x`, `y`).

## 3. Hypotheses (all [HYP] until a sealed run)

- [HYP] H3a: exact-protection methods (H2 slot memory, H3 null-space projection, GPM-disp, OGD-disp) keep the protected split at >= 0.99 of its post-training score, but their fresh-sample (sealed) retention is lower by >= 0.1 (mean) and boundary / unseen_region lower still (as H3's 13-35 pt worst-task losses suggest, STATUS accepted findings).
- [HYP] H3b: cumulative analytic and replay learners show a small protected-vs-fresh gap (< 0.05) but a lower protected score than exact protection.
- [HYP] H3c: novel compositions are solved (>= 0.7) only by learners that represent the shared mechanisms (descriptor 'embedded').

## 4. Refutation criteria (pre-registered)

- H3a refuted for a method if, on >= 8 of 10 sealed seeds, its mean sealed-split forgetting is within 0.02 of its protected-split forgetting.
- H3b refuted if replay or analytic learners show a protected-vs-fresh gap > 0.1.
- H3c is descriptive; no learner >= 0.7 is recorded as an open problem.

## 5. Metrics (PROTOCOL §5, computed only by the evaluator)

§5 A (integrity of the protected closure when declared), §5 B (drift on the protected split), §5 C computed SEPARATELY on protected / sealed / boundary / unseen_region (never pooled), §5 G on novel_*.

## 6. Baselines to screen (§27)

H2 slot memory, H3 (NSP variants), GPM-disp, OGD-disp, EWC, SI, A-GEM, replay, DER++, RF ridge, fine-tune, joint (reference).

Screening rule: every listed method on the calib preset, tuned on tuning seeds (<= 8 configurations each), scored on 3 dev seeds; the best 3 survivors per family by dev_anchor final mean, plus the strongest simple baselines (RF ridge, MLP + reservoir replay, fine-tune), go to sealed seeds.

## 7. Matching rules

§27: identical event stream and order for every learner (one presentation of each event; a learner that re-uses its own stored data does so within its declared compute); persistent memory reported for every learner (max over the run, E-B12 accounting) and matched or shown as a Pareto frontier; parameter count, training FLOPs and inference FLOPs reported; equal tuning budget per method (<= 8 configurations, tuning seeds only, selection by dev_anchor final mean); hyper-parameters frozen before any sealed seed is generated. Oracle-routed / privileged variants are run only as labelled diagnostics and never pooled with end-to-end results.

## 8. Seeds

dev/tuning seeds 100-199 (hyper-parameter selection), dev seeds 0-99 (development, calibration; results/bench_calibration used 0-2 and tuning seed 100); sealed seeds: >= 10 per configuration, drawn by the evaluator (clr.evalx.sealed, range [2^32, 2^62), salt outside the repository), recorded as hashes until final. Final claims only from sealed seeds; per-seed values and 95% t-intervals.

## 9. Configurations and difficulty knobs

Presets: calib (d_x 4, 6 mechanisms, 10 regions with 2 held out, 30 tasks), full (d_x 8, 10 mechanisms, 24 regions, 100 tasks), rough (freq 3).

| knob | default | meaning |
|---|---|---|
| `d_x` | `4` | input dimension |
| `out_dim` | `2` | output dimension k |
| `n_mech` | `6` | library size M |
| `k_active` | `2` | mechanisms per task |
| `freq` | `1.5` | roughness of the mechanisms |
| `n_regions` | `10` | input blobs (incl. held-out ones) |
| `n_heldout_regions` | `2` | blobs never trained (unseen_region) |
| `blob_std` | `0.5` | blob width (smaller = less coverage per task, larger boundary/unseen gap) |
| `region_box` | `2.0` | blob centres uniform in [-box, box]^d |
| `n_heldout_combos` | `4` | combinations never trained |
| `n_tasks` | `30` | trained tasks |
| `n_train` | `64` | samples per task |
| `n_protected` | `16` | protected samples per task |
| `noise` | `0.02` | target noise std |
| `descriptor` | `embedded` | 'embedded' | 'onehot' | 'none' (see docstring) |

## 10. Compute budget

calib < 2 CPU-s per run (analytic) / < 10 CPU-s (MLP); full preset < 1 CPU-min; total < 3 CPU-h. CPU only, 1 BLAS / torch thread per process.

## 11. Evaluation procedure

Independent evaluator clr.evalx (owner EVAL-HARDEN), learner in a separate process receiving only public events and evaluation inputs; scored split 'sealed'; 'dev_anchor' and named extra splits reported separately (R_<split>); randomised capability order; single-sample AND mixed-capability batches; negative controls of §28 (frozen/random learner, shuffled outcomes, no updates, destructive update, tampered state).

## 12. Exclusions

No post-hoc exclusion of seeds or capabilities. Evaluator failures are recorded as FAILED with traceback and re-run once, then reported as failures (never replaced by a successful seed). Learner crashes / non-finite outputs count as failures of that learner (score floor -1 / chance). Runs violating a declared budget are excluded at that budget and listed. Leakage-audit hits (clr.evalx.leakage) or canary detections invalidate the run.

## Deviations

None yet.
