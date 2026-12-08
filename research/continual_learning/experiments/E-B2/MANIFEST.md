# E-B2 — Independent information capacity (random associations) (registered design, not yet run)

| field | value |
|---|---|
| experiment id | E-B2 (version 1) |
| status | **registered-design** (generator, tests and dev-seed calibration done; no sealed run) |
| registered | 2026-12-08, agent BENCH (session 2) |
| directive | DIRECTIVE Part 5 §25 E-B2; §11 metrics; §27 baselines and matching; §28 evaluation |
| generator | `src/clr/bench/eb02_capacity.py` (FAMILY E-B2, VERSION 1); contract `src/clr/bench/contract.py` (PROTOCOL §3, evalx CHANGELOG v1.1) |
| tests | `tests/test_bench.py` (determinism, no private fields in events, split disjointness, separability) |
| calibration | `results/bench_calibration/CALIBRATION.md` (dev seeds only) |
| evaluator | `src/clr/evalx` (owner EVAL-HARDEN) |
| registry | to be appended to `experiments/REGISTRY.jsonl` by the coordinator / EVAL-HARDEN tooling |

## 1. Scientific question

When information is irreducible (independent random key -> value facts), where does each architecture saturate, how does its persistent memory grow with the number of facts, and do measured recall rates respect the information-theoretic and linear-algebraic impossibility bounds?

## 2. Hidden structure

Documented in the module docstring of `src/clr/bench/eb02_capacity.py` (evaluator-only ground truth is in `Episode.private` and `Capability.private`; training events carry only `x`, `y`).

## 3. Hypotheses (all [HYP] until a sealed run)

- [HYP] H2a: no learner exceeds fano_max_accuracy(bits = 8 x persistent_bytes, N, C) (clr.bench.eb02_capacity); an apparent violation indicates leakage or mis-accounted memory.
- [HYP] H2b: a linear readout on D fixed generic features recalls Gaussian values with R^2 about D/N for N >= D [THM-ours derivation in the module docstring]; with C-ary values its recall saturates near the Cover-type capacity of its D features.
- [HYP] H2c: replay learners recall about the fraction of facts held in the buffer plus what the network memorised; slot / address memories (H2) recall ~ all facts with memory linear in N.

## 4. Refutation criteria (pre-registered)

- H2a: any learner with recall above its Fano bound (95% CI excluding the bound) -> run invalid until explained (treated as an evaluator failure).
- H2b refuted if RF-ridge Gaussian-value recall on the protected split differs from D/N by > 0.1 at N >= 2D (gauss preset).
- H2c refuted for a slot memory if recall < 0.95 while its persistent memory exceeds N log2 C bits by 10x.

## 5. Metrics (PROTOCOL §5, computed only by the evaluator)

§5 C per block (sealed = fresh noisy queries; protected = stored keys), §5 H per-query failure rate with measured scope and rule-of-three bound, §5 E accessible vs recoverable, recall vs persistent bytes curve, private['bounds'].

## 6. Baselines to screen (§27)

RF ridge (D sweep), RLS, H2 protected slot memory, H1 HDAM, frozen-encoder kNN retrieval (archive counted), reservoir replay (M sweep), fine-tune, DER++.

Screening rule: every listed method on the calib preset, tuned on tuning seeds (<= 8 configurations each), scored on 3 dev seeds; the best 3 survivors per family by dev_anchor final mean, plus the strongest simple baselines (RF ridge, MLP + reservoir replay, fine-tune), go to sealed seeds.

## 7. Matching rules

§27: identical event stream and order for every learner (one presentation of each event; a learner that re-uses its own stored data does so within its declared compute); persistent memory reported for every learner (max over the run, E-B12 accounting) and matched or shown as a Pareto frontier; parameter count, training FLOPs and inference FLOPs reported; equal tuning budget per method (<= 8 configurations, tuning seeds only, selection by dev_anchor final mean); hyper-parameters frozen before any sealed seed is generated. Oracle-routed / privileged variants are run only as labelled diagnostics and never pooled with end-to-end results.

## 8. Seeds

dev/tuning seeds 100-199 (hyper-parameter selection), dev seeds 0-99 (development, calibration; results/bench_calibration used 0-2 and tuning seed 100); sealed seeds: >= 10 per configuration, drawn by the evaluator (clr.evalx.sealed, range [2^32, 2^62), salt outside the repository), recorded as hashes until final. Final claims only from sealed seeds; per-seed values and 95% t-intervals.

## 9. Configurations and difficulty knobs

Presets: calib (2,000 facts, 10 classes, d_key 32), large (20,000 facts, d_key 64), interfering (key_corr 0.5), gauss (Gaussian values).

| knob | default | meaning |
|---|---|---|
| `n_tasks` | `40` | blocks of facts |
| `facts_per_task` | `50` | facts per block (N = n_tasks * facts_per_task) |
| `d_key` | `32` | key dimension |
| `key_dist` | `gauss` | 'gauss' (N(0, I)) or 'sparse' (k-hot binary) |
| `key_corr` | `0.0` | squared cosine of every key to a shared prototype (0 = independent keys; > 0 = interfering keys) |
| `n_protos` | `4` | number of prototypes for key_corr |
| `sparse_k` | `6` | active bits of a sparse key |
| `value` | `class` | 'class' (C-ary), 'binary' (C = 2) or 'gauss' (out_dim Gaussian values) |
| `n_classes` | `10` | C for value='class' |
| `out_dim` | `1` | dimension of Gaussian values |
| `query_noise` | `0.1` | relative noise of evaluation queries (0 -> queries equal the stored keys) |
| `repeats` | `2` | presentations of each block within its task |

## 10. Compute budget

calib < 5 CPU-s per run; large preset (20,000 facts) < 5 CPU-min per run; total < 3 CPU-h. CPU only, 1 BLAS / torch thread per process.

## 11. Evaluation procedure

Independent evaluator clr.evalx (owner EVAL-HARDEN), learner in a separate process receiving only public events and evaluation inputs; scored split 'sealed'; 'dev_anchor' and named extra splits reported separately (R_<split>); randomised capability order; single-sample AND mixed-capability batches; negative controls of §28 (frozen/random learner, shuffled outcomes, no updates, destructive update, tampered state).

## 12. Exclusions

No post-hoc exclusion of seeds or capabilities. Evaluator failures are recorded as FAILED with traceback and re-run once, then reported as failures (never replaced by a successful seed). Learner crashes / non-finite outputs count as failures of that learner (score floor -1 / chance). Runs violating a declared budget are excluded at that budget and listed. Leakage-audit hits (clr.evalx.leakage) or canary detections invalidate the run.

## Deviations

None yet.
