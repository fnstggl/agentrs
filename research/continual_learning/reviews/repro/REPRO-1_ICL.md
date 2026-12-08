# REPRO-1 — item 1: ICL compatible learning, rank-driven growth and the reported failure modes

Reviewer: REPRO-1 (session 2; built nothing in Round 1). Builder: ICL-IMPL (session 1, no longer running).
DIRECTIVE Part 5 §33 item 1. Date 2026-12-08, ~21:37–22:10 UTC. CPUs 98-100 (from ~21:50 UTC 98-99), 1 BLAS thread.

## 1. Claims under test (quoted)

| id | claim | source |
|---|---|---|
| I1 | "float64 with drift-aware thresholds: error ≤ 5.2e-12, retention residual ≤ 6.5e-12, held-out prediction error ≤ 5.3e-14 … float32 ≤ 8e-5 unless a weak direction falls below threshold" (T=1000, n=64) | `results/icl/REPORT.md:25-28`; `kb/claims.md:185` (C-ICL-3); DIRECTIVE.md:916 "Compatible noise-free streams exhibited exact retention over 1,000 tasks." |
| I2 | "E4 growth tracks intrinsic rank (T=1000): final width = r*+1 (bias) for r* ∈ {8,16,32}; ICL floats 603/1,139/2,211 … late plasticity ratio 1.000 when task 1000 brings new directions" | `results/icl/REPORT.md:37-38`; `kb/claims.md:190` (C-ICL-8) |
| I3 | "Paper-literal rank rule … accepts rounding noise as constraints in 33-100% of 1,000-task runs (r* ∈ {16,32}): parameter error up to 0.53 vs joint … in-distribution R² hides it" | `results/icl/REPORT.md:41-43`; `kb/claims.md:186` (C-ICL-4) |
| I4 | "App. F 'no orthogonality issue' fails: literal single-projection CMF collapses at r*=64 (rank 128, ‖KᵀK−I‖=64, 3/3 seeds, both precisions)" | `results/icl/REPORT.md:44-45`; `kb/claims.md:187` (C-ICL-5); `kb/disagreements.md:36` (D-ICL-1) |
| I5 | "multiplicative basis drift … θ_t ≈ (1+cκ_t)θ_{t−1} (fit log θ = −35 + 0.10 Σ log(1+κ), r = 0.85) … all 12 variant×seed runs … accepted spurious directions; span forms reached angle 1.0 … by t = 700-1000 (E1b). Re-anchoring on the O(d²) Gram statistic fixes f64 (0/6 spurious, error ≤ 2.8e-7) but not f32 (0.65-2.5 …)" | `results/icl/REPORT.md:46-50`; `kb/claims.md:188-189` (C-ICL-6, C-ICL-7) |

Builder evidence: `results/icl/E1.json|md`, `E1b`, `E2`, `E4` (written 10:42–11:09 UTC), code `src/clr/icl/` and
`experiments/icl/run_icl.py` [CODE @eee3751b3], manifest `experiments/icl/MANIFEST.md`.

## 2. What I ran

**(a) builder-code rerun** — the builder's unmodified experiment functions, imported from `experiments/icl/run_icl.py`;
only the output directory is redirected (`reviews/repro/code/REPRO-1/icl/rerun_builder_icl.py`):
```
cd research/continual_learning; export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 98 /workspace/venvs/clr/bin/python reviews/repro/code/REPRO-1/icl/rerun_builder_icl.py {E1,E1b,E2,E4} --seeds 0 1 2 --tag orig
taskset -c 99 ... rerun_builder_icl.py {E1,E1b,E4} --seeds 11 12 13 --tag new
OMP_NUM_THREADS=2 ... taskset -c 98-99 ... rerun_builder_icl.py E1b --seeds 0 1 2 --tag orig_omp2    # builder's thread count
python reviews/repro/code/REPRO-1/icl/compare_builder.py E1 E1b E2 E4          # field-by-field vs results/icl/*.json
```
**(b) independent implementation** — `reviews/repro/code/REPRO-1/icl/indep_icl.py`, written from Peng et al. §3.1.2 /
§3.2.2 (as restated in `results/icl/REPORT.md`, `src/clr/icl/paper.py` docstring); it does not import `clr.icl`.
Deliberate differences: own generators (SVD-based orthonormal bases, own RNG layout); null form with the explicit
full-SVD null basis; span form with a column-pivoted QR + least-squares fit of the new coefficients; reference =
exact ground truth `E Eᵀ w*` (cross-checked with a pseudo-inverse of the stacked data, agreement ≤ 7.9e-14); own rank
rules: `np` = numpy `matrix_rank` default on the *projected* matrix, `ref` = `max(m,q)·eps·‖X_t‖` (the builder's
"paper-literal" definition), `sqrt` = `sqrt(eps)·‖X_t‖` (my conservative rule, NOT the builder's drift-aware rule).
```
taskset -c 100 /workspace/venvs/clr/bin/python reviews/repro/code/REPRO-1/icl/indep_icl.py {clr,growth,drift,cmf} --seeds 0 1 2 1001 1002 1003
```
Outputs: `reviews/repro/code/REPRO-1/out/icl_{orig,new,orig_omp2,indep}/`, comparison `out/icl_compare_orig.json`.
Compute: ≈ 5 CPU-min in total. Environment (`clr.verify.numerical_env()`, stored in every output): Python 3.12.16,
numpy 2.5.4, scipy 1.18.1, scipy-openblas 0.3.34 (arch SkylakeX, 1 thread), torch 2.14.1+cpu, Intel Xeon Gold 6330,
AVX-512, subnormals preserved.

## 3. Results

### 3.1 Builder-code rerun: bitwise reproducibility
| exp | numeric fields compared (timings excluded) | bitwise equal | differences |
|---|---|---|---|
| E1 (seeds 0-2) | 19,367 | **19,367** | none |
| E2 (seeds 0-2) | 2,532 | 2,382 | only `sin`-type metrics at rounding level (max 8.8e-15 vs 2.3e-15); every rank / spurious / orthogonality / retention column of `E2.md` identical |
| E4 (seeds 0-2) | 1,404 | 1,371 | span-gram rows only (pred_drift 7.95e-15 vs 6.44e-15) |
| E1b (seeds 0-2), 1 thread | 3,508 | 2,837 | 37-48 fields in every variant |
| E1b (seeds 0-2), **2 threads (builder's setting)** | 3,508 | 3,096 | **only span-gram rows**; all other variants bitwise identical, growth fit identical (slope 0.1023, r 0.849) |

Two findings: (i) the BLAS thread count changes E1b bits (consistent with RET-G's determinism finding); (ii) the
committed **E1b span-gram float32 rows are stale**: `src/clr/icl/paper.py` was modified at 11:19:10 UTC ("S is always
accumulated in float64", `paper.py` `ICLRegressionSpan.__init__`) after `results/icl/E1b.json` was written (11:06:28);
both were committed together in eee3751b3. The committed code gives err_w 3.7e-2 / 8.4e-1 and retention 0.12 / 4.9
(r* 48 / 60) where `E1b.md` shows 0.65 / 2.5 and 2.1 / 9.5. The qualitative conclusion ("f32 re-anchoring fails") stands.

### 3.2 I1 — exact retention over 1,000 compatible noise-free tasks
| run | variant | runs | rank errors | err vs joint (max) | retention residual (max) | held-out pred err (max) |
|---|---|---|---|---|---|---|
| builder rerun, seeds 0-2 | null-safe / span-safe f64 | 18 / 18 | 0 / 0 | 5.2e-12 / 3.2e-12 | 6.5e-12 / 2.1e-12 | 5.3e-14 / 3.1e-14 |
| builder rerun, seeds 11-13 | null-safe / span-safe f64 | 18 / 18 | 0 / 0 | 8.3e-13 / 6.1e-13 | 1.3e-12 / 4.4e-13 | 4.5e-14 / 1.6e-14 |
| independent, 6 seeds | null-`sqrt` f64 | 36 | 0 | 8.1e-12 | 6.1e-12 | 1.1e-13 |
| independent, 6 seeds | span-`sqrt` f64 | 36 | 0 | 3.4e-11 | 3.4e-11 | 6.5e-13 |
| builder rerun, seeds 0-2 / 11-13 | span-safe f32 | 18 / 18 | 2 / 1 missed | 6.5e-5 / 8.0e-5 | 1.3e-2 / 1.6e-1 | 1.6e-5 / 2.6e-6 |
| independent, 6 seeds | span-`sqrt` / null-`sqrt` f32 | 36 / 36 | 0 / 0 | **2.9e-2** / 1.3e-3 | 9.1e-2 / 9.5e-4 | 5.9e-4 / 2.8e-5 |

(r* ∈ {16,32,64}, cond ∈ {1, 1e3}, n = 64, m = 4, task rank 2.) Tolerance, not bitwise: exactness holds to 1e-11–1e-12
relative. A finer point the claim does not state [EMP-ours]: once the width saturates, later tasks produce ρ = 0 and the
state is **bitwise frozen**, so predictions on tasks learned after the last expansion are bitwise identical at T = 1000
(10/11 probed tasks in every f64 `sqrt` run; the 11th, task 0, was learned before saturation → tolerance only).
Float32: the "≤ 8e-5" figure is implementation-dependent — my float32 runs had no rank error yet reached 2.9e-2
(span, r* = 64, cond 1e3). Side claims in E1 reproduced in both seed sets: Evron memoryless projection forgets (past
residual 0.82–17 / 0.60–6.9), OGD reaches 1e-8 of ICL in 47/48 task updates, Prop. 4 ≤ 1.6e-16, Example 1 gap 1.000.

### 3.3 I2 — rank-driven growth (width = intrinsic rank)
- Builder rerun (both seed sets): ICL span final width 9 / 17 / 33 and 603 / 1,139 / 2,211 floats for r* = 8/16/32,
  forgetting 0.0, late plasticity ratio 1.0, 4 new-information tasks among the last 100 (late novelty) — identical to
  `E4.md`. **Scope note:** in the same E4 table the late-novelty run (r* = 48 + bias, joint rank 49) ends at width **50**
  in 6/6 seeds (one spurious direction; span-gram: 49), so "width = intrinsic rank" holds in the builder's
  implementation only for the non-late configurations — this is the I5 drift, visible inside E4.
- Independent (48 runs: r* ∈ {8,16,32,48-late} × bias × 6 seeds, `sqrt` rule): final width = r* (no bias) and r*+1
  (bias) = joint data rank in **48/48** runs; width trajectory e.g. r* = 32: 2 → 20 → 32 (t = 1, 10, 50); floats
  528/1,056/2,112 (no bias), 603/1,139/2,211 (bias, matching the builder exactly). Late novelty: 4 tasks with new
  directions among the last 100, all learned (residual after learning ≤ 4.2e-8; ≤ 1.3e-10 for seeds 0-2).

### 3.4 I3 — literal rank rule
| run | rule | spurious runs (r* ∈ {16,32}) | err vs joint (max) | training retention (max) | held-out (max) |
|---|---|---|---|---|---|
| builder rerun seeds 0-2 | null-literal / span-literal f64 | 8/12 / 4/12 | 0.53 / 0.30 | 2.0e-12 / 4.5e-13 | 1.4e-14 / 7.9e-15 |
| builder rerun seeds 11-13 | null-literal / span-literal f64 | 11/12 / 5/12 | 0.39 / 0.53 | 3.8e-13 / 4.4e-13 | 1.5e-14 / 1.6e-14 |
| independent `ref` (same threshold definition) | null / span f64 | 20/24 / 8/24 | 0.40 / 3.8 | 5.3e-13 / 1.4e-12 | 9.6e-15 / 9.5e-14 |
| independent `np` (numpy default on projected matrix) | null / span f64 | 24/24 / 24/24 | 4.4e2 / 2.1e3 | 6.3e-12 / 3.8 | 1.1e-13 / 0.31 |

Reproduced: the literal rule accepts rounding noise in a large fraction of runs, the parameter error is O(0.1–1) and
training/held-out in-distribution errors stay at rounding level ("in-distribution hides it"). Numpy's default
`matrix_rank` threshold applied to the projected matrix is far worse (every run).

### 3.5 I4 — CMF orthogonality (n = 128, T = 1000, 5 columns/task in a 1–3-dim subspace of U*)
| run | update | r* = 16 | r* = 64 |
|---|---|---|---|
| builder rerun seeds 0-2 (= `E2.md`) | cmf-literal (1 projection, machine thr.) | 0/6 spurious, orth 2.1e-14 | 6/6 collapse: rank err 64, ‖KᵀK−I‖ = 64.0, f64 and f32 |
| builder rerun | cmf-safe (2 proj., drift-aware) | exact (orth 1.6e-15) | exact (sin 1.6e-14) |
| independent | 1 projection, `ref` | 0/12 | **9/12 collapse** (f64 5/6, f32 4/6): 128 columns, ‖KᵀK−I‖₂ = 64.0, range rank 64–95 |
| independent | 1 projection, `np` | 12/12 collapse (128 columns) | 12/12 collapse |
| independent | 2 projections, `ref` | 0/12 | 1/12 (f64 seed 2: one spurious orthonormal direction, out-of-span angle 1.0) |
| independent | 2 projections, `sqrt` | 0/12, orth 2.2e-15 | 0/12, orth 4.9e-15, out-of-span 1.2e-13 |

Reproduced (frequency seed-dependent: 9/12 instead of 6/6). The second projection alone was not sufficient in 1/12 of
my runs; the threshold matters as well (consistent with the builder's "second projection plus drift-aware threshold").

### 3.6 I5 — multiplicative basis drift and Gram re-anchoring (late novelty, n = 64, k = 2, 16 samples/task)
| run | variant | spurious (f64) | out-of-span angle, final | err vs joint f64 (max) |
|---|---|---|---|---|
| builder rerun seeds 0-2 | span-literal / span-safe / null-safe | 6/6 each | 1.0 / 1.0 / ≤ 1.3e-9 | 25 / 1.6 / 0.54 |
| builder rerun seeds 11-13 | span-literal / span-safe / null-safe | 6/6 each | 1.0 / 1.0 / ≤ 6.6e-9 | 5.1 / 3.1 / 0.64 |
| builder rerun seeds 0-2 / 11-13 | span-gram f64 | 0/6 / 0/6 | ≤ 6.6e-12 / ≤ 7.2e-12 | 2.8e-7 / **2.2e-6** |
| independent | span 2-pass `ref` / span 1-pass `ref` / null `ref` | 12/12 each | 1.0 (median) | 6.7e2 / 3.9 / 37 |
| independent | span 2-pass `sqrt` / null `sqrt` | 1/12 / 4/12 (all at t = 1000) | 3e-10–3e-8 median (max 1.0) | 0.31 / 0.78 |
| independent | span + Gram re-anchoring | 0/12 | ≤ 5.8e-14 | 3.8e-9 |
| independent, f32 | span + Gram re-anchoring | 0/12 | ≤ 1.7e-7 | 2.8 (retention 14) |

Growth fit log(angle) = a + c·Σ log(1+κ) (span, f64, checkpoints before the first spurious event): builder rerun
c = 0.102 (r 0.85, n 33; bitwise = committed), new seeds c = 0.141 (r 0.91, n 30), independent c = 0.043 (r 0.75,
n 52; my κ uses pivoted-QR diagonals). Reproduced qualitatively: angles grow by 6–8 orders of magnitude from 1e-16
before any spurious acceptance and every machine-threshold variant eventually accepts a spurious direction (angle → 1);
the constant c is not stable across seeds/implementations (0.04–0.14), so the "≈ 0.10" law is descriptive only.
Re-anchoring on the float64 Gram statistic removes the drift in float64 (0/24 spurious across both codes) but the
error bound "≤ 2.8e-7" is seed-dependent (2.2e-6 for seeds 11-13); it fails in float32 in both codes.

## 4. Verdict

**Reproduced, with scope narrower than the headline** [EMP-ours, builder-code rerun + independent implementation]:
- I1 float64 exact retention over 1,000 compatible noise-free tasks: reproduced as *tolerance* exactness
  (≤ 3.4e-11 relative across two codes, 9 seeds); bitwise only for tasks learned after the width saturated. Requires a
  non-literal rank rule. Float32 accuracy is implementation-dependent (8e-5 builder vs 2.9e-2 mine): partially reproduced.
- I2 width = intrinsic rank (+1 bias): reproduced when no spurious direction is accepted (48/48 independent runs);
  the builder's own late-novelty E4 run ends at r*+2.
- I3 literal rank rule: reproduced (both codes, both seed sets).
- I4 App. F orthogonality failure of the single-projection CMF update at r* = 64: reproduced (9/12 independent runs,
  6/6 builder rerun); the threshold also matters.
- I5 basis drift: reproduced qualitatively; growth constant not stable; Gram re-anchoring fixes float64 (error bound
  seed-dependent), not float32. The committed E1b float32 span-gram numbers are stale relative to the committed code.

## 5. Sign-off

| role | statement |
|---|---|
| builder (ICL-IMPL) | builder statement: "Compatible noise-free streams: ICL exact, = λ→0 limit of ridge … growth tracks intrinsic rank (T=1000): final width = r*+1 (bias)" (`results/icl/REPORT.md:67,37`), not re-signed |
| reviewer (REPRO-1) | reproduced? **yes** for I1 (f64), I2 (non-late), I3, I4, I5 (qualitative); **partially** for I1 float32 numbers and the I5 constant / re-anchoring bound; scope: tolerance (not bitwise) exactness, on noise-free compatible streams, with a conservative or drift-aware rank rule; width = r* only without spurious acceptance; E1b f32 span-gram rows stale |
