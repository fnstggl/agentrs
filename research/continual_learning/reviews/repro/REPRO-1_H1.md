# REPRO-1 — item 9: H1 (High-Dimensional Analytic Memory) claims

Reviewer: REPRO-1 (session 2). Builder: ARCH-H1 (session 1, no longer running); assembly by H1-FIN (session 2,
`proposals/H1/FINAL` present 21:49 UTC, `FINALIZATION.md`). DIRECTIVE Part 5 §33 item 9 (done last, as instructed).
Date 2026-12-08 ~22:25–22:45 UTC; CPUs 98-99, 1 thread.

## 1. Claims under test (quoted)

| id | claim | source |
|---|---|---|
| H-a | "exact joint equivalence for every exact variant (<= 5e-11 vs joint ridge, order/boundary free)" | `proposals/H1/PROPOSAL.md:18-19, 58`; T1 `:95-102` |
| H-d | "capacity is rank <= D facts per output, i.e. exactly one stored real per trainable readout parameter" | `PROPOSAL.md:26-28`; T3(a) `:141-144` |
| H-b | "at N >= D every stored fact moves by ~1e-2 per new fact, and eps-retention collapses as a phase transition at N = D (26% of facts within 1e-2 at 1.1 D, as predicted)"; below capacity "interference = O(lam/‖z_perp‖²), measured 1e-9 at lam = 1e-6" | `PROPOSAL.md:29-31`; T3(b) `:145-151`; T4 `:173-188` |
| H-c/e | storage: "at D = 65,536 the statistic is 34 GB"; dense 4k 0.13 GB, 16k 2.1 GB; routed 65k / 262k in 0.14 / 0.56 GB; arrowhead D = 66,560 in 0.68 GB; exact state needs Θ(min(N d, D²)); routed D(b+1)/2 numbers | `PROPOSAL.md:22-25, 38-44, 62`; T2 `:104-138`; E1 `:275-284` |
| H-p | "bit-exact, structural retention of protected / untouched cells in a routed block memory (0 mismatches in ~7.6e5 bit comparisons while 3 x 10^6 new facts were streamed)" | `PROPOSAL.md:20-21`; T7 `:206-221`; E9 `:537-543` |

## 2. What I ran

**(a) builder-code rerun** `reviews/repro/code/REPRO-1/h1/rerun_builder_h1.py`: imports the unmodified
`proposals/H1/proto` modules, sets `common.RESULTS` to `reviews/repro/code/REPRO-1/out/h1_builder/` before anything is
saved, forces 1 BLAS thread (builder: 2).
```
taskset -c 99 python reviews/repro/code/REPRO-1/h1/rerun_builder_h1.py E0 E0n E3 "E2:dense:64:0,7:D1024"
taskset -c 98 python reviews/repro/code/REPRO-1/h1/rerun_builder_h1.py E9
```
E0 = `exp_exactness.main()` (builder seeds 0-2 + facts seed 5); E0n = the builder's `run_one` with its 8-learner maker
list on new seeds 10, 11; E3 = `exp_interference.main()`; E2 = `exp_capacity` dense D = 1024 (3 λ) on seeds 0 and 7;
E9 = `exp_protect.part_a/part_b` on seeds 0 and 10 with **200,000 instead of 1,000,000 streamed facts** (deviation, compute).

**(b) independent implementation** `reviews/repro/code/REPRO-1/h1/indep_hdam.py` (does not import `proposals/H1/proto`):
own dense ReLU random features, own sign-LSH router + per-block ReLU features, learners primal (S, B) + Cholesky, dual
Gram form, routed per-block statistics; joint reference = `lstsq` of the augmented system [Z; √λ I] W = [Y; 0]
(never forms S). Parts: `exact` (12-task stream, D = 256, λ ∈ {1e-2, 1e-3}, reversed order with per-sample updates),
`cap` (random facts, d = 64, D ∈ {256, 1024}, λ = 1e-6, N/D ∈ {0.5,…,2}; routed D = 1024 with b = 64 / 256),
`inter` (one new fact, D = 1024, Sherman–Morrison check), `span` (K = dim span{zzᵀ}, D = 24), `protect` (routed
D = 65,536, 32 protected blocks, 200,000 streamed facts, per-chunk bitwise re-checks + sha256 block checksums; part B
unprotected shift into ¼ of the cells), `storage` (arithmetic + measured routed state).
```
for p in exact span storage cap inter protect; do taskset -c 99 python reviews/repro/code/REPRO-1/h1/indep_hdam.py $p --seeds 0 1 2 1001; done
```
Compute ≈ 4 CPU-min (builder rerun) + 2 CPU-min (independent).

## 3. Results

### 3.1 H-a exact joint equivalence
| run | max abs diff vs joint ridge | order / chunking change | notes |
|---|---|---|---|
| builder E0 rerun (seeds 0-2, facts 5), 8 exact learners | **4.9e-11** | ≤ 1.3e-11 | 358/406 fields bitwise equal to the builder's E0 (1 vs 2 threads); the rest differ at rounding level |
| builder E0 on new seeds 10, 11 | ≤ 3.3e-11 (rel ≤ 5.3e-12) | ≤ 2.0e-11 | dense, hybrid dual/primal/auto, routed g = 0/64, WTA LU/CG |
| independent primal (S, B) + Cholesky | ≤ 1.7e-12 | ≤ 4.7e-12 (reversed, per-sample), never bitwise (0/8) | scale 2.0–2.7 |
| independent routed B = 8, b = 32 | ≤ 1.9e-11 | ≤ 1.0e-11 | |
| independent dual (Gram) form | **3.1e-10 (λ 1e-2), 3.3e-9 (λ 1e-3)** | ≤ 4.7e-9 | N = 576 > D = 256: the Gram matrix has rank ≤ D, so ZZᵀ + λI is ill-conditioned at small λ |

### 3.2 H-d / H-b capacity, saturation and interference (independent; 4 seeds, mean and [min, max])
| D | N/D | rank Z | mean e / Var(y) (pred (1−D/N)₊) | fraction e ≤ 1e-2 (pred P(\|g\| ≤ √(0.01N/(N−D)))) |
|---|---|---|---|---|
| 256 | 0.9 / 1.0 | 230 / 256 | 0.000 / 0.000 | 1.000 / 1.000 |
| 256 | 1.1 | 256 | 0.089 (0.092) | 0.275 [0.255, 0.316] (0.258) |
| 256 | 2.0 | 256 | 0.482 (0.500) | 0.112 [0.100, 0.121] (0.112) |
| 1024 | 0.9 / 1.0 | 922 / 1024 | 0.000 / 0.000 (max e 1.8e-5 at N = D) | 1.000 / 1.000 |
| 1024 | 1.1 | 1024 | 0.083 (0.091) | 0.269 [0.258, 0.290] (0.260) |
| 1024 | 1.25 | 1024 | 0.191 (0.200) | 0.181 [0.158, 0.191] (0.177) |
| 1024 | 2.0 | 1024 | 0.497 (0.500) | 0.110 [0.101, 0.118] (0.112) |

rank Z = min(N, D) in every run; all facts are retrievable exactly up to N = D (one stored value per readout
parameter) and the per-fact ε-retention drops from 1.000 to ≈ 0.27 between N = D and N = 1.1 D, as T3(b) predicts.
Builder E2 rerun (dense D = 1024, seed 0): mean e 0.098 / frac 0.263 at 1.1 D, 0.508 / 0.116 at 2 D (builder's table:
0.096 ± 0.037 / 0.259 ± 0.021, 0.496); new seed 7: 0.076 / 0.290, 0.530 / 0.111. Routed eps-capacity (independent,
grid): b = 64: 0.6–0.7 D (balls-in-bins prediction 0.73 D), b = 256: 0.8–0.9 D (prediction 0.86 D); builder 0.75 D / 0.75–0.9 D.

Interference of one new fact (independent, D = 1024, median over 4 new facts, median [min, max] over 4 seeds):

| λ | N/D 0.25 | 0.5 | 0.9 | 0.99 | 1.0 | 1.25 | 2.0 |
|---|---|---|---|---|---|---|---|
| 1e-6 | 7.8e-10 | 1.9e-9 | 3.7e-8 | 4.2e-6 | **1.8e-2** [3.8e-3, 3.3e-2] | 2.3e-2 | 1.1e-2 |
| 1e-3 | 7.8e-7 | 1.9e-6 | 3.6e-5 | 3.0e-3 | 1.1e-2 | 2.3e-2 | 1.1e-2 |

Sherman–Morrison identity error ≤ 5.9e-9 (≤ 9.4e-11 away from N = D). Builder E3 rerun: the rms-Δ curve is identical
at the printed precision to `E3_interference.json` (e.g. λ 1e-6: 1.0e-9 / 1.6e-9 / 5.8e-8 / 3.8e-6 / 2.7e-2 at
N/D 0.25 / 0.5 / 0.9 / 0.99 / 1.0, seed 0); routed other-block predictions bit-identical in 24/24 cases.

### 3.3 H-c/e storage
Recomputed: dense S = D² float64 = 0.134 / 2.147 / **34.36 GB** at D = 4,096 / 16,384 / 65,536; routed b = 256 full
blocks + B (m = 10) = **0.139 / 0.558 GB** at D = 65,536 / 262,144 (measured state of my routed D = 65,536 memory:
0.139 GB); packed D(b+1)/2 = 8.42 M / 33.7 M numbers; arrowhead (D = 65,536 local + g = 1,024 global) = **0.685 GB**.
All match `PROPOSAL.md:38-44` and E1. K = dim span{zzᵀ} at D = 24 (independent): dense 300 = D(D+1)/2 in 2/4 seeds
(296, 280 in the others: near-dead ReLU units of my map), routed B = 4, b = 6: 78–84 ≤ 84 — consistent with T2.
The Θ(min(Nd, D²)) counting lower bound is a theorem; it was not re-derived here.

### 3.4 H-p bit-exact routed protection (D = 65,536)
| run | protected facts / blocks | streamed (rejected) | bit comparisons | mismatches | checksum mismatches | batch vs single query bitwise |
|---|---|---|---|---|---|---|
| builder E9 rerun seed 0 | 2,561 / 32 | 200,000 (25,190) | 51,220 | 0 | 0 | False (canonical single-query path: identical) |
| builder E9 rerun seed 10 (new) | 2,520 / 32 | 200,000 (24,936) | 50,400 | 0 | 0 | False |
| independent seeds 0, 1, 2, 1001 | 1,830–2,917 / 32 | 4 × 200,000 (18,473–26,941) | 190,280 | 0 | 0 | False (single-query path identical in 4/4) |

Part B (no protection, new task routed into ¼ of the cells): old facts in untouched cells bit-identical in 2/2 builder
and 4/4 independent runs (73–78% of old facts); every fact in touched cells changed. The protected count for seed 0
(2,561) equals the builder's, as does the structure of every number.

## 4. Verdict

- H-a **reproduced, with a scope note**: every exact variant equals joint ridge to tolerance; ≤ 5e-11 holds for the
  builder's variants on old and new seeds and for my primal/routed code (≤ 1.9e-11), but an independent dual (Gram)
  learner with N > D and λ = 1e-3 is only 3.3e-9 accurate — the tolerance depends on the form's conditioning, so
  "≤ 5e-11" is a measured property of these configurations, not of the method. Order/chunk invariance is
  tolerance-level, never bitwise.
- H-d, H-b **reproduced**: rank Z = min(N, D); exact retrieval up to N = D; mean error follows (1 − D/N)₊ and the per-fact
  ε-retention phase transition (≈ 0.26–0.28 at 1.1 D, ≈ 0.11 at 2 D) matches the prediction in two codes; interference
  ≈ 1e-9 below capacity at λ = 1e-6 and ≈ 1e-2 at N ≥ D.
- H-c/e **reproduced** (arithmetic and measured routed state).
- H-p **reproduced at reduced scale**: 0 mismatches in 101,620 (builder code) + 190,280 (independent) bit comparisons,
  0 checksum mismatches, with the conditions T7 lists (canonical single-query evaluation: batch-vs-single differs).
  Repeated checks of the same facts, not independent trials; the guarantee is structural (no write reaches a
  protected block).
- Not rerun: E1 measured timings, E4/E5 generalisation, E6 persistence, E8 WTA nnz, sketch / WTA capacity groups.

## 5. Sign-off

| role | statement |
|---|---|
| builder (ARCH-H1, assembled by H1-FIN) | builder statement: "exact joint equivalence for every exact variant (<= 5e-11 vs joint ridge, order/boundary free) … bit-exact, structural retention of protected / untouched cells in a routed block memory (0 mismatches in ~7.6e5 bit comparisons while 3 x 10^6 new facts were streamed)" (`proposals/H1/PROPOSAL.md:18-21`), not re-signed |
| reviewer (REPRO-1) | reproduced? **yes** for H-a (tolerance; 5e-11 figure configuration-dependent), H-d, H-b, H-c/e, H-p (200k instead of 10^6 streamed facts per seed); scope: exact = joint-ridge-optimal (not non-interfering), tolerance-level; bitwise only for untouched/protected routed blocks on a canonical query path |
