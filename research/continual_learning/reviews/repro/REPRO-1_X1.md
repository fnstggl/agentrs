# REPRO-1 — item 4: X1 additive-evidence exactness

Reviewer: REPRO-1 (session 2). Builder: ARCH-X1 (session 1, no longer running). DIRECTIVE Part 5 §33 item 4.
Date 2026-12-08 ~22:00–22:40 UTC; CPUs 98-99, 1 thread.

## 1. Claims under test (quoted)

| id | claim | source |
|---|---|---|
| X-G1 | "Assume every family was present from the start or was admitted in *log* mode. Then, for any stream order, the predictor equals the ridge solution on all data seen with the current ledger, up to the solver tolerance. Lazily materialised features do not break this (Prop. 2)." | `proposals/X1/PROPOSAL.md:187-191` |
| X-G2/G3 | "the AEN state after a multiset of data is independent of presentation order … a fresh process reproduces predictions up to the linear solver's tolerance (bit-exactly if the solved view is persisted as well)" | `proposals/X1/APPENDIX_PROOFS.md:132-138` (Prop. 6); `PROPOSAL.md:192-193` |
| X-num | "The guarantees hold to ≤ 7.6e-10 (absolute): incremental = batch joint ridge, task order is irrelevant, and a fresh-process reload reproduces the predictions." / P1 "supported: max abs. difference ≤ 7.6e-10 at prediction scale 2.4–3.7 (≤ 2.1e-10 relative), 6 runs" | `PROPOSAL.md:52-54, 249`; `kb/claims.md:253` (C-X1-8) |
| X-adm | "Admitting a new feature without the raw history is exact for all histories iff it lies in the linear span of the existing features; for a given history iff its restriction does (e.g. it is silent on the history); zero-padding is exact only in that case" / log mode = "exact backfill of the new rows/columns of A and b over the log" | `kb/claims.md:249` (C-X1-4); `APPENDIX_PROOFS.md:96-102` (Prop. 3); `PROPOSAL.md:171` |

## 2. What I ran

**(a) builder-code rerun.** `reviews/repro/code/REPRO-1/x1/builder_copy/exp1.py` is a byte-for-byte copy of
`proposals/X1/proto/exp1.py` with two changes (`HERE` → the builder's proto directory so `aen.py`, `streams.py`,
`restart_check.py` are used unmodified; the four `results/` paths → `$REPRO_OUT`). It runs the builder's AEN-0 hat
learner on the d = 4, 100-shift recurrent stream and its three checks: (a) LSQR joint ridge on the full design matrix,
(b) a randomly permuted task order, (c) save → fresh process (`restart_check.py`, cold CG) → compare.
```
cd proposals/X1/proto; RF_LS=0.2 RF_LAM=1e-3 TILE_ETA=1.0 RFSGD_LR=1e-2 HAT_WIDTHS=0.5,0.25,0.125 HAT_LAM=0.1 \
  REPRO_OUT=<repro>/out/x1_builder taskset -c 99 python <repro>/x1/builder_copy/exp1.py {0,7} AEN0_hat
```
The builder has no experiment that checks *admission* exactness numerically, so `x1/builder_lib_admission.py` drives the
builder's unmodified library (`aen.AEN.admit`, `TilingFamily`, `joint_ridge_reference`, `streams.stream_lowdim`) with
a REPRO-1 harness: first 40 tasks, hat base family (widths 0.5, 0.25), a second family on a random 2-d view (widths
0.2, 0.1) admitted at task 20 in `log` or `zero` mode, compared with a model that had both families from the start and
with the builder's LSQR reference (seeds 0, 7). AEN0_L (tile) was not rerun (≈ 13 CPU-min/seed).

**(b) independent implementation** `reviews/repro/code/REPRO-1/x1/indep_aen.py` (does not import `proposals/X1/proto`):
own stream (d = 3, 20 recurring regions, 100 tasks × 50 samples, smooth nonlinear target + noise 0.05), own tile and
multilinear-hat codes (widths 0.5, 0.25; 3 random-offset tilings) with a content-addressed lazy registry, evidence as a
dense float64 matrix grown by zero-padding, weights by dense Cholesky of A + λI (λ = 1); the joint reference is a
different path: the full design matrix Φ of all data with the final ledger and the SVD ridge formula
w = V diag(s/(s²+λ)) Uᵀy (A is never formed). Checks: G1 vs the SVD reference; G2 with permuted tasks *and* reversed
samples inside each task (A, b and predictions compared bitwise and in tolerance); compensated summation
(`math.fsum` per entry) as a bitwise-order-invariance remedy; G3 restart in a fresh `python -c` process (Cholesky of the
reloaded A, b); admission at task 50 of a family on a random 2-d view in `log` (back-fill over the log) and `zero` mode
vs a from-the-start model and vs the SVD reference; and a *silent* family (active only for x₀ > 1.3, a region first
visited after the admission) admitted by zero-padding.
```
taskset -c 99 python reviews/repro/code/REPRO-1/x1/indep_aen.py --seeds 0 1 2 1001
```

## 3. Results

### 3.1 Builder-code rerun
| run | joint ridge (LSQR) max abs diff | permuted order | fresh-process restart (cold CG) | pred. scale | identical to builder? |
|---|---|---|---|---|---|
| AEN0_hat seed 0 (builder's) | 2.20e-10 | 2.55e-10 | 2.56e-10 (rel 7.6e-11) | 3.37 | **bitwise**: 10,432/10,432 fields of the method record (incl. the full R[t,i] matrix and all three checks) |
| AEN0_hat seed 7 (new) | 7.92e-11 | 1.15e-10 | 1.15e-10 (rel 4.0e-11) | 2.87 | n/a (forgetting max 7.1e-4, final nMSE 0.0107) |

CG relative residual ≤ 9.7e-13 in all solves. Builder-library admission check (hat, 40 tasks, admission at task 20):

| seed | mode | vs model with the family from the start | vs builder LSQR joint ridge (final ledger) | features |
|---|---|---|---|---|
| 0 | log | 6.3e-11 | 5.4e-11 | 1,288 |
| 0 | zero | **1.43** | **1.42** | 1,241 (47 keys never materialised) |
| 7 | log | 3.0e-11 | 5.8e-11 | 1,215 |
| 7 | zero | **1.45** | **1.45** | 1,190 |

(prediction scale 3.1–3.4; the 1e-11–1e-10 differences are the CG tolerance 1e-12, not inexactness of the evidence.)

### 3.2 Independent implementation (seeds 0, 1, 2, 1001; tile D = 417–466, hat D = 889–972; prediction scale 1.5–2.6)
| check | tile | hat |
|---|---|---|
| G1: incremental evidence vs SVD joint ridge (never forms A), max abs pred diff | ≤ 7.2e-13 (w rel ≤ 1.4e-12) | ≤ 3.6e-13 (w rel ≤ 2.4e-12) |
| G2: permuted tasks + reversed samples — A bitwise equal | **4/4** (integer counts) | 0/4 (max diff 5.0e-12) |
| G2: b bitwise equal | 0/4 (max diff 1.2e-11) | 0/4 (1.2e-11) |
| G2: predictions | not bitwise, ≤ 1.0e-12 | not bitwise, ≤ 7.8e-13 |
| G2 with compensated summation (`math.fsum` per entry): A and b bitwise equal | 4/4 | 4/4 |
| G3: fresh process, Cholesky of reloaded (A, b): w bitwise equal | 4/4 (pred diff 0.0) | 4/4 (0.0) |
| admission `log` (back-fill over the log) vs from-the-start model | ≤ 1.5e-13; evidence on common keys **bitwise equal** | ≤ 5.0e-14; evidence bitwise equal |
| admission `log` vs SVD joint ridge on the final ledger | ≤ 7.3e-13 | ≤ 6.3e-13 |
| admission `zero` (family active on the past) vs from-the-start | **0.13–0.41** (8–10 keys never materialised) | **0.16–0.31** (8–15 keys) |
| admission `zero` of a family silent on the past (0 past activations) vs from-the-start | **0.0** (bitwise) | **0.0** (bitwise) |

## 4. Verdict

**Reproduced** [EMP-ours: builder-code rerun bitwise identical on seed 0 + new seed 7; builder-library admission
check; independent implementation, 4 seeds × 2 bases]:
- X-G1/X-num: incremental evidence equals joint ridge on the current ledger to the solver tolerance — builder CG path
  ≤ 2.6e-10 absolute (≤ 7.6e-11 relative), independent direct-Cholesky path ≤ 7.2e-13 against an SVD reference.
- X-G2: order invariance is exact in exact arithmetic; in floating point it is **bitwise only for the integer-valued
  part** (tile A = counts). b and hat evidence differ in the last bits (≤ 1.2e-11) under reordering, so predictions
  agree to ≤ 1e-12, not bitwise. Compensated per-entry summation (`math.fsum`) makes A and b bitwise order-invariant
  (8/8) — a cheap remedy if bitwise replica merge/order invariance is required.
- X-G3: restart is bitwise when the same direct solver and thread count re-derive w (independent, 8/8); the builder's
  cold-CG restart is tolerance-exact (≤ 2.6e-10), consistent with Prop. 6 ("bit-exactly if the solved view is
  persisted").
- X-adm: log-mode admission is exact (≤ 1.5e-13; evidence bitwise equal to a from-the-start model in the independent
  code, ≤ 6.3e-11 through the builder's CG); zero-padding a family that is active on the past is wrong by 0.13–1.45
  (both codes); zero-padding a family silent on the past is exact (bitwise). Exactly as Prop. 3 states.
- Scope: "exact" is relative to the ledger (F8) and to the solver tolerance; nothing here addresses whether the
  ledger is adequate (capacity forgetting, C-X1-9) — not in this item.

## 5. Sign-off

| role | statement |
|---|---|
| builder (ARCH-X1) | builder statement: "The guarantees hold to ≤ 7.6e-10 (absolute): incremental = batch joint ridge, task order is irrelevant, and a fresh-process reload reproduces the predictions." (`proposals/X1/PROPOSAL.md:52-54`), not re-signed |
| reviewer (REPRO-1) | reproduced? **yes** (builder rerun bitwise; independent code ≤ 7.2e-13); scope: tolerance-exact (order invariance bitwise only for integer-valued evidence or with compensated summation; restart bitwise only with a deterministic direct solve), exact admission only in log mode or for families silent on the history; AEN0_L (tile) builder run, `res` mode and AEN-1 discovery not rerun |
