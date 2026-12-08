# REPRO-1 — item 2: layer-wise final-displacement projection (exact retention of protected outputs)

Reviewer: REPRO-1 (session 2). Builders: THEORY (FORGETTING_THEORY §3.4, §6), ARCH-H3 (Thm A1 / Prop A2, `exp_exact.py`),
IMPL-N (`results/baselines_sanity/projection_check.py`) — none running any more. DIRECTIVE Part 5 §33 item 2.
Date 2026-12-08 ~21:45–22:15 UTC; CPUs 98-99, 1 thread.

## 1. Claims under test (quoted)

| id | claim | source |
|---|---|---|
| P1 | "If the **net** displacement of every layer satisfies ΔW_ℓ H_{ℓ−1} = 0 … then f(x; θ*+Δθ) = f(x; θ*) for every x ∈ X_old, exactly, for any number of steps." | `theory/FORGETTING_THEORY.md:378-384` (Thm 3.4); `proposals/H3/PROPOSAL.md:97-108` (Thm A1, Cor. A1.1) |
| P2 | "For any optimizer producing a proposed step δ_t … the update θ_t = θ_{t−1} + Πδ_t keeps θ_t − θ* ∈ 𝒜 … SGD, momentum, Adam, Adam+L2 and AdamW all drift < 2·10⁻¹⁵ with final-displacement projection" | `theory/FORGETTING_THEORY.md:696-705` (Thm 6.4) |
| P3 | "Raw-gradient projection is exact only for plain SGD: max rel. dev on protected samples 0.66 (momentum; only samples protected after the moments accumulated), 5.2 (Adam), 4.6 (AdamW) vs ≤ 8.0e-13 with committed-displacement projection (3 seeds, 25 tasks of large steps)" | `kb/claims.md:227` (C-H3-2); `proposals/H3/PROPOSAL.md:13-16, 283-290`; `kb/claims.md:48` (C-THEORY-7) |
| P4 | linear model: displacement-projected GPM/OGD drift ≤ 4.6e-14; raw gradient + Adam 2.0–3.4, + momentum 2.3–7.1; raw gradient + SGD ≤ 6.9e-15; MLP: GPM exact on stored inputs (≤ 2.8e-13) but held-out task-0 inputs drift 0.28–0.77; OGD first-order only | `results/baselines_sanity/REPORT.md:98-122` |
| P5 | scope: "Preservation on a finite protected sample set is not a guarantee on an entire task distribution. Finite-precision arithmetic introduces numerical errors." / dense float64 projection "tolerance-exact only (6.5e-16 → 4.8e-15)" | DIRECTIVE.md:902-903 (§5.2); `kb/claims.md:230` (C-H3-5) |

## 2. What I ran

**(a) builder-code reruns** (unmodified builder functions; outputs redirected; 1 thread):
```
cd research/continual_learning; export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 98 python reviews/repro/code/REPRO-1/proj/rerun_builder_h3_exact.py --seeds 0 1 2 --tag orig --parts 1 1b
taskset -c 98 python reviews/repro/code/REPRO-1/proj/rerun_builder_h3_exact.py --seeds 5 6 --tag new --parts 1 1b 3
taskset -c 99 python reviews/repro/code/REPRO-1/proj/rerun_builder_projection_check.py --tag orig          # seeds 0-2
taskset -c 99 python reviews/repro/code/REPRO-1/proj/rerun_builder_projection_check.py --tag new --seeds 7 8 9
taskset -c 98 python theory/checks/c07_layerwise_projection_exact.py ; taskset -c 98 python theory/checks/c13_adaptive_optimizers.py
```
(`rerun_builder_h3_exact.py` imports `proposals/H3/proto/exp_exact.py` and calls `part1`, `part1b`, `part3`;
`rerun_builder_projection_check.py` runs `projection_check.main()` with `HERE` redirected and 1 thread instead of 2.)

**(b) independent implementation** `reviews/repro/code/REPRO-1/proj/indep_projection.py` (no torch, no `clr.neural`,
nothing from `proposals/H3/proto`): numpy MLP 32→160→160→160→6 (tanh, biases absorbed in augmented inputs) with
hand-written backprop and hand-written SGD / heavy-ball (μ 0.9) / Adam / AdamW (decoupled wd 0.05); 30 probes +
20 tasks × 5 samples, 25 large steps per task, protected set grows after every task, optimiser state never reset;
projector `I − MMᵀ` from an SVD of the stored augmented layer inputs; modes none / grad / disp / both; also measures
off-probe inputs (probes + 0.05·noise). **Part B — exact rational arithmetic** (`fractions.Fraction`): ReLU net
6→10→10→3, 5 probes + 4 tasks × 2 samples, 8 steps per task; the float optimisers propose a step (a dyadic rational),
the projector `I − Hᵀ(HHᵀ)⁻¹H` and the parameter update are computed exactly, and protected outputs are compared with
`==` on rationals.
```
taskset -c 99 python reviews/repro/code/REPRO-1/proj/indep_projection.py exact --seeds 0 1 2 100 101
taskset -c 99 python reviews/repro/code/REPRO-1/proj/indep_projection.py float --seeds 0 1 2 100 101
```
Compute ≈ 15 CPU-min. Environment as in `REPRO-1_ICL.md` §2 (stored in every output JSON; torch 2.14.1+cpu,
1 thread, AVX-512).

## 3. Results

### 3.1 Builder-code reruns
- H3 `exp_exact` part 1 (4 optimisers × 4 modes × seeds 0-2 + float32) and part 1b: **bitwise identical** to
  `proposals/H3/results/exact.json` (204/204 and 36/36 numeric fields).
- `projection_check.py` seeds 0-2 with 1 thread instead of the builder's 2: **bitwise identical** (240/240 fields).
- `theory/checks/c07`: 8/8 PASS, `c13`: 11/11 PASS, every printed number equal to the one quoted in FORGETTING_THEORY
  (GPM 3000 steps drift 2.0e-14; Adam + gradient-only projection 1.787; final displacement 4.8e-15; truncated basis
  0.94; affine-span inputs 0.66; all optimisers + final projection ≤ 1.9e-15; momentum-leak formula error 2.0e-13).
- New seeds (H3 seeds 5, 6; projection_check seeds 7-9), max over seeds:

| optimiser | none | raw-gradient projection (all protected / initial probes) | displacement projection | both |
|---|---|---|---|---|
| SGD | 2.8 | 5.5e-14 / 4.8e-14 | 5.5e-14 | 4.9e-15 |
| momentum | 2.1 | **0.76** / 1.5e-12 | 1.0e-12 | 1.5e-14 |
| Adam | 3.1 | **4.8** / 4.8 | 3.7e-13 | 4.0e-14 |
| AdamW | 3.2 | **3.3** / 3.3 | 3.9e-13 | 3.4e-14 |
| Adam float32, disp | | | 2.3e-4 | |

  Part 1b (seeds 5, 6): first-order OGD drifts 7.0e-3–7.7e-3 / 1.0–1.2 / 2.8–2.9 at lr 1e-3 / 1e-2 / 1e-1, layer-wise
  ≤ 3.1e-13 (final new-task loss 0.40–0.79 vs 1e-4 for OGD at lr 0.1: the price is plasticity). Part 3: dense float64
  drift grows 6.2e-16 → 2.9e-15 over 2000 Adam commits with 0 bitwise-equal rows; float32 3.7e-7 → 2.1e-6; slot
  (k-WTA) protection 0.0 with all rows bitwise equal in float64 and float32. projection_check seeds 7-9: linear model
  displacement-projected ≤ 1.2e-13, raw gradient + Adam 1.5–4.4, + momentum 2.9–7.1, + SGD ≤ 1.5e-14; MLP GPM
  displacement-projected ≤ 4.3e-13 on stored inputs but **0.34–0.59 on held-out task-0 inputs**; OGD displacement-
  projected 3.9–6.7 on the MLP (first-order only).

### 3.2 Independent implementation, float64 (5 seeds: 0, 1, 2, 100, 101; max over seeds)
| optimiser | none | grad: all protected / initial probes / later tasks | disp | both | off-probe rel. dev. (disp) | protected share of Adam proposal (grad) |
|---|---|---|---|---|---|---|
| SGD | 3.0 | 2.4e-13 / 2.4e-13 / 1.8e-13 | 3.0e-13 | 9.7e-15 | 0.15–0.31 | — |
| momentum | 2.3 | **0.61** / 6.9e-13 / **0.61** | 9.8e-13 | 1.5e-14 | 0.26–0.43 | — |
| Adam | 3.6 | **4.0** / 4.0 / 1.7 | 3.6e-13 | 4.5e-14 | 0.35–0.75 | 0.63 |
| AdamW | 3.2 | **3.9** / 3.9 / 1.7 | 4.9e-13 | 2.3e-14 | 0.39–0.68 | 0.67 |

Bitwise-equal protected rows: 5/130 in every protected run (exactly the last task's samples, which saw no update);
all earlier protected rows differ in the last bits (tolerance-exact, not bitwise). Layer 1 saturated (rank 33 of 33,
input dim 32 + 1) as Prop. 3.5 predicts; hidden layers rank 130/161; learning continued (final/initial loss 0.006–0.047).

### 3.3 Independent implementation, exact rational arithmetic (5 seeds × 4 optimisers)
| optimiser | displacement projection: protected rows exactly equal (`==` on rationals) | raw-gradient projection |
|---|---|---|
| SGD | 13/13 in 5/5 seeds (max denominator 38,312 bits) | 4/13 (deviation 1.5e-16: the gradient was projected with the float-rounded projector, so this column does not test Prop. A2(a)) |
| momentum | 13/13 in 5/5 | 2/13, max deviation 2.9 |
| Adam | 13/13 in 5/5 | 2/13, max deviation 8.7 |
| AdamW | 13/13 in 5/5 | 2/13, max deviation 5.2 |

So the invariance theorem holds *literally* (zero deviation in exact arithmetic) for proposals from all four
optimisers once the committed displacement is projected exactly; the 1e-13 deviations of float runs are rounding only.

## 4. Verdict

**Reproduced** [EMP-ours: builder-code rerun bitwise identical + independent float64 + exact-rational implementation;
THM-src/THM-ours as cited]:
- P1/P2: projecting the committed (final) displacement preserves protected outputs exactly in exact arithmetic for
  SGD, momentum, Adam, AdamW (20/20 exact-rational runs) and to ≤ 1.0e-12 relative in float64 (two codes, 10 seeds).
- P3/P4: raw-gradient projection is exact only for plain SGD; momentum fails on samples protected after the moments
  accumulated (initial probes stay ≤ 1.5e-12), Adam/AdamW fail everywhere (rel. dev. 3–5 in both codes).
- **Scope (P5), confirmed and to be carried with the claim:** (i) exact only on the *stored* protected inputs —
  off-probe inputs 0.05 away drift 0.15–0.84 (independent), held-out task-0 inputs 0.28–0.77 (builder); (ii) float64
  is tolerance-exact, never bitwise for dense projection (0 bitwise rows except untouched last task); float32 1e-4;
  (iii) layer 1 saturates after d₀+1 protected inputs; (iv) requires complete bases, absorbed/frozen biases and no
  cross-sample state (builder's component breakers, not re-run here).

## 5. Sign-off

| role | statement |
|---|---|
| builder (THEORY / ARCH-H3 / IMPL-N) | builder statement: "projecting the *committed displacement* of any optimiser onto the annihilator of each linear site's protected inputs preserves every protected output and intermediate activation exactly, at any step size" (`proposals/H3/PROPOSAL.md:13-15`), not re-signed |
| reviewer (REPRO-1) | reproduced? **yes** (bitwise builder reruns; independent float64 and exact-rational code); scope: exact in exact arithmetic and ≤ 1e-12 relative (not bitwise) in float64 on the finite stored protected set only; no off-probe or task-distribution guarantee; H3 part 2 component breakers not independently rerun |
