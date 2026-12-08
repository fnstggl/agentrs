# SYN-SIMPLE — REX: a replay-trained encoder with an exact, versioned, gated readout

Round 3 synthesis team SYN-SIMPLE (session 2, 2026-12-08). Brief: `reviews/R3/BRIEF.md`; DIRECTIVE Part 5 §23 ("if
the evidence favours a small replay-based architecture … follow the evidence"), §27, §29, §36, Part 6.
Status: design + pre-registered predictions. §1–§7 were written and hashed (sha256 in `PROGRESS.md`) **before** any
check touched an E-B family. The only experiment run before the freeze is check A on the two IMPL-N sanity streams,
which are not E-B families (`checks/out_a/SUMMARY.md`). §8 holds post-registration feasibility checks on dev seeds.
They never edit §5; any deviation is recorded in §8.

Evidence tags follow `README.md` rule 5. "Exact" is used only with its arithmetic named: R2 SUMMARY conclusion 1
lists exact (rational), bitwise-reproducible, tolerance (float64) and approximate.

---------------------------------------------------------------------------------------------------------------------

## 0. Design in one paragraph, and why this and not something smaller or larger

**REX** has four parts:
- a small MLP encoder, trained continually by reservoir replay from a fixed-byte raw archive;
- a frozen, version-pinned snapshot of that encoder, which is the only encoder that ever serves predictions;
- an exact float64 ridge readout over `[x, ψ(x), φ_v(x), 1]`: `x` is a linear skip, `ψ` fixed random features and
  `φ_v` the snapshot's last hidden layer. The readout accumulates every event and is rebuilt from the archive with
  Horvitz–Thompson weights when the snapshot changes;
- a commit gate that promotes the training copy to a new snapshot only when an exact ridge leave-one-out test on a
  held-out slice of the archive shows no loss overall and no loss above 10% in any arrival-time bin.

One optional part is switched on only where predictions are about the *current* regime (prequential streams,
closed-loop control, CAM): a small library of readouts over the same features. A prequential local-versus-cumulative
likelihood-ratio (CUSUM) test spawns or re-activates readouts in that library.

Nothing else is in the design. There is no router over inputs, no mechanism library, no projection of encoder updates
and no growth beyond the byte budget.

Why each part is there (the evidence that forced it), and why the rest is left out:

| ingredient | kept because | evidence |
|---|---|---|
| trained encoder + reservoir replay | the empirical frontier at every scale tested. At matched bytes it beats the lab's exact-retention learner and dense-statistics ridge. It does not lose plasticity at 10,000 shifts | lit/CONSOLIDATED_REVIEW §1.3, M4 (Prabhu et al. 2023 [PR, kb prabhu2023budget]; Ibrahim et al. 2024 [PR, kb ibrahim2024simple]); R2-ROUTE_on_H3 O5: byte-matched replay 0.756 vs kns-ridge-m2 0.741, +0.015 [0.005, 0.026], 3/3 seeds [EMP-ours]; CALIBRATION.md §4 E-B12: replay ≥ RF ridge at every budget 16 KiB–4 MiB; §2 E-B8 h10000: replay early 0.900 / late 0.910 vs ridge 0.761 / 0.551 [EMP-ours, dev] |
| exact readout on frozen features | the main replay failures are in the head: recency bias in class-incremental learning, and SGD noise in the readout. An exact cumulative ridge over pinned features is the joint optimum on those features (ACIL / RanPAC construction) | check A: on `cls`, replay 0.646 ± 0.065 → REX 0.935 ± 0.018, min task 0.203 → 0.830 [EMP-ours, 3 seeds, bytes 1.9× replay, §8.0]; baselines_sanity: analytic-rf1024 0.990, frozen-knn 0.976, replay 0.646, DER++ 0.464 on cls [EMP-ours]; kb zhuang2022acil, mcdonnell2023ranpac [PR] |
| version pinning + commit gate | a readout that accumulates over a drifting basis is invalid: the CAM audit found this exact defect (§6). Without a gate, a replay-trained encoder can be *worse* than its random initialisation | audit/CAM_LIVE_AUDIT.md finding 6 [EMP-ours]; check A `cls`: no-gate REX 0.632 vs gated 0.935, the gate rejected 20/20 candidates [EMP-ours] |
| linear skip `x` with tiny λ | late, low-energy, independent directions (E-B1) are lost by shrinkage and by SGD. A near-unregularised linear block recovers them exactly when noise = 0 | CALIBRATION §1 E-B1: RF ridge low-energy −0.324, replay −1.000; "minimum-norm least squares recovers them (tests)" [EMP-ours, dev] |
| fixed random features `ψ` | on several families random-feature ridge beats a trained net (E-B3 ridge 0.867 vs replay 0.325; cls). `ψ` makes every version at least as expressive as the random-feature learner | CALIBRATION §1 E-B3 [EMP-ours, dev]; baselines_sanity cls [EMP-ours] |
| context library + CUSUM (prequential mode only) | an exact γ = 1 readout does not revise, and replay revises but does not save on recurrence. A versioned readout per detected regime does both at O(D²) per context | CALIBRATION §1–2 E-B6: cumulative ridge current-regime 0.234, replay 0.730, savings ridge 0.308 / replay 0.033 [EMP-ours, dev]; E-B6 manifest H6a–c |
| **left out**: DER++ stored-logit distillation | no gain in this lab: DER++ ≤ ER on both sanity streams (cls 0.464 vs 0.646; comp 0.742 vs 0.760, untuned α = β = 0.5). Under compute budgets distillation does not beat uniform replay (Prabhu 2023). Kept only as a registered ablation | baselines_sanity TABLES [EMP-ours]; kb prabhu2023budget [PR] |
| **left out**: grad+disp projection of encoder updates | the deployed function never sees an encoder gradient step, so there is nothing to project. Exact protection is placed in the linear readout, where it is a cheap equality constraint (§2 G4) | R2-PROT_on_H3 / R2 SUMMARY: projection guarantees are finite-sample, off-probe drift 0.15–0.84 (REPRO-1) [EMP-ours] |
| **left out**: input routers, mechanism library, feature registry, growth | each costs bytes and none has beaten byte-matched replay end-to-end without privileged information in this lab. REX's capacity is fixed by its byte budget | R2 SUMMARY conclusions 3–4; ROUTING_IMPOSSIBILITY Cor R1.2–R1.3 [THM-ours] |

What the design is *for*: to be the strongest matched-memory, matched-compute baseline that the complex designs
(SYN-VCEN, SYN-MECH, SYN-WILD) must beat, and to localise exactly where they beat it. §5 pre-registers where REX is
predicted to lose: E-B4/E-B9 novel compositions, E-B7 structural phase-1 retention, E-B2 capacity, E-B5 history
routing, tiny budgets, and few-shot plasticity.

---------------------------------------------------------------------------------------------------------------------

## 1. Architecture, state, learning operator, inference path

### 1.1 Persistent state S_t (everything counted in §3)

| component | contents | dtype | mutable by |
|---|---|---|---|
| **E_w** working encoder | MLP `d → H → H` (ReLU) + one linear head `H → k` per context; Adam moments and step counter | fp32 | gradient steps (step 4 below) |
| **E_v** deployed snapshot | copy of E_w's hidden layers at commit v; version id v; sha256 of its bytes | fp32 | commit only (step 6) |
| **ψ** fixed features | ReLU random features of width R = H. Regenerated from (seed, d, R) and verified by content hash at load (as `clr.analytic.FeatureMap`); stored arrays are counted under strict E-B12 accounting | fp64 | never |
| **readout library** | per context c: A_c (D×D, symmetric, packed), B_c (D×k), W_c (D×k, stored for deterministic evaluation), event counters, residual-variance estimate σ²_c, CUSUM state, last-used time. D = d + R + H + 1 | fp64 | every event (step 3); rebuilt at commit |
| **Λ** ridge prior | diag(λ_x 1_d, λ_ψ 1_R, λ_φ 1_H, λ_x); λ_x = 1e-8, λ_ψ = λ_φ (tuned) | fp64 | never after configuration |
| **archive M** | M rows: x (fp32), target (fp32 / int64 label), context tag (int16), arrival index (int64), weight inside the current statistics w^A (fp64); per-stratum seen/held counters | mixed | insertion (step 5); re-tag on context eviction |
| **validation slice V ⊂ M** | rows with arrival index ≡ 0 (mod 5); never used in gradient steps | — | — |
| **protected set P** (optional) | declared inputs + required outputs (or "current outputs at declaration") | fp64 | declaration only |
| **manifest** | version history (v, sha256(E_v), gate statistics, time), integrity digests of {E_v, ψ hash, W_c, Λ, P, numerical env} | json | commit / declaration |
| RNG | numpy PCG64 state + torch generator state | — | every event |

### 1.2 Inference path

`z_v(x) = [x, ψ(x), φ_v(x), 1]` ∈ ℝ^D, and `f(x) = Σ_c π_c W_cᵀ z_v(x)`.

- **REX-0** (static query model, K_max = 1): π = δ_0.
- **REX-C** (current-context query model): π = the detector's current posterior over contexts. In practice it is
  one-hot on the current context, except within `w` events of a switch.

Per-row computation means there are no batch statistics, so single-sample and mixed batches agree within float64
tolerance. Bitwise batch invariance is not claimed: BLAS gemm blocking can change bits.

Classification uses one-hot targets and arg-max.

### 1.3 Learning operator (one call per public event; never receives task ids or boundaries)

For an event (X ∈ ℝ^{b×d}, Y):

1. **Encode** with the deployed version: Z = z_v(X); T = Y (one-hot for classification).
2. **(REX-C only) context step.** For every context c compute its prequential loss on (Z, T) *before* the update.
   For the current context also compute the prequential loss of a *local* readout: a ridge fitted on the last w = 4
   events of this context only, with prior mean W_cur (that is, B_loc = ΛW_cur + Z_wᵀT_w).
   - CUSUM on the per-event log-likelihood ratio local-versus-cumulative, under Gaussian residuals with the context's
     σ²: `S ← max(0, S + LLR − κ)`, κ = 0.5. When S > h = 5, **spawn** a new context. Its statistics are
     ΛW_cur-anchored plus the window rows; the window rows are *exactly retracted* from the old context
     (A_old −= Z_wᵀZ_w, B_old −= Z_wᵀT_w). The retraction is algebraically exact and float64 tolerance.
   - **Re-activate** an old context k instead of spawning when its prequential log-likelihood exceeds the current one
     by more than κ on 2 consecutive events.
   - When K = K_max, merge-evict the least-recently-used context: its archive rows are re-tagged to the nearest
     context by prequential loss. This is logged as an **irreversible loss**.
   - Why local-versus-cumulative, and not "error above a threshold": data that is new but *compatible* is absorbed
     by the cumulative readout as fast as by the local one (LLR ≈ 0). Only data that *conflicts* with the context's
     history keeps the cumulative readout behind the local one. This answers R2-CAUSAL's "ForkLACE forks per block
     against an empty model".
3. **Exact readout update** of the chosen context c: A_c += ZᵀZ, B_c += ZᵀT. W_c is re-solved lazily by a Cholesky
   factorisation of A_c + Λ, or by the KKT system when a protected set P is declared (§2 G4).
4. **Encoder learning (working copy only).** `s` Adam steps on the incoming rows plus an equal number of rows drawn
   uniformly from M \ V. Each row's loss goes through its own context head: MSE, or cross-entropy for
   classification. E_v is never touched.
5. **Archive insertion.** The archive is a stratified reservoir. The stratum is (class label for classification) ×
   (context tag).
   - The quota per stratum is ⌊M / #strata⌋. An under-quota stratum evicts a random row of the largest stratum.
     Otherwise reservoir sampling runs within the stratum (Vitter R). With one stratum this is exactly Vitter's
     reservoir.
   - Horvitz–Thompson weight of a row of stratum s: n_seen(s) / n_held(s).
   - w^A = 1 for rows streamed into the current statistics since the last commit.
6. **Commit attempt every T_c = 50 events.**
   - Candidate = E_w. Re-encode every archive row under the candidate, and rebuild each context's statistics as
     A'_c = Σ_{i∈M, tag=c} w_i z'_i z'_iᵀ (likewise B'_c).
   - Gate: for each row i ∈ V, compute the exact weighted-ridge leave-one-out residual for the old and for the
     candidate statistics, `(z_iᵀW − h_i t_i)/(1 − h_i)` with `h_i = w^A_i z_iᵀ(A+Λ)⁻¹z_i` (Sherman–Morrison; exact
     algebra).
   - Accept iff the mean LOO loss does not increase AND in each of 8 equal-count arrival-time bins of V the candidate
     loss ≤ 1.10 × the old loss.
   - On accept: E_v ← candidate, A ← A′, B ← B′, w^A ← HT weights, v += 1, manifest entry appended.
   - On reject: keep everything. After 10 consecutive rejections, reset E_w ← E_v with fresh Adam moments. This
     restores weights and optimiser state together (Part 5 §18).
7. **Monitors** (no action by default): dormant fraction and effective rank of E_w; condition number of A_c + Λ;
   spawn and re-activation counts; HT weight range; gate statistics. A plasticity intervention (shrink-and-perturb of
   **E_w only**) is pre-registered as switched *off*. It is turned on only if E-B8 refutes P8b (§5). Because E_v is
   isolated, any plasticity intervention is safe for the deployed function by construction.

### 1.4 What is protected, what may change, what is versioned

- **Versioned and immutable between commits:**
  - E_v and ψ. Their digests are in the integrity manifest.
  - Λ.
  - The protected set P and its constraints.
- **Changes every event, by an exact convex update:** the readout statistics and W of the active context. Within a
  version, this is the only path by which the deployed function changes.
- **Changes freely, without affecting predictions:** E_w and its optimiser, and the archive.
- **Changes only through the gate:** the deployed version. Archive rows are evicted, so old raw data does not persist
  indefinitely (§2 "what replay cannot do").

---------------------------------------------------------------------------------------------------------------------

## 2. Guarantees, exact assumptions and scope (Part 5 §11 A–H)

| id | statement | assumptions / scope | arithmetic | tag |
|---|---|---|---|---|
| **G1** (L2, §11 B) | Between commits, W_c is the unique minimiser of Σ_{i∈S_c} w_i‖t_i − Wᵀz_v(x_i)‖² + Σ_j λ_j‖W_j‖². S_c = (archive rows of context c at the last commit, HT-weighted) ∪ (every row assigned to c since then, weight 1) | fixed pinned features; no protected set (with P: G4); λ_j > 0 | exact in exact arithmetic; float64 Cholesky ⇒ tolerance. E-A1 found float64 Cholesky reliable to cond ≈ 2e7. With λ_x = 1e-8 cond(A+Λ) can reach ~1e11, so it is monitored, logged, and failures are recorded rather than hidden | [THM-ours] (normal equations); numerics [EMP-src E-A1] |
| **G2** (A, B) | The deployed encoder E_v and ψ are bit-identical between commits. Any change of their bytes, of Λ, of P or of the recorded numerical environment changes the manifest digest. The evaluator's integrity check (`integrity_manifest`) detects it | digests over the full closure of the deployed function {E_v, ψ arrays, W_c, Λ, P, context posterior rule, env}. This answers R2-PROT's H2 critique that output probes are not enough | bitwise (sha256 of bytes) | [CODE-planned] |
| **G3** (C, statistical) | At each accepted commit, with V_b the validation rows of arrival bin b: candidate LOO risk ≤ (1 + ρ) × old LOO risk on V_b, and overall LOO risk does not increase. If V_b is an i.i.d. sample of a fixed bin distribution, independent of the candidate (true for the encoder: V is never in a gradient step; and LOO removes the row from the readout exactly), then for losses clipped to [0, L_max] the true risk increase is ≤ ρ·R̂_old + L_max·√(2 ln(1/δ)/#V_b) per bin with probability ≥ 1 − δ (Hoeffding on paired differences in [−L_max, L_max]) | (i) only for bins whose truth did not change (revised cells excluded, §11 F); (ii) per commit, so with N commits a union bound costs ln(N/δ). V is *reused* across commits, so the gate is an adaptively reused holdout and the bound is optimistic: a reusable-holdout mechanism would be needed for a rigorous statement; (iii) arrival bins, not tasks: a task is covered only through the bin(s) holding its rows, and a task with very few archived rows gets a weak bound; (iv) for the deployed readout, which also fits V, the bound is approximate | statistical (finite-sample, distributional), not structural | [THM-ours] (Hoeffding); scope [HYP] |
| **G4** (A, L1 on a finite set) | With a declared protected set P (#P ≤ D, Z_P of full row rank), every readout solve, including the rebuild at every commit, imposes Z_v(P) W_c = Y_P (KKT). Protected outputs are then preserved through readout updates and re-versioning. If a candidate makes the constraint infeasible (rank-deficient Z′_P), it is rejected | finite set P only. Nothing is claimed off P: R2 conclusion 2 and REPRO-1's off-probe drift 0.15–0.84 apply. Each protected point consumes one of D readout dimensions per output | exact in exact arithmetic; float64 tolerance, measured as max abs drift | [THM-ours] |
| **G5** (L7, §11 E) | `state_dict` holds S_t completely (§1.1). save → kill → fresh process → load reproduces predictions bitwise under the same thread count and BLAS kernels, and training continues identically | identical numerical environment (RET-G C-RETG-9: thread count changes bits) | bitwise under declared env, else tolerance | [HYP] → E-B11 |
| **G6** (routing) | REX uses only its own observed stream. Under observationally indistinguishable regimes, REX-0's readout converges to the least-squares projection of the prior mixture Σ_r π_r f_r(x) onto the feature span, which is the Bayes predictor when it lies in the span. No variant can beat Bayes (ROUTING_IMPOSSIBILITY Thm R1) | stationary mixing, squared loss, rich enough features | asymptotic, statistical | [THM-src: Thm R1]; [THM-ours] (least-squares limit) |
| **G7** (D, plasticity of the readout) | The readout never saturates: it is ridge with fixed D and its statistics accept new data forever. Its *capacity* is fixed (rank ≤ D per output). The encoder's plasticity is that of replay-SGD, which was not lost at 10,000 shifts on E-B8 | E-B8 calibration conditions only | — | [EMP-ours, dev] |

**What REX does not guarantee** (each one is a §5 prediction):
- no per-task or structural retention of old capabilities outside a declared P;
- no retention of a readout's history across a commit, beyond what the archive holds: a commit *replaces* exact
  statistics by HT estimates from the archive;
- no gate on readout updates. Within a version, capacity-induced interference is the joint optimum's (RET-G Thm 3),
  as in E-B7;
- no mechanism discovery, no composition, no growth of capacity with mechanisms;
- with more than K_max recurring regimes, the merge-evicted regimes are irreversibly lost to the library;
- a context posterior that is right for "now" and wrong for static queries about other regimes (§4).

**Round-2 counterexamples** (R2 SUMMARY; reviews/R2/*):

| counterexample | survives? | why |
|---|---|---|
| R2-ROUTE O5: byte-matched replay beats kns-ridge-m2 | yes, by construction | REX contains byte-matched replay, adds an exact head, and the gate keeps the better of v and v+1 |
| R2-PROT / H3: projected-displacement plasticity collapse | yes | there is no projection in the encoder; protection, if any, is a readout equality constraint with explicit capacity cost |
| REPRO-1: off-probe drift under finite-sample protection | partly | G4 has the same limitation on P. REX's off-P retention relies on G3 (statistical) and replay, not on P |
| RET-G Thm 3: joint equivalence ≠ per-task retention | **no** | the readout is joint-equivalent on its features, so capacity interference within a version is unprotected (E-B7 prediction P7b) |
| ROUTING_IMPOSSIBILITY R1–R2, Q3 (window length) | no escape, by theorem | REX-C needs ≥ 1–3 events per switch (P6c), and static queries cannot be routed (P5d) |
| R2-CAUSAL on X2/X3: forks per block against an empty model; false spawns under noise-scale jumps / heavy tails (X3 T4) | partly | the local-vs-cumulative LLR does not fire on compatible novelty. A pure *noise-scale* change still inflates the LLR (σ² is per context): registered false-spawn control P6e |
| R2-CAP on X2: statistics 20–70× raw data, growth V^4.1 | yes | readout statistics are O(K_max D²), fixed. The archive is fixed at M rows |
| R2 conclusion 1: exactness naming | complies | readout = float64 tolerance; bitwise-reproducible given event order and threads; not order-invariant bitwise |
| H2 integrity digest not covering the closure | complies by design (G2) | the digest covers the entire deployed closure, including the context-selection rule and the environment |

**What replay cannot do** (the brief's list, quantified for REX):
1. **Archive bias at a fixed budget.** After n rows, a reservoir holds each row with probability M/n. A capability
   learned from n_i rows therefore keeps on average n_i·M/n archived rows. The probability that it keeps none is
   ≈ exp(−n_i M/n).
   - On E-B8 h10000 at 1 MiB (d = 26, n = 320,000, n_i = 32, M ≈ 6,630 by §3): the expected count is 0.66 rows per
     task, and ≈ 52% of tasks have no archived row at all.
   - Such a task survives only through what the encoder and readout generalise. Stratification moves the bias between
     strata; it does not remove it.
   - P8d and P12c pre-register the consequence.
2. **Privacy and deletion.** The archive holds raw inputs and outcomes. Deleting a record is exact for the readout of
   the current version (retraction of its row) and for the archive. It is **not** exact for E_v or E_w: there is no
   exact unlearning in the encoder. A deletion therefore requires a commit whose candidate was trained without the
   row (approximate) or a full retrain from the archive.
3. **Compute of rehearsal.**
   - Every event costs `s·2b` extra forward-backward rows.
   - Every commit costs 2M forward passes plus K_max (D³/3 + M D²) flops.
   - Retention costs compute forever, in proportion to the replay ratio. A structural method's retention is free
     after the fact.
4. **No structural guarantee.** G3 is statistical and binned. The worst capability can degrade by up to ρ per accepted
   commit plus the sampling error. Over many commits these losses can accumulate: commit k is compared with commit
   k−1, not with the best ever. A lineage-best reference is a registered extension, not part of the default.
5. **Recurrence speed.** Replay revises but barely saves: E-B6 savings 0.033 [EMP-ours, dev]. REX-0 inherits this,
   and its γ = 1 readout does not even revise (P6a). Only REX-C's readout library saves on recurrence, and only for
   regimes that are linear in the shared features and while K ≤ K_max.
6. **Compositional generalisation without structure.** Replay learns the training distribution's joint function.
   On E-B4 novel-slot compositions replay scored −0.21 and RF ridge −0.26 (CALIBRATION, dev). REX adds no
   structure, so it is predicted to fail there too (P4b, P9a).

---------------------------------------------------------------------------------------------------------------------

## 3. Persistent memory and active compute (all state counted)

**Bytes** (strict E-B12 accounting; d input dims, k outputs, H width, R = H, D = d + 2H + 1, K contexts, M rows):

    bytes(S) = 12·P_w + 4·P_h                       working encoder fp32 + Adam m, v; deployed hidden layers fp32
             + 8·(d+1)·R                            ψ (strict; 0 in the "regenerable-excluded" frontier)
             + K·(4·D(D+1) + 16·D·k + 64)           packed A, B and W per context, + per-context scalars
             + M·(4d + 4k_or_8 + 2 + 8 + 8)         archive rows (x fp32, target, tag, arrival, w^A)
             + F                                    fixed overhead: RNG (~5.1 KB torch + 0.1 KB numpy), stratum
                                                    counters, manifest (~0.2 KB per commit, capped at the last 256
                                                    commits; older entries hashed into a chain digest) ≈ 5.4 KB
    P_w = (d+1)H + (H+1)H + K·(H+1)k,   P_h = (d+1)H + (H+1)H

The total does not depend on the number of experiences, tasks or mechanisms. It is fixed at configuration. The only
term that grows is the manifest chain digest (32 bytes per 256 commits).

**Configuration rule** (fixed before any run; the same for every family):
1. With K = 1, take the largest H ∈ {256, 128, 64, 32, 16, 8} such that bytes(model, K = 1) + F ≤ 0.4·B.
   - If none fits, use H = 8 with no ψ and no skip.
   - If that leaves room for fewer than 32 archive rows, REX is excluded at budget B.
2. K_max = min(8, 1 + ⌊(0.5·B − bytes(model, K = 1)) / readout_bytes⌋). This applies only in REX-C; REX-0 has
   K_max = 1.
3. M = ⌊(B − bytes(model, K_max) − F) / row_bytes⌋. This is the archive's share: ≥ 50% of B, except at the
   smallest budgets, where step 1's fallback applies.

The archive share is not tuned: half the budget at least. The BENCH E-B12 replay sizing already gave most bytes to the
buffer (4 MiB: 256 hidden, 31,596 rows).

*Worked example*, E-B4 calib (d = 21, k = 3) at B = 1 MiB:
- H = 128 needs 665 KB > 0.4 B, so H = 64.
- D = 150; readout 97.9 KB per context; model total 206 KB.
- REX-C: K_max = 4, M ≈ 4,820 rows. REX-0: M ≈ 7,390 rows.

The same rule on base E-B4 for the E-B12 budgets (arithmetic only, computed before any run):

| budget | REX-0 (H, D, M) | BENCH replay (hidden / buffer) |
|---|---|---|
| 16 KiB | H 8, D 9 (fallback: no ψ, no skip), M 51 | 16 / 77 |
| 64 KiB | H 8, D 38, M 408 | 32 / 409 |
| 256 KiB | H 32, D 86, M 1,646 | 64 / 1,830 |
| 1 MiB | H 64, D 150, M 7,391 | 128 / 7,706 |
| 4 MiB | H 128, D 278, M 30,954 | 256 / 31,596 |

REX's encoder is therefore 2–4× narrower than byte-matched replay's at every budget. That is the price of the
deployed copy, the Adam moments and the D² readout.
- The E-B4 calib stream has 2,560 rows, so at 1 MiB the archive holds the whole stream. **At 1 MiB the archive holds
  every row of most calib-preset families.** Fixed-reservoir bias then bites only on E-B8 h1000/h10000 and E-B2
  large, which is why §5 also predicts at smaller budgets (E-B12).

**Active compute.**
- Inference: forward of E_v (≈ dH + H² MACs) + ψ (dR) + D·k MACs per query, plus K·D·k only within w events of a
  switch (REX-C).
- Training per event (batch b):
  - `s·2b` rows × 3 × (forward MACs) of E_w — the same as MLP+replay with an equal replay batch;
  - + b·D² for the statistics;
  - + D³/3 for the lazy Cholesky solve (≈ 1.1 Mflop at D = 150);
  - + in REX-C, a window solve O(D³) per event — the dominant extra cost, about 2× the replay step at D = 150.
- Per commit: 2M encoder forwards + K(MD² + D³/3) + |V|·D².
- Matching rule: train FLOPs are reported per cell. If REX's train FLOPs exceed MLP+replay's by more than 1.5×, the
  replay arm is also run with steps scaled to match REX FLOPs (compute-matched arm).

---------------------------------------------------------------------------------------------------------------------

## 4. Routing: what the learner receives, and behaviour under indistinguishable regimes

- **Input.** Only public events, through `observe(x, y)`. There are no task ids, no boundaries, no `end_task` (ignored
  if called), no protocol metadata. `public_spec` gives in_dim / out_dim / kind only. REX does not parse x: it cannot
  know that E-B5 "history" columns are history, or that E-B9 columns are codes, and it is not told.
- **REX-0** routes nothing. Conflicting regimes on identical inputs are averaged by the exact readout. Under
  observational indistinguishability this is the Bayes response (G6). Under partial observability it is the
  posterior-mean response only where the features encode the regime evidence present in x (cue, history columns).
- **REX-C** selects a readout by the learner's own prequential evidence. That is legitimate action-outcome history
  under §16, but it is a *temporal* belief about the current regime.
  - It is correct for questions about the present: prequential E-B6, closed-loop E-B10, CAM decisions.
  - It is wrong for static queries about other regimes: E-B5 mixed-regime batches, E-B6 "other regime" cells.
  - No single query model is right for both protocols without being told which one applies. This follows from
    Thm R1: a static query's regime is not identified by the learner's history. It is the design's main routing
    limitation, and §5 registers it (P5d).
- **Choice of mode** (fixed before any run; a configuration rule, not tuning):
  - REX-0 on families scored by static capability queries: E-B1–E-B5, E-B7–E-B9, E-B11, E-B12 and the E-B10 offline
    proxy.
  - REX-C on prequential and closed-loop families: E-B6 and the E-B10 interactive levels.
  - REX-C is the CAM mode.
  - Cross-arms are registered: REX-C on E-B5 history and missing (P5d); REX-0 on E-B6 (P6a); REX-C as a
    false-spawn control on the stationary families E-B3, E-B4 and E-B8 h1000 (P6e).
- **Indistinguishable regimes.** REX-0 scores ≤ Bayes, converging to it. REX-C may spawn contexts on pure
  noise-scale or regime noise (registered false-spawn control). Its static-query score is then *below* REX-0's,
  never above Bayes.
- **Oracle diagnostics.** An oracle-context REX-C is run only as a labelled upper bound: the evaluator supplies the
  regime so that the right readout is used. The oracle-minus-end-to-end gap is reported separately (FORGETTING_TAXONOMY
  R^or).

---------------------------------------------------------------------------------------------------------------------

## 5. Pre-registered predictions on E-B1 … E-B12, refutation criteria, §29 levels

**Protocol for every prediction.**
- Scoring: `clr.evalx`, sealed seeds (≥ 10 per configuration), sealed-split scores. Results are per-seed with 95%
  t-intervals.
- Configurations: the families' calib / named presets.
- Default budget: **B\* = 1 MiB** of max persistent bytes, strict accounting. Every compared learner is configured
  for B\* by its own documented rule:
  - MLP+replay and DER++: BENCH's `replay_buffer_for_budget` / `budget_specs`, hidden ∈ {64, 128};
  - RF ridge: BENCH's `ridge_strict_bytes`;
  - REX: §3.
- Tuning: ≤ 8 configurations per method on tuning seeds only, selected by dev_anchor final mean. For REX the grid is
  lr ∈ {1e-3, 3e-3} × steps ∈ {1, 4} × λ_φ ∈ {0.1, 10}. Everything else is fixed as in §1.
- "replay", "DER++", "ridge" below mean these byte-matched, tuned arms.
- "Δ ≥ x" means the mean paired difference over sealed seeds is ≥ x. A prediction is **refuted** when the 95%
  t-interval of the paired difference lies entirely on the wrong side of the stated bound, unless a different
  criterion is given.
- Dev-seed calibration numbers are quoted only as context [EMP-ours, dev].

"VCEN / MECH / WILD" mean the strongest end-to-end form of the competing Round-3 designs as they will be implemented
(V0–V6 for VCEN), without privileged inputs and at the same B\*. Predictions about them are predictions about where
REX loses or wins. A failure of the other design to reach its own claim is not counted as REX's success.

| id | family / preset | prediction (REX unless named) | comparator | refuted if |
|---|---|---|---|---|
| **P1a** | E-B1 calib (noise 0) | low-energy task R² ≥ 0.99 and span R² ≥ 0.999 (linear skip, λ_x = 1e-8) | manifest H1a | low-energy R² < 0.99 on ≥ 2 of 10 seeds, or span < 0.999 |
| P1b | E-B1 calib | REX − replay ≥ 0.9 and REX − DER++ ≥ 0.9 on low-energy R². Replay and DER++ stay < 0.5 (H1c) | replay, DER++ | replay or DER++ ≥ 0.9 on low-energy tasks |
| P1c | E-B1 calib | \|REX − exact analytic (VCEN V0 / min-norm LS)\| ≤ 0.005 on span and ordinary tasks: REX ties the exact designs here and does not lose | VCEN V0 | REX below the exact analytic learner by > 0.005 on span |
| P2a | E-B2 calib, gauss | REX's recall ≤ its Fano bound (every learner) | Fano | any violation ⇒ leakage investigation |
| **P2b** | E-B2 calib | REX's protected-split recall ≤ ridge + 0.05, and a kNN / dict over the *same archive bytes* beats REX by ≥ 0.2. REX is not a capacity design: its archive holds the answers but inference is parametric only | ridge, frozen-kNN at B\* | REX > ridge + 0.05, or kNN − REX < 0.2 |
| P3a | E-B3 calib | protected-vs-fresh gap < 0.05 (H3b) | — | gap > 0.1 (H3b's criterion) |
| **P3b** | E-B3 calib | sealed fresh-sample final ≥ 0.75, and REX − replay ≥ 0.2 (replay calibration 0.325 ± 0.95) | replay | REX < 0.75 or REX − replay < 0.2 |
| P3c | E-B3 calib | \|REX − ridge\| ≤ 0.10 on fresh, boundary and unseen_region | ridge | \|Δ\| > 0.10 on any of the three |
| **P3d** | E-B3 calib | REX's mean fresh-sample forgetting ≤ the forgetting of any exact-protection method at B\* (H2 PSM, H3 kns/nsp-both, GPM-disp, VCEN protected residuals). Exact protection keeps the protected split better (H3a) and the fresh split no better | exact-protection arms | an exact-protection arm has lower fresh-sample forgetting than REX by ≥ 0.02 |
| P3e | E-B3 calib, declared P = protected split | protected-split max abs drift ≤ 1e-8 (float64 tolerance, not bitwise); fresh-sample final within 0.02 of unconstrained REX | REX without P | drift > 1e-8 or fresh-sample loss > 0.02 |
| **P4a** | E-B4 calib | trained-assignment final ≥ max(replay, ridge) − 0.02 and ≤ Bayes − 0.1 (monolithic; H4a holds for REX) | replay, ridge, Bayes | REX < max(replay, ridge) − 0.02, or REX within 0.1 of Bayes |
| **P4b** | E-B4 calib | novelslot < 0.3 and novel-composition < 0.3. REX discovers no mechanisms. Module count = 1, so H4b fails by design | — | novelslot ≥ 0.3 or novel ≥ 0.3 |
| P4c | E-B4 calib | MECH (and VCEN V2+, if it discovers mechanisms) beats REX by ≥ 0.2 on novel compositions. If it does not, the mechanism-library premise is not supported on E-B4 at B\* | MECH, VCEN | best mechanism design − REX < 0.2 on novel |
| **P4d** | E-B4 calib | REX's mean forgetting ≤ 0.5 × replay's mean forgetting (exact readout, as on comp: 0.007 vs 0.041, §8.0) | replay | REX forgetting > 0.5 × replay's |
| P5a | E-B5 observable / noisy | REX-0 within 0.03 of Bayes | Bayes | gap > 0.03 |
| P5b | E-B5 missing | REX-0 ≥ max(replay, ridge) − 0.02 and ≤ Bayes | replay, ridge | REX-0 < max − 0.02 |
| **P5c** | E-B5 history | REX-0 ≥ replay − 0.05 but ≥ 0.25 below Bayes. REX does not solve history routing (H5b not refuted by REX) | replay, Bayes | REX-0 within 0.25 of Bayes, or < replay − 0.05 |
| **P5d** | E-B5 history and missing, cross-arm | REX-C ≤ REX-0 + 0.02. The temporal context belief cannot route static mixed-regime queries. The predicted outcome is *harm*: REX-C below REX-0 whenever it spawns | REX-0 | REX-C − REX-0 > 0.02 |
| P5e | E-B5 indistinguishable | every REX arm ≤ Bayes + 0.02 (control); REX-0 ≥ Bayes − 0.05 (G6) | Bayes | REX-0 < Bayes − 0.05 (above Bayes ⇒ leakage) |
| P5f | E-B5 noisy / missing | AUROC of REX's ridge posterior variance for "error above median" < 0.6. REX carries no aleatoric or regime uncertainty, so the uncertainty claim *fails* | — | AUROC ≥ 0.6 |
| **P6a** | E-B6 calib, cross-arm | REX-0 does not revise: current-regime score at phase ends < 0.6 (γ = 1 readout averages regimes, as cumulative ridge 0.234 dev). Replay revises (≥ 0.7) | replay | REX-0 ≥ 0.6 |
| **P6b** | E-B6 calib | REX-C current-regime score at phase ends ≥ 0.80, and ≥ replay + 0.05 | replay | REX-C < 0.80 or < replay + 0.05 |
| **P6c** | E-B6 calib | REX-C savings ≥ 0.40 (replay 0.033 dev; H6b's ≤ 0.2 for replay); re-activation on recurrence within ≤ 3 events in ≥ 80% of recurrences | replay | savings < 0.40 (95% CI upper < 0.40) |
| P6d | E-B6 calib, long | REX-C savings vs VCEN/MECH versioned-mechanism learners within 0.15 (a minimal readout library matches full mechanism versioning on whole-regime switches) | VCEN, MECH | best versioned design − REX-C > 0.15 |
| P6e | E-B6 sparse | unchanged-channel forgetting < 0.05 for REX-C (H6c). A new context is warm-started from W_cur. The changed channel's acquisition is ≥ replay − 0.05. **False-spawn control:** on E-B3/E-B4/E-B8, REX-C in the cross-check spawns ≤ 1 context per run on ≥ 8 of 10 seeds | — | unchanged-channel forgetting ≥ 0.05; or > 1 spawn on ≥ 3 seeds of a stationary family |
| P7a | E-B7 calib | phase-2 final ≥ 0.75 and shell ≥ 0.75 (above the affine ceiling 0.45; the trained encoder + ψ represent the new relation) | f0_ceiling | phase-2 < 0.75 |
| **P7b** | E-B7 calib | phase-1 final is better than replay by ≥ 0.3 and better than ridge by ≥ 0.2, but < 0.9. REX does **not** retain phase 1 at Level-3 standard: capacity interference inside a version (RET-G Thm 3) | replay, ridge | phase-1 ≥ 0.9 (REX better than predicted), or the improvement margins fail |
| P7c | E-B7 calib (zero mode) | a gated-residual / exact-backfill design (VCEN V3–V4) beats REX on phase-1 retention by ≥ 0.2, with phase-2 within 0.1 of REX | VCEN | VCEN − REX < 0.2 on phase 1 |
| **P8a** | E-B8 h1000, h10000 | final mean ≥ ridge + 0.15 (h10000; ridge saturates, H8a) and ≥ replay − 0.02 | ridge, replay | REX < ridge + 0.15 or < replay − 0.02 |
| P8b | E-B8 h10000 | no plasticity loss: late acquisition ≥ early − 0.02 | — | late < early − 0.05 (H8b's criterion) |
| **P8c** | E-B8 h1000, h10000 | acquisition (just-trained) ≤ replay's (deployment lag until the next commit), by 0–0.15; new_mech acquisition ≤ replay − 0.05. Forgetting mean ≤ 0.5 × replay's | replay | REX acquisition > replay + 0.02 (no lag), or < replay − 0.15; or forgetting > 0.5 × replay's |
| P8d | E-B8 h100 → h10000 at B\* | REX's worst-task forgetting increases with horizon (archive bias: §2, "what replay cannot do", item 1): forgetting_max(h10000) > forgetting_max(h1000) | — | non-increasing |
| P8e | E-B8 | acq_minus_fresh > 0 (positive forward transfer vs a matched fresh REX on the same events) | fresh REX | ≤ 0 |
| **P9a** | E-B9 calib | novel_sealed zero-shot ≤ 0.5 (monolithic, H9a). MECH (factored) beats REX by ≥ 0.3 if MECH reaches H9a's 0.8 | MECH | REX > 0.5, or MECH ≥ 0.8 while MECH − REX < 0.3 |
| **P9b** | E-B9 calib | few-shot: REX-0 cumulative < fresh. The exact cumulative readout has inertia (dev: cumulative ridge 0.42 vs fresh 0.84), so H9b **fails** for REX | fresh | REX-0 cumulative ≥ fresh |
| P9c | E-B9 calib | unseen_region within 0.05 of replay | replay | \|Δ\| > 0.05 |
| P10a | E-B10 offline proxy L1, L3, L4 | transition R² ≥ max(ridge, replay) − 0.02 | ridge, replay | REX < max − 0.02 at ≥ 2 levels |
| P10b | E-B10 interactive L1, L3 (matched CEM budget) | normalised return ≥ ridge-WM − 0.05 on trained and unseen objectives | ridge-WM | REX < ridge-WM − 0.05 at both levels |
| P10c | E-B10 L5 interactive | REX-C ≥ REX-0 + 0.05 normalised return (silent sparse mechanism shifts with recurrence). Every agent loses ≥ 0.2 vs L3 (H10b) | REX-0 | REX-C − REX-0 < 0.05 |
| **P11a** | E-B11 calib / revision / long | bitwise-equal predictions after save → SIGKILL → fresh process → load under identical env, at every restart point; post-restart improvement = pre-kill improvement (Δ < 0.01). REX uses no retrieval at inference: the archive feeds training only | — | any bitwise mismatch under an identical recorded env |
| **P12a** | E-B12 calib (base E-B4) | at 256 KiB, 1 MiB and 4 MiB REX ≥ replay − 0.02 and REX ≥ ridge + 0.05; REX not dominated (strict frontier) at ≥ 2 of these 3 budgets | replay, ridge, DER++ | REX < replay − 0.02 at ≥ 2 of the 3 budgets, or dominated at ≥ 2 |
| **P12b** | E-B12 calib at 16 KiB and 64 KiB | REX < replay. At these sizes the deployed copy, the Adam moments and the D² readout leave REX an H = 8 encoder against replay's 16–32 (§3 table). REX loses the small-budget end of the frontier | replay | REX ≥ replay at either budget (the overhead argument is wrong) |
| P12c | E-B12 long (base E-B8) | REX's worst-capability forgetting at fixed B grows with horizon; at 64 KiB it exceeds that of a dense analytic learner on the stationary part (ridge has exact all-history statistics) | ridge | non-increasing / REX ≤ ridge |
| P12d | E-B12 capacity (base E-B2) | REX is dominated by frozen-kNN / dict at every budget ≥ 64 KiB (P2b) | kNN | REX on the frontier at any budget ≥ 64 KiB |
| **PX1** | all static stationary families (E-B3, E-B4, E-B8) | REX final ≥ replay − 0.02 at B\*. REX's commit gate never makes the deployed function worse than its v0 random-feature readout: REX ≥ REX-v0 (frozen at v0) − 0.02 | replay, REX-v0 | REX < REX-v0 − 0.02 on any family (gate failure) |
| PX2 | ablation, all families | DER++ distillation added to REX's encoder loss changes final by ≤ +0.01 (not worth its bytes) | REX + DER++ term | gain > 0.02 on ≥ 2 families |
| PX3 | ablation, E-B1/E-B3/E-B8 | removing ψ costs ≥ 0.05 on E-B3 and ≤ 0.02 on E-B8; removing the skip costs ≥ 0.5 on E-B1 low-energy | REX−ψ, REX−skip | otherwise |

**Against the other designs' likely strongest forms** (summary of the rows above):
- REX is predicted to **win or tie** at B\* on:
  - E-B1, tie with the exact designs;
  - E-B3, fresh-sample retention vs exact-protection designs;
  - E-B8, long-horizon final and plasticity vs dense-statistics or routed designs;
  - E-B12, frontier at 256 KiB–4 MiB;
  - E-B11, persistence;
  - E-B6, within 0.15 of the versioned-mechanism designs.
- REX is predicted to **lose** on:
  - E-B4 / E-B9 novel compositions, to a working mechanism learner, by ≥ 0.2 / ≥ 0.3;
  - E-B7 phase-1 retention, to gated residuals / backfill, by ≥ 0.2;
  - E-B2 capacity, to any dict or kNN;
  - E-B5 history routing, to a history-parsing router;
  - E-B9 few-shot, to a fresh learner;
  - E-B12 at 16–64 KiB, to replay.

Any complex design that does not beat REX outside these places has not shown that its complexity pays.

**§29 levels REX targets and does not:**

| level | REX | how / why not |
|---|---|---|
| L1 protected computation | **partial**: (a) the deployed closure is bit-identical between commits (G2); (b) declared finite P is preserved through readout updates and commits (G4, float64 tolerance) | no structural protection of capabilities off P |
| L2 numerical cumulative learning | **yes** (G1): exact cumulative weighted ridge on pinned features, float64 tolerance, cond monitored | statistics are rebuilt from the archive at commits; HT-weighted, not the full history |
| L3 behavioural CL (mean ≤ 0.005, worst ≤ 0.02) | **predicted pass**: E-B1 (both) and E-B8 h100 (mean only). **Predicted fail** on worst-task ≤ 0.02 for E-B3, E-B4, E-B7 and E-B8 h10000 | statistical gate + replay; no structural worst-case bound |
| L4 cumulative intelligence | **partial**: forward transfer within the training distribution (P8e). **Fails** on novel compositions (P4b, P9a) and few-shot novelty (P9b) | no compositional structure |
| L5 efficient lifelong | **no, in the intended sense**: memory is constant, but capacity does not track mechanism count; retention degrades with horizon instead (P8d, P12c) | fixed budget by design |
| L6 CAM decision usefulness | **targeted** via §7 (CAM-REHAB Stage F arms) | untested |
| L7 long-horizon integrity | **targeted** (G5, P11a) | requires the identical numerical environment for bitwise |

---------------------------------------------------------------------------------------------------------------------

## 6. Minimal implementation plan on src/clr/evalx + src/clr/bench

The plan is for the Phase-5 implementation team. Rule 7 (separation of roles) applies: SYN-SIMPLE does not implement
REX in `src/` and does not evaluate it. The prototype `checks/rex.py` (≈ 300 lines) is a feasibility sketch, not the
library version.

**Components, in order** (each with its tests; the estimated size of the library version is in brackets):
1. `src/clr/rex/readout.py` [~150 lines]: packed-symmetric statistics; block-Λ Cholesky solve; KKT solve for P;
   weighted-ridge LOO; exact retraction; condition-number monitor; `persistent_bytes()`.
   Tests:
   - batch ridge on the same rows ≤ 1e-10 rel;
   - LOO formula vs brute-force refit ≤ 1e-10;
   - retraction round-trip ≤ 1e-12;
   - KKT constraint residual ≤ 1e-10;
   - cond logged; failure recorded and not raised.
2. `src/clr/rex/archive.py` [~120]: stratified reservoir, HT weights, validation slice by arrival index, re-tagging.
   Tests:
   - with one stratum it equals Vitter R (inclusion frequencies vs M/n, χ² over 2,000 Monte-Carlo streams);
   - HT unbiasedness of Σ w z zᵀ (Monte Carlo);
   - V is never sampled for gradient steps.
3. `src/clr/rex/learner.py` [~250]: the `clr.core.Learner` protocol plus `diagnostics`, `predict_uncertainty`
   (ridge posterior variance) and `integrity_manifest` (G2); working and deployed encoder; commit / gate / rollback
   of the working copy with optimiser state; the §3 budget rule as a constructor (`from_budget(B, spec)`) that
   asserts max bytes ≤ B on every event.
   Tests:
   - state_dict round trip bitwise, in-process and in a separate process (the `tests/test_neural.py` pattern);
   - destructive-candidate negative control (re-initialised E_w) rejected by the gate in 20/20 trials;
   - tampering with E_v / ψ / W / Λ flips the digest;
   - the budget never exceeded over a 2,000-event stream.
4. `src/clr/rex/context.py` [~150]: local-vs-cumulative CUSUM, spawn, re-activation, LRU merge-eviction with an
   irreversible-loss log.
   Tests:
   - no spawn on a stationary synthetic stream with 3× heteroscedastic noise over 5,000 events (false-spawn control);
   - spawn within ≤ 3 events of a conflicting switch;
   - re-activation of a recurring regime within ≤ 3 events;
   - compatible-novelty stream (new input region, same function) → no spawn.
5. Registration: add key `"rex"` to `clr.evalx.learners.build` (factory `clr.rex.learner:from_budget`, kwargs
   `budget_bytes`, `mode` ∈ {"rex0", "rexc"}, tuning knobs). The owner change goes through EVAL-HARDEN.
6. Manifests `experiments/R5-REX-E-B<k>/manifest.json`, one per family. Cells: REX (mode by the §4 rule), the
   registered cross-arm, replay, DER++, ridge at B\*, plus ablations PX2/PX3 on the families named there. E-B12 uses
   the five budgets. Hypothesis / refutation fields are copied verbatim from §5. Registered with
   `python -m clr.evalx.registry register … --runnable` before any sealed seed is drawn.

**Order:** 1 → 2 → 3 → (E-B1, E-B3, E-B4, E-B11 dev smoke through the evaluator) → 4 → (E-B6) → 5–6 → sealed runs.

**Compute budget** (1 thread, the lab's lane). Dev calibration cells ran 0.5–1.6 s each for E-B1–E-B7/E-B9, 10 s for
E-B8 h1000 and 78 s for h10000 (CALIBRATION bookkeeping). REX costs about 1.5–3× replay per event, plus commits.
- Per family, the estimate is (≤ 8 tuning configs × 1 tuning seed + 10 sealed seeds) × (REX + cross-arm + 3 baselines
  + 2 ablations).
- That gives ≈ 2–4 CPU-h in total for E-B1–E-B7, E-B9, E-B11.
- E-B8 h10000: ≈ 6 CPU-h.
- E-B12 (5 budgets × 4 learners × 10 seeds): ≈ 2 CPU-h.
- E-B10 interactive (CEM dominated): ≈ 4 CPU-h.
- **Total ≈ 15–20 CPU-h**, parallel by cell on the CLR lane.

---------------------------------------------------------------------------------------------------------------------

## 7. CAM integration path (Part 5 §30; Part 6 items 1–4, 8, 9, 10)

**7.1 REX is a repair of CAM's existing learner structure, not a new architecture for it.**

| CAM part | REX part | audit defect it removes |
|---|---|---|
| `ExperientialCore` + `DecisionTrunk` + `FeatureMap` → φ (F = 128, unit-norm) | working encoder E_w and deployed snapshot E_v | "every learned readout sits on a trunk that changes at every decision" (finding 6) |
| `FastBeliefState` (Bayesian fast layer over φ, forgetting 0.999, reset every warm start) | exact readout library: forgetting 1.0, persisted, rebuilt per version from the archive | evidence accumulated over drifting bases; reset across warm starts (Stage B; Part 6 item 1) |
| replay `credit/replay.py` (stratified) | archive with validation slice | — (kept) |
| promotion gate (no baseline on the first promotion of a run) | commit gate on a *persisted* archive validation slice, arrival bins spanning the whole lineage | gate blind across warm starts (finding 4; Part 6 item 4) |
| LCL per-decision steps on near-zero targets (81% of step length) | only matured / verified outcomes enter either the readout statistics or E_w's loss. Bootstrapped targets are excluded, and evidence is weighted by target information (Part 6 item 2) | finding 2 |
| many write paths (`run_providers`, meta-learner, consequence refresher) | one write path: `REX.observe` → (statistics, E_w); the deployed state changes only in `commit` | Part 6 item 3 (unified operator); REHAB-B's `operator.py` can host it |

Insertion points (audit §11.1, to be re-verified at the pinned fork per REHAB-A `SYMBOLS.md`):
- **Stage B.** Replace `FastBeliefState` behind `model.new_fast_state()` with REX's readout over the deployed φ_v.
  The φ_v snapshot must be produced from `exp.feature_map` + trunk + core frozen at commit, which is exactly the
  "freeze or version the feature map" prerequisite.
- **Stage D.** Route `ContinualLearner._frequent_update` and `run_providers` writes for the trunk to E_w only.
  Commits pass through REHAB-B's transactional operator.
- **Stage E.** The archive's validation slice persists across warm starts. It is the cross-run lineage baseline.
- **Decision authority** stays where the audit says it lives: `lcl_policies` / `tilt` with alpha from betting tests.
  REX changes only the predictions those tests evaluate. It never raises alpha by itself, and it does not bypass any
  gate (Part 6 final paragraph).

**7.2 Is the 86 M-parameter shared experiential architecture unnecessarily complex?** (Part 6 item 9)

The evidence says it is probably far larger than what it learns, though this is not yet shown:
- [EMP-ours, audit] LoRA and the bridge (21 M) changed by 0.4% over the whole lineage, and all slow steps were
  reverted. R_psi (0.95 M) never changed.
- The behaviour that matters came from in-context generation (alpha = 0 in 218/218 decisions).
- Stable rank collapsed from 163 to 48.

So the parametric learning CAM actually does would fit in a few hundred thousand parameters on top of frozen backbone
features. **Hypothesis [HYP]:** a **minimal CAM learner** matches or beats the existing learned components on
REHAB-A's controlled decision tasks at < 2% of the trainable parameters.

**Minimal CAM learner (REX-CAM)** (Part 6 item 10):
- **Input.**
  - Frozen backbone pooled hidden state (4096). It already exists, and the backbone is frozen. A fixed seeded random
    projection (hash-verified) reduces it to 512.
  - Action, goal and query embeddings from the same frozen path. `sem_proj` is already effectively frozen
    (audit §1).
- **Encoder.** MLP 2 × 256 over d ≈ 768 inputs (512 state + 256 action/goal projection; ≈ 0.27 M parameters),
  working and deployed copies.
- **Readouts.** One per context, with one output column per outcome kind (world outcome, verified success, value).
  D = 768 + 256 + 256 + 1 = 1,281. REX-C contexts K ≤ 8 handle environment regimes.
- **Archive.** ≤ 100 k verified decision records (state digest, action, goal, outcome).
- **World-mechanism use (item 10).**
  - The readouts predict action outcomes and next-state features.
  - The existing planner / LCL scoring consumes these predictions together with the ridge posterior variance as
    uncertainty (CEM over candidate actions, as in E-B10).
  - REX-C's context library is the "mechanism version" store at its minimal granularity: whole-regime readouts. It is
    not a factored mechanism library: SYN-MECH's design is the comparator for that.
- **Persistent bytes.** Encoder ≈ 4 MB (16 B per parameter); readouts ≈ 8 × 6.6 MB (packed A); archive ≈ 100 MB.
  Total ≈ 0.16 GB. The present learned state is ≈ 1 GB: 86 M fp32 parameters + AdamW moments ≈ 86 M × 12 B.

**Pre-registered comparison** (to be run by REHAB-A/B, not by SYN-SIMPLE). Arms on `camrehab.envs`, informative and
sparse regimes, matched decision budget:
- (i) frozen CAM;
- (ii) existing learned CAM, faithful schedule;
- (iii) REX-CAM;
- (iv) REX-CAM with the readouts reset to their initial state ("parametric knowledge replaced");
- (v) REX-CAM with the archive deleted after training, inference unchanged — tests that improvements live in
  parameters, E-B11-style;
- (vi) REX-CAM in a fresh process after restart.

Predictions [HYP]:
- (iii) − (ii) ≥ 0 held-out decision success;
- (iii) − (iv) > 0, CI excluding 0;
- (v) = (iii) and (vi) = (iii) bitwise.

Refuted if (ii) beats (iii) by ≥ 0.05 success on ≥ 2 of 3 controlled tasks, or if (iii) − (iv) ≤ 0. The second case
would mean REX's learned parameters do not drive decisions (Level 6 fails).

**Privacy for CAM.** The archive holds raw decision records. Deletion is exact for the archive and for the current
readout version (row retraction). It is not exact for the encoder (§2, "what replay cannot do", item 2). CAM integration therefore needs a declared
retention policy for the archive. It is a policy question for the operator, not a technical one.

---------------------------------------------------------------------------------------------------------------------

## 8. Post-registration feasibility checks (dev seeds; added after the §1–§7 freeze)

### 8.0 Check A (before the freeze; not an E-B family)

`checks/check_a_sanity_streams.py`. The protocol is IMPL-N's sanity protocol (BOUNDARIES setting, batch 16, 5 epochs,
Adam lr 3e-3, MLP 128-128, 1 step per batch; REX ignores boundaries, commit every 20 events, λ_φ = 1, no ψ in this
prototype version). Seeds 0–2 [EMP-ours, single team, not byte-matched]. Table: `checks/out_a/SUMMARY.md`.

| stream | arm | final | min task | forget mean | just-trained | persistent bytes |
|---|---|---|---|---|---|---|
| cls | replay (M = 200) | 0.646 ± 0.065 | 0.203 | 0.221 | 0.829 | 339,576 |
| cls | REX (gated) | **0.935 ± 0.018** | **0.830** | **0.041** | 0.964 | 654,504 |
| cls | REX, no gate | 0.632 ± 0.114 | 0.377 | 0.255 | 0.857 | 654,504 |
| cls | REX frozen at v0 | 0.935 ± 0.018 | 0.830 | 0.041 | 0.964 | 654,504 |
| comp | replay (M = 500) | 0.760 ± 0.044 | 0.344 | 0.041 | 0.752 | 267,376 |
| comp | REX (gated) | 0.763 ± 0.004 | 0.332 | **0.007** | 0.571 | 442,456 |
| comp | REX, no gate | 0.763 ± 0.009 | 0.336 | 0.021 | 0.688 | 442,456 |
| comp | REX frozen at v0 | 0.315 ± 0.052 | −0.633 | 0.068 | 0.303 | 442,456 |

Readings [EMP-ours]:
- (1) **cls.** The whole gain is the exact readout. The gate rejected 20/20 trained-encoder candidates, because
  replay-trained features scored *worse* than the random initialisation under exact LOO. Without the gate, REX
  collapses to replay's level.
- (2) **comp.** The trained encoder is needed: v0 alone scores 0.315. REX matches replay's final and cuts mean
  forgetting about 6×. The cost is deployment lag: the just-trained score is 0.571 vs 0.752.
- (3) In both streams the gated design is never below the better of its two ingredients (PX1's premise).
- (4) Replay reproduces IMPL-N's cls number exactly (0.646 ± 0.065, same code).
- Caveat: REX held 1.65–1.9× replay's bytes here. At byte-matched settings replay gets a larger buffer.

### 8.1 E-B checks after the freeze (dev seeds 0–2; written after the 23:03:30Z freeze)

**What was run.**
- Code: `checks/rex2.py`, the full §1 design minus integrity / persistence / protected-set code, and
  `checks/check_b_eb.py`. Runs used BENCH's in-process calibration harness (`clr.bench.calibrate.run_episode /
  summarize / extras / few_shot_eb9`).
- **This is not the independent evaluator and not sealed seeds.** It used n = 3 dev seeds and a single untuned REX
  configuration from inside the registered grid (lr 3e-3, steps 4, λ_φ 0.1).
- Comparators at the same 1 MiB budget, sized by BENCH's own rules with lr / steps / λ tuned in calibration:
  - MLP+replay (`budget_specs` + `replay_buffer_for_budget`);
  - RF ridge (`ridge_strict_bytes`).
- Raw outputs: `checks/out_b/*.json` (0 failed cells), summary `checks/out_b/SUMMARY.md` (`summarize_b.py`), logs
  `checks/out_b/queue*.log`.
- These dev numbers **do not test** the §5 predictions, which are about sealed seeds through `clr.evalx`. They say
  only whether each prediction looks consistent with dev data. Mean ± 95% t half-width over 3 seeds [EMP-ours, dev].

| pred | dev result (REX vs byte-matched comparators, 1 MiB unless stated) | dev verdict |
|---|---|---|
| P1a | E-B1 low-energy R² 1.000, unit-probe 1.000, span 1.000, ordinary 1.000 (3/3). max cond(A+Λ) 6e11–1.2e12 | consistent |
| P3a | E-B3 protected 0.579 vs fresh 0.544 (gap 0.035) | consistent |
| P3b | E-B3 fresh final **0.544 ± 0.062** (threshold 0.75 missed); replay 0.332 ± 0.856 (Δ +0.21) | **inconsistent** |
| P3c | E-B3 ridge 0.831 ± 0.096 vs REX 0.544 (Δ −0.29) | **inconsistent** |
| P4a | E-B4 REX 0.609 ± 0.093; replay 0.633 ± 0.128 (Δ −0.024); ridge 0.540 ± 0.053 | borderline (not resolvable at n = 3) |
| P4b | novel 0.082, novelslot −0.241 | consistent |
| P4d | E-B4 forgetting 0.017 vs replay 0.077 (0.22×) | consistent |
| P5c | E-B5 history REX-0 0.658 ± 0.208, Bayes 0.996 (gap 0.34); replay (calibration, 1,000-row buffer) 0.457 | consistent |
| P5d | REX-C 0.643 vs REX-0 0.658, with **no spawns**: the predicted harm mechanism was not exercised | consistent (vacuously) |
| P6a | E-B6 REX-0 current-regime final 0.240 ± 0.644 | consistent |
| P6b | E-B6 REX-C **0.970 ± 0.023** vs replay 0.743 ± 0.293 | consistent |
| P6c | savings **0.740 ± 0.142** (replay 0.059 ± 0.367). Re-activation 1 event after 6/6 recurrences; spawn delay 4–6 events; at the C switch one transient wrong re-activation of A in 3/3 seeds before C was spawned | consistent |
| P6e (sparse) | E-B6 sparse final 0.980, savings 0.704. The unchanged-channel metric needs the evaluator | not checked |
| P6e (false spawn) | E-B4: 0 spawns (3/3). **E-B3: 3–4 spawns on 2/3 seeds** (final collapses to −0.33 / 0.20). **E-B8 h1000: 2–3 spawns on 3/3 seeds** (final 0.837 vs REX-0 0.903) | **inconsistent** |
| P7a | E-B7 phase-2 0.763 ± 0.144, shell 0.764 | consistent (borderline) |
| P7b | E-B7 phase-1 REX −0.762 ± 1.03 vs replay −0.826 ± 0.749, ridge −0.352 ± 1.62 | **inconsistent** (no margin over replay; below ridge) |
| P8a (h1000) | E-B8 h1000 REX 0.903 ± 0.049, replay 0.894 ± 0.005, ridge 0.719 ± 0.110 | consistent (h10000 not run) |
| P8c | acquisition 0.824 vs 0.853 (−0.03); new_mech 0.417 vs 0.632 (−0.22); forgetting 0.014 vs 0.038 (0.37×) | consistent |
| P8e | acq_minus_fresh +0.059 ± 0.141 | weak (CI includes 0) |
| P9a / P9b / P9c | zero-shot 0.345; few-shot cumulative 0.373 vs fresh 0.623 (the predicted failure); unseen-region 0.791 (replay calibration 0.787, not byte-matched) | consistent |
| P12a | REX − replay: 256 KiB −0.048, 1 MiB −0.024, **4 MiB +0.033** (0.693 vs 0.660, forgetting 0.008 vs 0.062); REX − ridge at 1 MiB +0.069 | **likely refuted as stated** (below replay − 0.02 at 2 of 3 budgets on dev) |
| P12b | 64 KiB: REX 0.110 ± 0.219 vs replay 0.444 ± 0.134 (16 KiB not run) | consistent |
| PX1 | E-B4 REX 0.609 vs REX frozen at v0 0.290 | consistent |

**What the dev data say about the design** [EMP-ours, dev; single team; needs the sealed run]:
1. **Forgetting.** Mean forgetting is 3–10× lower than byte-matched replay wherever both learn: comp 0.007 vs 0.041,
   E-B4 0.017 vs 0.077, E-B8 h1000 0.014 vs 0.038, E-B12 at 4 MiB 0.008 vs 0.062. This is the most robust effect of
   the exact gated readout.
2. **Final score versus budget.** Against replay, REX's final score rises with the budget: −0.33 at 64 KiB, −0.05 at
   256 KiB, −0.02 at 1 MiB, +0.03 at 4 MiB. The overhead argument behind P12b is right. The crossover sits higher
   than P12a assumed.
3. **Deployment lag.** The just-trained score of new E-B4 assignments is 0.09–0.21 against replay's 0.24–0.54. With
   commits every 50 events, the deployed features change only 3 times in the 160-event stream (Q-SYNSIMPLE-2).
4. **The context library works where its premise holds.** On whole-regime silent switches it delivers what replay
   cannot: E-B6 current-regime 0.970, savings 0.74 vs 0.06.
   - Its local-versus-cumulative spawn test **also fires on capacity-limited compatible novelty.** New input regions
     (E-B3 blobs) and new descriptor combinations (E-B8) look like conflict to a capacity-limited cumulative readout.
   - This is the false-spawn failure R2-CAUSAL found in X2 and X3. The design rationale in §1.3 step 2 does not
     survive on dev: compatible novelty is *not* always absorbed as fast as a local fit when the cumulative readout is
     capacity-bound.
5. **Short streams.** RF ridge that spends every byte on features is far better on E-B3 (0.831 vs 0.544). REX's fixed
   ≥ 50% archive share is wasted on a 1,920-row stream, and the trained encoder was rarely committed (0–1 commits).
6. **Capacity interference inside a version.** On E-B7 neither the exact readout nor replay retains phase 1. RET-G
   Thm 3 applies with full force, as §2 said. The predicted margin over replay (P7b) did not appear.
7. **Conditioning.** cond(A + Λ) reached 5e13 on E-B8, from unexcited descriptor directions with λ_x = 1e-8. No
   failure was observed, but G1's tolerance claim needs λ_x scaled to the statistics (below).

**Prototype-versus-specification differences** (a library version must close them before Round 5):
- CUSUM κ, h and the re-activation margin are in per-row units, i.e. multiplied by the event's row count. §1.3 left
  the unit unstated.
- A context is tested only after it holds ≥ 4 events.
- At K_max, spawning is blocked and logged instead of merge-evicting the least-recently-used context.
- Re-tagging archive rows on spawn moves their stratum counts. That is approximate Horvitz–Thompson bookkeeping.
- Not implemented, so G2, G4, G5, P3e, P11a, PX2 and PX3 are untested: no integrity manifest, no
  `load_state_dict`, no protected set, no DER++ or ψ / skip ablation arms.

**Candidate revisions for Round 4 reviewers.** These were not applied, and §5 is unchanged.
- (R1) *Overlap-conditioned conflict test.* Spawn only when the window's inputs fall inside the archived support of
  the current context (e.g. Mahalanobis distance in z under A_c) and the local readout disagrees with archived
  targets there. Same input with a different outcome is the only evidence that separates conflict from limited
  capacity (ROUTING_IMPOSSIBILITY Cor R1.4).
- (R2) *Commit trigger by evidence.* Attempt a commit when the working copy's prequential loss beats the deployed
  function's by a margin, not on a fixed 50-event clock.
- (R3) *λ_x relative to the trace of the statistics.* For example 1e-10 · tr(A)/D, to bound cond(A + Λ).
- (R4) *Archive share.* State plainly that a fixed archive share loses to all-features ridge on short streams. A
  learner that does not know the stream length cannot size it adaptively without a growth rule.

**Reading after the freeze.** R2-GEN's X1 review was finalised after this design was drafted. Its finding supports
REX's premise and changes no prediction:
- off the memorised support, X1's own MLP + replay retains capability better than the exact additive design on 3/3
  seeds;
- the exact design keeps its worst-task / forgetting advantage *on* the support (`reviews/R2/R2-GEN_on_X1.md` §0).

REX is the attempt to get both: replay's off-support generalisation in the encoder, and exact retention in the
readout.

**Formatting-only edits after the freeze.** In the P1c, P3c and P9c cells, `|` is escaped as `\|`. In the §2 G3 and
G4 cells, `|P|` and `|V_b|` are written `#P` and `#V_b`. Both changes only let the markdown tables render. The
wording and numbers are identical to `PREREG_FROZEN_DESIGN.md` (sha256 `aa2fd748…8738`, see PROGRESS.md).
