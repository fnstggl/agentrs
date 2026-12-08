# H2 — Protected Slot Memory (PSM): sparse product-key memory with bit-exact protected computations

Team ARCH-H2, CLR lab, DIRECTIVE Part 3 ("sparse neural memory with protected parameter slots"). Code:
`proposals/H2/proto/`. Builders do not declare success (README rule 7). Every number below is `[EMP-ours]` from the
scripts in §13, aggregated by `proto/analyze.py` (mean and 95% t-interval over 3 seeds via `clr.metrics.mean_ci`), and
needs an independent rerun.

## 0. Verdict

The hypothesis has four parts. Each was tested and is reported separately.

1. **(a) Exact retention of protected computations: CONFIRMED, by construction, under stated operating conditions.**
   The operator set is:
   * frozen, versioned address maps (query map, product keys, top-k);
   * value-only writes that are write-masked off locked footprints;
   * growth by sealed banks behind gates that are functions of frozen state;
   * a row-local, batch-invariant read kernel.

   Under these rules the outputs of protected probes are bit-identical (Theorem 1, §2). The evidence:
   * Zero bit failures in every probe re-evaluation (§5, "Bitwise probe re-evaluations"), including 10^4 and 10^5
     random facts over 1000 task shifts, and save → fresh process → continue learning → third process.
   * Each standard alternative fails measurably: trainable query/keys (≈ 99.5% of old probes re-routed); freezing only
     the values; AdamW on values (all N rows change every step); OpenBLAS GEMM (batch-composition dependent bits);
     null-space projection (≈ 1e-13 error, not bitwise).
2. **(b) Continued plasticity: CONFIRMED only with growth, and capacity is finite and predictable.**
   * A new fact is learnable iff its footprint holds at least one unlocked slot. Measured: blocked == not-learned.
   * One bank holds ≈ (H_m/m)·N bit-protected memorised facts (footprint m = k·H; measured 0.24–0.58 N; theory
     within ~20%).
   * Growth via signature-gated sealed banks restores plasticity: last-10% recall ≈ 1.0 at 10^4 facts. The mask gate
     traps about 7% of late facts. Late recall dips to ≈ 0.93 at 10^5 facts in one bank when sealing is triggered late
     (ρ_seal = 0.5).
   * About 2^87 addressing patterns per bank are irrelevant: durable capacity is bounded by exclusively owned slots.
3. **(c) Generalisation: FALSIFIED for slot memories with random (non-learned) addressing.**
   * Generalisation in a slot memory *is* slot sharing; protection *is* freezing shared slots. The two conflict
     structurally.
   * On compositional held-out combinations, recurring mechanisms and class-incremental Gaussian streams (T = 100–200
     task shifts), PSM is far below the analytic random-feature learner on every stream (§7):
     * final 0.21 vs 0.83 on comp (held-out 0.09 vs 0.81);
     * 0.17 vs 0.86 on mech;
     * 0.33 vs 0.99 on ci.

     It is also below a 0.33 MB MLP with replay on comp and mech. The untuned MLP fails on ci.
   * Its protected probes stay 100% bit-identical while task test scores still decay: point protection is not region
     protection.
   * An occupancy-based region gate restores retention but kills plasticity.
4. **(d) "Growth tracks novel information": PARTLY.**
   * On recurring (jittered) inputs, locked slots grow only ×1.36–1.46 for 20× more experience (§8), and
     novelty-gated protection keeps protection metadata sublinear.
   * On non-recurring inputs (random facts, new regression tasks), growth is linear in protected items, as the
     capacity corollary requires.
   * For exact memorisation a plain hash map is ~10× more byte-efficient and never blocks.

What survives is a precise, auditable primitive: a parametric store whose *designated* computations are immutable,
with per-query certificates and a state digest. It is useful as a protected exception or fact layer beside a
generalising learner, not as the main knowledge substrate. The constructive next step, which is untested, is
learned-then-frozen address maps attached only to new banks (Q-H2-1).

(Sections 1–4 are theory and design; §5 onwards are measurements.)

## 1. Architecture (spec)

One **bank** b (code: `slotmem.py`):

* **Address map** `A_b` (frozen and versioned by content hash; `Addresser`, slotmem.py:74-175). It computes
  `q = query_b(x)`, with a random linear map by default or a supplied, then frozen, learned MLP. Each head splits q into
  two half-queries, L2-normalises them, and scores them against two frozen sub-key codebooks of n unit keys each, giving
  `N = n²` slots. The product-key top-k is exact: the best k of the k×k candidate sums, the construction of Lample et
  al. 2019, also used in facebookresearch/memory `lingua/product_key/memory.py:330-380` @ `7f85280` `[CODE]`. Ties
  break deterministically through a stable sort (lowest index first). Weights are `w = softmax(score/τ)` per head, or
  uniform.
* **Read**: `y_b(x) = Σ_h Σ_j w_{h,j}(x) V_b[I_{h,j}(x)]`. The sum runs in a fixed (h, j) order with element-wise IEEE
  ops only (`read_values`, slotmem.py:190).
* **Batch-invariant kernels**: every matrix product in the read path uses `bi_matmul` (slotmem.py:46). It is sequential
  accumulation with separate multiply and add, no BLAS, no FMA, no threads. So every output bit depends only on that
  row's input and the state.
* **Banks and gates (growth)** (`_forward` slotmem.py:314, `closes` :236, `footprint_sig` :177):
  * `y(x) = Σ_b g_b(x) y_b(x)`, with `g_0 = 1` and `g_b = g_{b-1} ∧ ¬closes_{b-1}(x)`.
  * `closes_{b-1}(x)` holds when bank b-1's 64-bit footprint signature of x is in the sealed bank's set of protected
    signatures (gate `sig`, the default). The ablation gate `mask` closes when the footprint is entirely locked.
  * A closed gate is applied with `np.where`, so it is a bitwise no-op on the running sum.

State that persists: per bank, the seed and content hash of the address map (plus weights if learned), `V_b` (N×out,
float64), the lock bitmap `L_b`, the first-lock epoch, the written bitmap, the sorted signature set and the sealed flag
(`state_dict`, slotmem.py:521).

**Update operators (the only mutations):**

* **U1 write** (fast timescale, every batch). Writes go into the *newest* bank only, for rows whose gate is open there.
  The residual is `R = Y − y(X)`. The update is `ΔV = η A_a^T (A_a A_a^T + λI)^{-1} R`: the minimum-norm ridge
  correction over the admissible coordinates `A_a`.
  * Mode `bitwise`: admissible coordinates are the footprint slots that are not locked (a write mask).
  * Mode `nullspace`: admissible directions are the footprint projected onto the null space of the linear constraints
    `Σ_{s∈F(p)} w_{p,s} ΔV[s] = 0` of every protected probe p that touches the footprint. This is OWM/GPM-style
    projection applied to slot values.
  * Mode `none`: no protection (the "sparse memory finetuning" analogue).
* **U2 consolidate** (slow timescale, at a task boundary or every K samples):
  * Optionally refit over the current-task buffer. The buffer is discarded afterwards and never persisted.
  * Protect *verified* probes: those whose output matches their target to within a tolerance, or is correctly
    classified. Protecting a probe locks its footprint and adds its signature.
  * Unverified inputs are never protected: we do not freeze wrong predictions.
  * Optional per-consolidation budget (`protect_budget`) and novelty gating (`novel_verified`: protect only inputs
    whose pre-write error exceeded a tolerance).
* **U3 grow**: if the locked fraction of the newest bank exceeds ρ_seal (0.5), or optionally every K consolidations
  (`seal_every`), seal it and append a bank with a fresh frozen address map and zero values.

Nothing else mutates the state: there is no optimizer state, no weight decay, no running normalisation, no unlocking.

## 2. Retention invariant and proof

**Definitions.**

* A *protected computation* is a pair (p, y_p). Here p is an input registered by U2 at consolidation epoch v, and y_p
  is the bit pattern `R(p; Θ_v)`, with R the read program and Θ the state.
* A *retention failure* is any later evaluation with `bits(R(p; Θ_t)) ≠ bits(y_p)`.

**Operating conditions (OC):**

* (OC1) Same read-program code. Address-map content hashes match; loading refuses otherwise (`load_state_dict`).
* (OC2) IEEE-754 binary64 with round-to-nearest, and the same element-wise ufunc implementations (`exp` in the softmax
  weights). Verified position- and batch-invariant on this CPU (AVX-512). Cross-CPU-dispatch identity is **not** tested;
  `weights="uniform"` removes the transcendental function altogether.
* (OC3) The state is loaded intact. `locked_digest()` hashes the address-map hashes, lock bitmaps, locked values,
  signature sets and sealed flags.
* (OC4) Only U1–U3 mutate the state.
* (OC5) No hardware memory corruption. This is out of scope; it is detected by the digest.

**Theorem 1 (bitwise retention of protected computations)** `[THM-ours]`. Under OC1–OC5, a probe p protected at epoch
v in bank j satisfies `R(p; Θ_t) ≡ R(p; Θ_v)` bitwise for all t ≥ v and every sequence of U1–U3 operations.

*Proof.* R(p) reads exactly these components:

* (a) the address maps `A_0..A_b*`, where b* is the last bank whose gate is open for p;
* (b) `V_b[F_b(p)]` for b ≤ b*;
* (c) the closing data (signature set or lock bitmap) of banks < b*;
* (d) nothing else. Row-locality (`bi_matmul`, `read_values`, per-row stable sorts, per-row softmax with sequential
  sums) means the arithmetic on p's row does not depend on other rows of the batch.

Then, step by step:

1. **Address maps.** No operator writes `A_b`, so `I_b(p)` and `w_b(p)` are the same bits for every existing bank.
2. **Banks before j.** They are sealed at v, and U1/U2 act only on the newest bank. So `V_b`, `L_b` and the signature
   set are constant for b < j. This fixes `y_b(p)` and the gates `g_1..g_j(p)`. They were open at v, because U2 only
   protects rows whose newest-bank gate is open.
3. **Bank j.** At v, U2 put `F_j(p) ⊆ L_j`, and no operator removes a lock. U1 changes only coordinates outside the
   locks, so `V_j[F_j(p)]` is constant, and therefore so is `y_j(p)`. Sealing j freezes the whole bank.
4. **Banks after j.** They exist only after j is sealed. U2 inserted `sig_j(p)` into j's set at v, and the set is
   frozen at sealing. So `g_{j+1}(p) = 0`, and since gates are ANDs, `g_b(p) = 0` for every b > j. For the `mask` gate,
   `F_j(p) ⊆ L_j` gives the same result.
5. **Output.** The output is assembled as `y ← where(g_b, y + y_b, y)`. With `g_b = 0` the selected operand is the old
   y, so its bits are unchanged whatever `y_b` is (including inf or NaN).

Hence R(p) executes the same operations on bit-identical operands in the same order. ∎

**Corollary 1 (per-query certificate).** For *any* input x, R(x) is frozen from now on if either condition holds:

* (i) its gate closes before the newest bank, so it reads only sealed banks and frozen gates; or
* (ii) it reads the newest bank and `F_newest(x) ⊆ L_newest`.

`SlotMemLearner.certified(X)` (slotmem.py:506) checks this at the cost of one forward pass. So we can certify
*unregistered* inputs at run time too (reported as "certified test fraction"). The ablation gate `sigwm` closes the
next gate when x's read mass in the sealed bank lies ≥ θ on written slots; it is also a function of frozen state, so
Theorem 1 and this corollary still hold.

**Corollary 2.** Any state the proof does not mention can change freely: free values of the newest bank and new
banks. This is where plasticity lives.

**What the theorem does NOT give** (each item is measured in §5):

* Correctness. It freezes whatever was verified.
* Retention of unregistered inputs (test points of the same task) unless they are certified.
* Identity across different CPU dispatch targets or library versions (OC2).
* Anything about the `nullspace` mode. That mode is exact only in real arithmetic (Proposition 3).

**Necessity (counterexamples; why each condition is in the operator set).** Each condition below is violated by
standard practice, and each violation is demonstrated in §5:

* C1 trainable query or keys (addressing drift);
* C1b frozen *values* of protected slots alone are insufficient;
* C2 BLAS GEMM is not batch-invariant;
* C3 AdamW decoupled weight decay and momentum write to every slot. The Meta reference applies AdamW with weight decay
  0.1 to all parameter groups including the values: `lingua/optim.py:104-118`, `weight_decay: float = 0.1` at
  `optim.py:18` @ `7f85280` `[CODE]`. Lin et al. 2025 switch their sparse method to SGD because "adaptive per-parameter
  step sizes, weight decay, and momentum can interact with sparsity in unexpected ways" `[PP]`;
* C4 null-space projection is not bitwise;
* C5 any shared post-memory layer must be frozen. Meta's layer computes
  `value_proj(values(idx, w) * silu(swilu_projection(x)))` (memory.py:304) and has an optional query BatchNorm
  (memory.py:96-99). Training either changes every protected output `[CODE]`;
* C6 removing or reusing a locked slot (merging) breaks the invariant. Consolidation must therefore be *versioned
  migration* (§4.4), never in-place.

## 3. Capacity, saturation, addressing patterns vs durable information

**Proposition 2 (learnability)** `[THM-ours]`. In `bitwise` mode with λ → 0, a new fact (x, y) is writable exactly
iff its newest-bank footprint contains at least one unlocked slot with non-zero weight. If it does, one U1 step fits it
to the ridge tolerance, because a single free coordinate with weight w ≠ 0 can absorb any residual. Measured:
`blocked == not_learned` in every load bin (§6).

**Proposition 3 (load-capacity)** `[THM-ours]`. Assumption (A1): footprints are m distinct slots, i.i.d. uniform over
N, independent of the lock state.

* After M offered facts, the locked fraction is `ρ = 1 − (1 − m/N)^M ≈ 1 − e^{−mM/N}`. Writable facts lock all their
  free slots, and blocked facts have none to lock.
* The number of durable (protected) facts is `D(M) = ∫_0^M (1 − ρ(M')^m) dM'`, which saturates at
  `D_∞ = (N/m)·H_m`, with `H_m` the m-th harmonic number.
* For m = 1, 4, 8, 16 this gives `D_∞ = N, 0.52N, 0.34N, 0.21N`.
* (A1) is false for product keys. Usage is non-uniform (participation-ratio `N_eff/N` = 0.5–0.8), and slots in one
  footprint are positively correlated: they share sub-keys, and nearby queries share slots. So blocking sets in earlier
  than `ρ^m` predicts. The durable totals nonetheless match the formula to within about 20% (§6).

**Corollary (no free lunch from addressing patterns)** `[THM-ours]`.

* A bank has up to `C(N,k)^H` addressing patterns: about 2^87 for N=4096, k=4, H=2.
* But every durable, bit-protected fact whose target was not already predicted must consume at least one previously
  free slot. So `D ≤ N` per bank, plus the facts that were correct without a write (generalisation).
* The number of possible latent codes is therefore irrelevant to durable capacity. Capacity is set by the number of
  *exclusively owned* parameters.
* The durable information is ≤ `N · out · 64` bits per bank, and in practice `(H_m/m)·N` facts.
* Exceeding N per bank requires facts that are predicted correctly *before* being written, i.e. compression or
  generalisation.

**Bitwise vs null-space.**

* Null-space (`nullspace` mode, 1-hop, constraints restricted to the footprint) is exact only in real arithmetic:
  measured: 0.1%–90% of probes bit-identical depending on load (26–37% at the E1/E5 operating points), max error
  ~1e-14 to 1e-10 (§5, §6).
* It buys only 1–4% more durable facts than write-masking at the same footprint (§6). The reason is that a protected
  probe removes one dimension from *every* write whose footprint it touches.
* Reaching the rank bound of about N facts per bank would require *global* compensating solves. Those must store the
  full sparse constraint system (16·m bytes per probe) and touch slots outside the footprint. Not built `[PLANNED]`.

**Saturation behaviour** (measured, §6):

* The blocked rate rises smoothly with the usage-weighted locked fraction ρ_eff. With softmax weights, the values that
  absorb residuals through a single low-weight free slot inflate: max |V| reaches 10²–10⁴ with null-space. This
  inflation degrades interpolation for unprotected neighbours. Uniform weights reduce it 2–5×.
* With mask-gated growth, a *coverage trap* appears. An unprotected input whose old-bank footprint is entirely covered
  by other probes' locks has its gate closed forever and can never be learned: 2% of facts in E1. The signature gate
  removes the trap, because collisions of a 64-bit hash only close gates, they never open them.

## 4. Plasticity, growth, consolidation, multi-timescale

1. **Timescales.**
   * Fast: one-shot residual writes into free slots of the newest bank.
   * Intermediate: refit sweeps over the current-task buffer at consolidation.
   * Slow: protection (locks), sealing and growth.
   * Slowest: a new address-map *version*, allowed only for a *new* bank. A learned query map is admissible only as a
     new frozen version, never as an update to an existing bank (C1).
2. **Growth policy.** Seal when ρ > 0.5, then append a bank of N slots. The cost per bank is constant (N·out·8 bytes
   dense, or only written rows when stored sparsely). The number of banks grows ≈ linearly with protected facts:
   protection storage necessarily grows with the number of independently protected items (Corollary above).
3. **Novelty gating.** Protect only probes whose pre-write error exceeded a tolerance. Tested on recurring, jittered
   facts in §8. This decides whether lock growth tracks novel information or experience count.
4. **Consolidation and merging without deleting the only working representation** `[HYP]`, not built. Bitwise identity
   of a *different* computation is impossible in general. Merging (moving a sealed bank's content into fewer slots or a
   better address map) must therefore be a versioned migration:
   * build the candidate bank;
   * validate it on the sealed bank's registered probes and an independent probe set;
   * switch the version pointer, keeping the sealed bank as the reversible path;
   * record that protected outputs changed by at most ε_migr.

   This is a deliberate, audited exception to Theorem 1, never a silent one.

## 5. Retention: theorem checks and counterexamples (E5, E1, E4)

Setup:

* **E5-A**: random facts, T=300 tasks × 10 facts, N=16384, 3 seeds. Every task's facts are recorded after its
  training and re-evaluated at 6 points.
* Trainable PKMs mirror Meta's `HashingMemory` core: query Linear, keys U(±1/√dk), values N(0, v_dim^-1/2), softmax
  over the top-k scores. Their optimizer settings are AdamW lr 1e-3 (values 1e-2), wd 0.1, 100 steps per task;
  value-only SGD uses lr 1, 30 steps.
* "frozen-rows" = all parameters train, except that the value rows of protected probes' footprints are restored after
  every step.

<!-- BEGIN drift -->
### E5-A addressing drift / retention on random facts (T=300 tasks x 10 facts, N=16384)

| learner | final mean R^2 | just-trained R^2 | frac recorded probes bit-identical | max abs diff | frac probes with changed top-k set |
|---|---|---|---|---|---|
| PSM-bitwise | 0.881 [0.822, 0.940] | 0.881 [0.822, 0.940] | 1.0000 [1.0000, 1.0000] | 0.00e+00 [0.00e+00, 0.00e+00] | 0.000 [0.000, 0.000] |
| PSM-nullspace | 0.884 [0.834, 0.935] | 0.885 [0.834, 0.936] | 0.2601 [0.2219, 0.2983] | 6.00e-14 [4.96e-14, 7.05e-14] | 0.000 [0.000, 0.000] |
| PSM-none | 0.757 [0.746, 0.769] | 1.000 [1.000, 1.000] | 0.0632 [0.0543, 0.0722] | 2.39e+00 [1.93e+00, 2.84e+00] | 0.000 [0.000, 0.000] |
| PKM-values-SGD | 0.610 [0.554, 0.666] | 0.914 [0.909, 0.919] | 0.0488 [0.0365, 0.0611] | 2.18e+00 [1.48e+00, 2.88e+00] | 0.000 [0.000, 0.000] |
| PKM-values-AdamW | -0.087 [-0.121, -0.054] | 1.000 [0.999, 1.000] | 0.0033 [0.0033, 0.0033] | 3.45e+00 [2.96e+00, 3.95e+00] | 0.000 [0.000, 0.000] |
| PKM-all-AdamW+frozen-rows | -0.472 [-0.560, -0.385] | 0.986 [0.981, 0.992] | 0.0033 [0.0033, 0.0033] | 4.21e+00 [3.32e+00, 5.09e+00] | 0.996 [0.994, 0.998] |
| PKM-all-AdamW | -0.445 [-0.691, -0.199] | 1.000 [1.000, 1.000] | 0.0033 [0.0033, 0.0033] | 4.14e+00 [2.94e+00, 5.34e+00] | 0.995 [0.993, 0.998] |

### E5-B value rows changed outside the batch footprint per optimizer step (N=16384, footprint<=80)

- adamw,wd=0.1: 16304.4 [16303.9, 16304.9]
- adamw,wd=0.0: 681.2 [657.3, 705.0]
- sgd,wd=0.0: 0.0 [0.0, 0.0]

### E5-C batch-composition dependence of the read path

- blas_matmul: frac_query_bits_differ_b1_vs_bN=1.00e+00 [1.00e+00, 1.00e+00], frac_output_bits_differ_b3_vs_bN=2.50e-04 [2.50e-04, 2.50e-04], frac_topk_set_differ_b3_vs_bN=0.00e+00 [0.00e+00, 0.00e+00], max_abs_output_diff=1.42e-15 [-3.18e-15, 6.03e-15]
- batch_invariant: frac_query_bits_differ_b1_vs_bN=0.00e+00 [0.00e+00, 0.00e+00], frac_output_bits_differ_b3_vs_bN=0.00e+00 [0.00e+00, 0.00e+00], frac_topk_set_differ_b3_vs_bN=0.00e+00 [0.00e+00, 0.00e+00], max_abs_output_diff=0.00e+00 [0.00e+00, 0.00e+00]

### E5-D null-space-projected query updates (32 protected probes, 200 updates of 5% norm)

- after 1 updates: max_abs_query_diff_probes=2.22e-15 [2.22e-15, 2.22e-15], frac_query_bits_differ=1.00e+00 [1.00e+00, 1.00e+00], frac_topk_changed_probes=0.00e+00 [0.00e+00, 0.00e+00], frac_output_bits_differ=9.58e-01 [8.40e-01, 1.08e+00], max_abs_output_diff=2.74e-15 [1.35e-15, 4.13e-15], frac_topk_changed_nonprotected=6.79e-01 [6.47e-01, 7.10e-01]
- after 10 updates: max_abs_query_diff_probes=2.52e-15 [2.20e-15, 2.83e-15], frac_query_bits_differ=1.00e+00 [1.00e+00, 1.00e+00], frac_topk_changed_probes=0.00e+00 [0.00e+00, 0.00e+00], frac_output_bits_differ=9.58e-01 [9.14e-01, 1.00e+00], max_abs_output_diff=3.92e-15 [-1.59e-15, 9.43e-15], frac_topk_changed_nonprotected=9.68e-01 [9.50e-01, 9.86e-01]
- after 50 updates: max_abs_query_diff_probes=3.03e-15 [1.65e-15, 4.42e-15], frac_query_bits_differ=1.00e+00 [1.00e+00, 1.00e+00], frac_topk_changed_probes=0.00e+00 [0.00e+00, 0.00e+00], frac_output_bits_differ=9.48e-01 [9.03e-01, 9.93e-01], max_abs_output_diff=2.61e-15 [8.06e-16, 4.41e-15], frac_topk_changed_nonprotected=9.99e-01 [9.98e-01, 1.00e+00]
- after 100 updates: max_abs_query_diff_probes=3.63e-15 [2.78e-15, 4.47e-15], frac_query_bits_differ=1.00e+00 [1.00e+00, 1.00e+00], frac_topk_changed_probes=0.00e+00 [0.00e+00, 0.00e+00], frac_output_bits_differ=9.58e-01 [8.40e-01, 1.08e+00], max_abs_output_diff=2.85e-15 [2.28e-15, 3.42e-15], frac_topk_changed_nonprotected=1.00e+00 [1.00e+00, 1.00e+00]
- after 200 updates: max_abs_query_diff_probes=4.22e-15 [3.49e-15, 4.95e-15], frac_query_bits_differ=1.00e+00 [1.00e+00, 1.00e+00], frac_topk_changed_probes=0.00e+00 [0.00e+00, 0.00e+00], frac_output_bits_differ=9.58e-01 [8.69e-01, 1.05e+00], max_abs_output_diff=3.57e-15 [3.01e-15, 4.13e-15], frac_topk_changed_nonprotected=1.00e+00 [1.00e+00, 1.00e+00]
- top-k margin distribution: P(margin<1e-15)=0.00e+00 [0.00e+00, 0.00e+00], P(margin<1e-12)=0.00e+00 [0.00e+00, 0.00e+00], P(margin<1e-09)=0.00e+00 [0.00e+00, 0.00e+00], P(margin<1e-06)=8.00e-05 [-5.14e-05, 2.11e-04], P(margin<0.0001)=1.17e-02 [1.00e-02, 1.33e-02], P(margin<0.001)=1.09e-01 [1.07e-01, 1.11e-01], P(margin<0.01)=6.52e-01 [6.46e-01, 6.58e-01], n=5.00e+04 [5.00e+04, 5.00e+04], median_margin=6.35e-03 [6.26e-03, 6.43e-03]
<!-- END drift -->

Reading E5:

* **Addressing drift (C1).** With a trainable query map and keys, the top-k set of essentially every old probe changes
  (column 6), and freezing the protected value rows does not help (C1b). The directive's statement "a frozen module
  does not constitute exact behavioral retention if another component can change its inputs or prevent it from being
  selected" is reproduced exactly.
* **Optimizer writes (C3).** With frozen addressing, AdamW still destroys retention: decoupled weight decay touches all
  N rows every step, and momentum keeps moving rows that left the footprint.
* **Fixed sparse addressing alone is not protection.** SGD writes only the footprint, but footprints overlap, so it
  still forgets.
* **Null-space values (C4).** Probes are retained to ~1e-13 but are not bit-identical.

In numbers:

* **PKM with all parameters trainable.** Final R² ≈ −0.45, and 99.5% of old probes are re-routed (7.8 of 8 slots).
  With the protected value rows frozen it is no better: ≈ −0.47.
* **PKM values-only.** AdamW gives ≈ −0.09 although addressing never changes. SGD gives ≈ 0.61.
* **PSM-none** (exact sparse writes, no protection): ≈ 0.76.
* **PSM-nullspace:** ≈ 0.88, with only ≈ 26% of probes bit-identical.
* **PSM-bitwise:** ≈ 0.88, and its final score *equals* its just-trained score, so forgetting is exactly 0. Its
  just-trained score is < 1 because this single-bank run (no growth) saturates: ~12% of the 3000 facts are blocked.

**E1 (10^4 and 10^5 facts, 1000 task shifts).** PSM-bitwise with growth versus baselines at matched persistent bytes.

<!-- BEGIN facts -->
### E1 random facts at scale

| learner | T x m (facts) | N/bank | recall@0.1 all | first 10% tasks | last 10% tasks | protected/recorded probes (checked) | bit-identical | max abs diff | persistent MB (dense / used) | active FLOPs/query | banks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| analytic | 1000x10 (10000) | 65536 | 0.080 [0.078, 0.082] | 0.084 [0.062, 0.106] | 0.076 [0.072, 0.079] | 10000 [10000, 10000] | 0.0009 [0.0005, 0.0013] | 3.2e+00 [3.1e+00, 3.3e+00] | 1.68 [1.68, 1.68] / 1.68 [1.68, 1.68] | n/a | 1.0 [1.0, 1.0] |
| mlp_replay | 1000x10 (10000) | 65536 | 0.141 [0.125, 0.156] | 0.135 [0.086, 0.184] | 0.173 [0.135, 0.210] | 10000 [10000, 10000] | 0.0010 [0.0010, 0.0010] | 3.2e+00 [2.7e+00, 3.6e+00] | 1.67 [1.67, 1.67] / 1.67 [1.67, 1.67] | 138738 [138738, 138738] | 1.0 [1.0, 1.0] |
| psm_bitwise_grow | 1000x10 (10000) | 65536 | 0.987 [0.983, 0.992] | 1.000 [1.000, 1.000] | 0.999 [0.998, 1.001] | 9868 [9818, 9918] | 1.0000 [1.0000, 1.0000] | 0.0e+00 [0.0e+00, 0.0e+00] | 1.68 [1.68, 1.68] / 1.42 [1.42, 1.43] | 81952 [81952, 81952] | 2.0 [2.0, 2.0] |
| psm_bitwise_grow+maskgate | 1000x10 (10000) | 65536 | 0.969 [0.961, 0.976] | 1.000 [1.000, 1.000] | 0.929 [0.921, 0.937] | 9669 [9583, 9754] | 1.0000 [1.0000, 1.0000] | 0.0e+00 [0.0e+00, 0.0e+00] | 1.61 [1.61, 1.61] / 1.33 [1.32, 1.33] | 81952 [81952, 81952] | 2.0 [2.0, 2.0] |
| psm_none | 1000x10 (10000) | 65536 | 0.307 [0.295, 0.319] | 0.167 [0.144, 0.190] | 0.750 [0.668, 0.831] | 10000 [10000, 10000] | 0.0674 [0.0618, 0.0730] | 2.5e+00 [2.2e+00, 2.8e+00] | 0.80 [0.80, 0.80] / 0.89 [0.89, 0.90] | 40976 [40976, 40976] | 1.0 [1.0, 1.0] |
| psm_nullspace | 1000x10 (10000) | 65536 | 0.959 [0.951, 0.967] | 1.000 [1.000, 1.000] | 0.874 [0.867, 0.881] | 9573 [9488, 9658] | 0.3235 [0.2887, 0.3583] | 8.3e-14 [-1.1e-13, 2.7e-13] | 2.03 [2.02, 2.04] / 2.12 [2.10, 2.13] | 40976 [40976, 40976] | 1.0 [1.0, 1.0] |
| analytic | 1000x100 (100000) | 1048576 | 0.079 (n=1) | 0.080 (n=1) | 0.074 (n=1) | 100000 (n=1) | 0.0006 (n=1) | 3.5e+00 (n=1) | 8.40 (n=1) / 8.40 (n=1) | n/a | 1.0 (n=1) |
| mlp_replay | 1000x100 (100000) | 1048576 | 0.094 (n=1) | 0.092 (n=1) | 0.111 (n=1) | 100000 (n=1) | 0.0007 (n=1) | 6.3e+00 (n=1) | 13.61 (n=1) / 13.61 (n=1) | 1133282 (n=1) | 1.0 (n=1) |
| psm_bitwise_grow | 1000x100 (100000) | 1048576 | 0.978 [0.976, 0.979] | 0.997 [0.996, 0.999] | 0.929 [0.920, 0.938] | 97585 [97428, 97741] | 1.0000 [1.0000, 1.0000] | 0.0e+00 [0.0e+00, 0.0e+00] | 13.63 [13.62, 13.63] / 12.16 [12.13, 12.19] | 139280 [139280, 139280] | 1.0 [1.0, 1.0] |
| psm_nullspace | 1000x100 (100000) | 1048576 | 0.978 (n=1) | 0.998 (n=1) | 0.928 (n=1) | 97586 (n=1) | 0.2772 (n=1) | 3.4e-14 (n=1) | 25.34 (n=1) / 23.86 (n=1) | 139280 (n=1) | 1.0 (n=1) |
<!-- END facts -->

Reading E1:

* **10^4 facts** (N = 2^16 per bank; it grows to 2 banks).
  * PSM-bitwise+grow recalls ≈ 98.7% of all facts. Recall is ≈ 1.0 on the first and on the last 10% of tasks, and
    every protected probe stays bit-identical.
  * The mask-gate ablation loses ≈ 7% of late facts to the coverage trap.
  * Null-space recalls ≈ 0.96, with only ≈ 32% of probes bit-identical. Unprotected sparse writes recall ≈ 0.31.
  * At the same 1.68 MB, analytic ridge on 458 ReLU features recalls ≈ 0.08 (its capacity is d facts), and MLP plus
    reservoir replay recalls ≈ 0.14.
* **10^5 facts** (N = 2^20, one bank).
  * PSM-bitwise recalls ≈ 0.98, with 0 bit failures. Late-task recall drops to ≈ 0.93 because the single bank
    approaches ρ ≈ 0.5 before the seal triggers (blocked facts). A lower ρ_seal trades bytes for late plasticity.
  * Baselines ran on seed 0 only: analytic (capped at d = 1024, 8.4 MB) ≈ 0.08; MLP+replay at 13.6 MB ≈ 0.09.
  * Null-space at 10^5 (seed 0) gives the same recall, 0.978, but only 27.7% of probes are bit-identical (max error
    3.4e-14), and it uses 25 MB instead of 13.6 MB because it stores the constraint system.
* **Caveat.** These are memorisation streams. Analytic and MLP are *not designed* for 10^4–10^5 independent facts at
  1–14 MB. The comparison shows only that PSM's bytes go into exact recall.

**E4 persistence.** For each seed and stream: train; save (`np.savez`); start a fresh Python process; load (the
address-map content hash is checked); predict every protected probe as one batch, as singletons, and in chunks of 7.
For the facts stream the fresh process then learns 200 more tasks and saves again, and a *third* process re-checks the
original probes. Negative controls: a 1-ulp change to one locked value, and an address-map seed off by one.

<!-- BEGIN persist -->
### E4 persistence

- seed 0 facts: probes=2989, banks=8, one_batch: 2989/2989 sha=True, singletons_first500: 500/500 sha=True, chunks_7: 2989/2989 sha=True, after_continue: 2989/2989 sha=None; after 200 more tasks in process 1: 2989/2989; process 2: 2989/2989; 1-ulp tamper of one locked value: probe check 2988/2989 identical; detected by locked-state digest: True; digest equal in fresh process: True; wrong address map refused: True
- seed 0 ci: probes=1789, banks=8, one_batch: 1789/1789 sha=True, singletons_first500: 500/500 sha=True, chunks_7: 1789/1789 sha=True; 1-ulp tamper of one locked value: probe check 1789/1789 identical; detected by locked-state digest: True; digest equal in fresh process: True; wrong address map refused: True
- seed 1 facts: probes=2991, banks=8, one_batch: 2991/2991 sha=True, singletons_first500: 500/500 sha=True, chunks_7: 2991/2991 sha=True, after_continue: 2991/2991 sha=None; after 200 more tasks in process 1: 2991/2991; process 2: 2991/2991; 1-ulp tamper of one locked value: probe check 2991/2991 identical; detected by locked-state digest: True; digest equal in fresh process: True; wrong address map refused: True
- seed 1 ci: probes=1792, banks=8, one_batch: 1792/1792 sha=True, singletons_first500: 500/500 sha=True, chunks_7: 1792/1792 sha=True; 1-ulp tamper of one locked value: probe check 1791/1792 identical; detected by locked-state digest: True; digest equal in fresh process: True; wrong address map refused: True
- seed 2 facts: probes=2990, banks=8, one_batch: 2990/2990 sha=True, singletons_first500: 500/500 sha=True, chunks_7: 2990/2990 sha=True, after_continue: 2990/2990 sha=None; after 200 more tasks in process 1: 2990/2990; process 2: 2990/2990; 1-ulp tamper of one locked value: probe check 2989/2990 identical; detected by locked-state digest: True; digest equal in fresh process: True; wrong address map refused: True
- seed 2 ci: probes=1791, banks=8, one_batch: 1791/1791 sha=True, singletons_first500: 500/500 sha=True, chunks_7: 1791/1791 sha=True; 1-ulp tamper of one locked value: probe check 1791/1791 identical; detected by locked-state digest: True; digest equal in fresh process: True; wrong address map refused: True
<!-- END persist -->

The probe check alone misses a 1-ulp tamper in about half the cases, because `w·V` rounds the perturbation away. The
locked-state digest catches every case. Audits should therefore compare digests, not just outputs.

<!-- BEGIN nines -->
### Bitwise probe re-evaluations (PSM-bitwise): total 895063, failures 0, one-sided 95% upper bound on per-evaluation failure rate 3.35e-06
- E1: 417271 evaluations, 0 failures
- E2: 60987 evaluations, 0 failures
- E3: 47270 evaluations, 0 failures
- E4: 60094 evaluations, 0 failures
- E5-A: 30727 evaluations, 0 failures
- E6: 278714 evaluations, 0 failures
<!-- END nines -->

## 6. Capacity and saturation (E2)

Setup: single bank, N=4096, no growth. The stream offers random facts in tasks of 10 until the load reaches 1.2 N
facts; after each task the verified facts are protected. "Durable" = protected facts (all of them bit-identical at the
end, in bitwise mode).

<!-- BEGIN saturation -->
### E2 saturation (single bank N=4096, tasks of 10 random facts, load up to 1.2 N facts)

| weights | H x k | mode | durable facts / N | theory D(1.2N)/N (uniform, independent) | bit-identical frac | max abs diff | load (facts/N) at 50% unlearnable | final nominal rho | N_eff/N | max abs V | log2 #addressing patterns |
|---|---|---|---|---|---|---|---|---|---|---|---|
| softmax | 1x1 | bitwise | 0.578 [0.537, 0.619] | 0.699 | 1.0000 [1.0000, 1.0000] | 0.0e+00 [0.0e+00, 0.0e+00] | 0.31 [0.21, 0.42] | 0.578 [0.537, 0.619] | 0.496 [0.418, 0.573] | 3.6 [2.9, 4.2] | 12 |
| softmax | 1x1 | nullspace | 0.578 [0.537, 0.619] | 0.699 | 1.0000 [1.0000, 1.0000] | 0.0e+00 [0.0e+00, 0.0e+00] | 0.31 [0.21, 0.42] | 0.000 [0.000, 0.000] | 0.496 [0.418, 0.573] | 3.6 [2.9, 4.2] | 12 |
| softmax | 1x4 | bitwise | 0.497 [0.487, 0.507] | 0.513 | 1.0000 [1.0000, 1.0000] | 0.0e+00 [0.0e+00, 0.0e+00] | 0.35 [0.31, 0.39] | 0.903 [0.860, 0.947] | 0.575 [0.494, 0.656] | 277.1 [-380.7, 934.9] | 43 |
| softmax | 1x4 | nullspace | 0.506 [0.497, 0.515] | 0.513 | 0.1735 [0.1416, 0.2055] | 2.6e-11 [-8.3e-11, 1.4e-10] | 0.36 [0.34, 0.39] | 0.000 [0.000, 0.000] | 0.575 [0.494, 0.656] | 16293.8 [-17794.9, 50382.5] | 43 |
| softmax | 2x2 | bitwise | 0.522 [0.514, 0.530] | 0.513 | 1.0000 [1.0000, 1.0000] | 0.0e+00 [0.0e+00, 0.0e+00] | 0.37 [0.31, 0.43] | 0.939 [0.922, 0.956] | 0.675 [0.636, 0.714] | 39.5 [5.0, 74.1] | 46 |
| softmax | 2x2 | nullspace | 0.525 [0.519, 0.532] | 0.513 | 0.3109 [0.2310, 0.3908] | 1.8e-13 [-2.2e-13, 5.8e-13] | 0.37 [0.31, 0.43] | 0.000 [0.000, 0.000] | 0.675 [0.636, 0.714] | 137.2 [-135.6, 410.0] | 46 |
| softmax | 2x4 | bitwise | 0.387 [0.381, 0.392] | 0.340 | 1.0000 [1.0000, 1.0000] | 0.0e+00 [0.0e+00, 0.0e+00] | 0.30 [0.26, 0.34] | 0.989 [0.983, 0.996] | 0.708 [0.671, 0.745] | 183.5 [-25.8, 392.9] | 87 |
| softmax | 2x4 | nullspace | 0.393 [0.387, 0.398] | 0.340 | 0.0394 [0.0304, 0.0483] | 7.3e-13 [-8.0e-13, 2.3e-12] | 0.30 [0.26, 0.34] | 0.000 [0.000, 0.000] | 0.708 [0.671, 0.745] | 614.6 [-1393.5, 2622.7] | 87 |
| softmax | 2x8 | bitwise | 0.256 [0.246, 0.266] | 0.211 | 1.0000 [1.0000, 1.0000] | 0.0e+00 [0.0e+00, 0.0e+00] | 0.21 [0.16, 0.27] | 0.999 [0.998, 1.001] | 0.739 [0.704, 0.775] | 402.4 [-390.9, 1195.8] | 161 |
| softmax | 2x8 | nullspace | 0.264 [0.254, 0.275] | 0.211 | 0.0021 [-0.0013, 0.0056] | 8.6e-13 [-5.7e-13, 2.3e-12] | 0.23 [0.21, 0.25] | 0.000 [0.000, 0.000] | 0.739 [0.704, 0.775] | 1216.2 [-483.8, 2916.2] | 161 |
| softmax | 4x4 | bitwise | 0.242 [0.233, 0.250] | 0.211 | 1.0000 [1.0000, 1.0000] | 0.0e+00 [0.0e+00, 0.0e+00] | 0.20 [0.18, 0.22] | 1.000 [0.999, 1.000] | 0.823 [0.789, 0.856] | 105.1 [3.6, 206.5] | 174 |
| softmax | 4x4 | nullspace | 0.248 [0.237, 0.259] | 0.211 | 0.0095 [-0.0035, 0.0224] | 5.1e-13 [-1.1e-12, 2.1e-12] | 0.21 [0.17, 0.25] | 0.000 [0.000, 0.000] | 0.823 [0.789, 0.856] | 199.3 [-66.5, 465.1] | 174 |
| uniform | 1x1 | bitwise | 0.578 [0.537, 0.619] | 0.699 | 1.0000 [1.0000, 1.0000] | 0.0e+00 [0.0e+00, 0.0e+00] | 0.31 [0.21, 0.42] | 0.578 [0.537, 0.619] | 0.496 [0.418, 0.573] | 3.6 [2.9, 4.2] | 12 |
| uniform | 1x4 | bitwise | 0.497 [0.487, 0.507] | 0.513 | 1.0000 [1.0000, 1.0000] | 0.0e+00 [0.0e+00, 0.0e+00] | 0.35 [0.31, 0.39] | 0.903 [0.860, 0.947] | 0.601 [0.525, 0.678] | 29.6 [16.6, 42.6] | 43 |
| uniform | 2x2 | bitwise | 0.522 [0.514, 0.530] | 0.513 | 1.0000 [1.0000, 1.0000] | 0.0e+00 [0.0e+00, 0.0e+00] | 0.37 [0.31, 0.43] | 0.939 [0.922, 0.956] | 0.685 [0.649, 0.721] | 13.3 [12.2, 14.3] | 46 |
| uniform | 2x4 | bitwise | 0.387 [0.381, 0.392] | 0.340 | 1.0000 [1.0000, 1.0000] | 0.0e+00 [0.0e+00, 0.0e+00] | 0.30 [0.26, 0.34] | 0.989 [0.983, 0.996] | 0.731 [0.696, 0.765] | 24.4 [21.0, 27.8] | 87 |
| uniform | 2x8 | bitwise | 0.256 [0.246, 0.266] | 0.211 | 1.0000 [1.0000, 1.0000] | 0.0e+00 [0.0e+00, 0.0e+00] | 0.21 [0.16, 0.27] | 0.999 [0.998, 1.001] | 0.776 [0.744, 0.808] | 62.7 [12.6, 112.7] | 161 |
| uniform | 4x4 | bitwise | 0.242 [0.233, 0.250] | 0.211 | 1.0000 [1.0000, 1.0000] | 0.0e+00 [0.0e+00, 0.0e+00] | 0.20 [0.18, 0.22] | 1.000 [0.999, 1.000] | 0.839 [0.807, 0.870] | 28.3 [16.9, 39.7] | 174 |

Blocked-rate vs usage-weighted locked fraction (bitwise): measured blocked vs rho_eff^m and nominal rho^m
- softmax 1x1 nominal rho in [0.3,0.4): blocked=0.5133, not_learned=0.5149, rho^m=0.3510, rho_eff=0.513
- softmax 1x1 nominal rho in [0.5,0.6): blocked=0.7343, not_learned=0.7343, rho^m=0.5412, rho_eff=0.734
- softmax 1x4 nominal rho in [0.3,0.4): blocked=0.0800, not_learned=0.0800, rho^m=0.0151, rho_eff=0.485
- softmax 1x4 nominal rho in [0.5,0.6): blocked=0.3028, not_learned=0.3028, rho^m=0.0934, rho_eff=0.718
- softmax 1x4 nominal rho in [0.7,0.8): blocked=0.6546, not_learned=0.6546, rho^m=0.3246, rho_eff=0.891
- softmax 1x4 nominal rho in [0.85,0.95): blocked=0.8579, not_learned=0.8579, rho^m=0.6025, rho_eff=0.962
- softmax 2x2 nominal rho in [0.3,0.4): blocked=0.0491, not_learned=0.0491, rho^m=0.0154, rho_eff=0.447
- softmax 2x2 nominal rho in [0.5,0.6): blocked=0.2121, not_learned=0.2121, rho^m=0.0929, rho_eff=0.661
- softmax 2x2 nominal rho in [0.7,0.8): blocked=0.5296, not_learned=0.5325, rho^m=0.3221, rho_eff=0.850
- softmax 2x2 nominal rho in [0.85,0.95): blocked=0.8414, not_learned=0.8420, rho^m=0.6641, rho_eff=0.958
- softmax 2x4 nominal rho in [0.3,0.4): blocked=0.0111, not_learned=0.0111, rho^m=0.0002, rho_eff=0.401
- softmax 2x4 nominal rho in [0.5,0.6): blocked=0.0378, not_learned=0.0378, rho^m=0.0085, rho_eff=0.655
- softmax 2x4 nominal rho in [0.7,0.8): blocked=0.2758, not_learned=0.2758, rho^m=0.1051, rho_eff=0.844
- softmax 2x4 nominal rho in [0.85,0.95): blocked=0.7068, not_learned=0.7091, rho^m=0.4773, rho_eff=0.956
- softmax 2x8 nominal rho in [0.3,0.4): blocked=0.0000, not_learned=0.0000, rho^m=0.0000, rho_eff=0.395
- softmax 2x8 nominal rho in [0.5,0.6): blocked=0.0000, not_learned=0.0000, rho^m=0.0001, rho_eff=0.612
- softmax 2x8 nominal rho in [0.7,0.8): blocked=0.0574, not_learned=0.0574, rho^m=0.0109, rho_eff=0.836
- softmax 2x8 nominal rho in [0.85,0.95): blocked=0.4520, not_learned=0.4580, rho^m=0.2245, rho_eff=0.952
- softmax 4x4 nominal rho in [0.3,0.4): blocked=0.0000, not_learned=0.0000, rho^m=0.0000, rho_eff=0.394
- softmax 4x4 nominal rho in [0.5,0.6): blocked=0.0000, not_learned=0.0000, rho^m=0.0001, rho_eff=0.607
- softmax 4x4 nominal rho in [0.7,0.8): blocked=0.0237, not_learned=0.0237, rho^m=0.0105, rho_eff=0.793
- softmax 4x4 nominal rho in [0.85,0.95): blocked=0.4091, not_learned=0.4106, rho^m=0.2219, rho_eff=0.942
- uniform 1x1 nominal rho in [0.3,0.4): blocked=0.5133, not_learned=0.5149, rho^m=0.3510, rho_eff=0.513
- uniform 1x1 nominal rho in [0.5,0.6): blocked=0.7343, not_learned=0.7343, rho^m=0.5412, rho_eff=0.734
- uniform 1x4 nominal rho in [0.3,0.4): blocked=0.0800, not_learned=0.0800, rho^m=0.0151, rho_eff=0.482
- uniform 1x4 nominal rho in [0.5,0.6): blocked=0.3028, not_learned=0.3028, rho^m=0.0934, rho_eff=0.714
- uniform 1x4 nominal rho in [0.7,0.8): blocked=0.6546, not_learned=0.6546, rho^m=0.3246, rho_eff=0.888
- uniform 1x4 nominal rho in [0.85,0.95): blocked=0.8579, not_learned=0.8579, rho^m=0.6025, rho_eff=0.960
- uniform 2x2 nominal rho in [0.3,0.4): blocked=0.0491, not_learned=0.0491, rho^m=0.0154, rho_eff=0.448
- uniform 2x2 nominal rho in [0.5,0.6): blocked=0.2121, not_learned=0.2121, rho^m=0.0929, rho_eff=0.657
- uniform 2x2 nominal rho in [0.7,0.8): blocked=0.5296, not_learned=0.5325, rho^m=0.3221, rho_eff=0.848
- uniform 2x2 nominal rho in [0.85,0.95): blocked=0.8414, not_learned=0.8420, rho^m=0.6641, rho_eff=0.957
- uniform 2x4 nominal rho in [0.3,0.4): blocked=0.0111, not_learned=0.0111, rho^m=0.0002, rho_eff=0.401
- uniform 2x4 nominal rho in [0.5,0.6): blocked=0.0378, not_learned=0.0378, rho^m=0.0085, rho_eff=0.648
- uniform 2x4 nominal rho in [0.7,0.8): blocked=0.2758, not_learned=0.2758, rho^m=0.1051, rho_eff=0.840
- uniform 2x4 nominal rho in [0.85,0.95): blocked=0.7068, not_learned=0.7091, rho^m=0.4773, rho_eff=0.954
- uniform 2x8 nominal rho in [0.3,0.4): blocked=0.0000, not_learned=0.0000, rho^m=0.0000, rho_eff=0.393
- uniform 2x8 nominal rho in [0.5,0.6): blocked=0.0000, not_learned=0.0000, rho^m=0.0001, rho_eff=0.608
- uniform 2x8 nominal rho in [0.7,0.8): blocked=0.0574, not_learned=0.0574, rho^m=0.0109, rho_eff=0.828
- uniform 2x8 nominal rho in [0.85,0.95): blocked=0.4527, not_learned=0.4580, rho^m=0.2245, rho_eff=0.948
- uniform 4x4 nominal rho in [0.3,0.4): blocked=0.0000, not_learned=0.0000, rho^m=0.0000, rho_eff=0.391
- uniform 4x4 nominal rho in [0.5,0.6): blocked=0.0000, not_learned=0.0000, rho^m=0.0001, rho_eff=0.600
- uniform 4x4 nominal rho in [0.7,0.8): blocked=0.0237, not_learned=0.0237, rho^m=0.0105, rho_eff=0.791
- uniform 4x4 nominal rho in [0.85,0.95): blocked=0.4091, not_learned=0.4106, rho^m=0.2219, rho_eff=0.941
<!-- END saturation -->

Reading E2:

* Prop. 2 is exact: "blocked" (the footprint is entirely locked) equals "not learned" in every bin. The one exception
  is the 1×1 case, where two facts of one task can collide on the same free slot.
* Prop. 3 (uniform, independent footprints) predicts the durable totals within about 20%. It *over*-predicts m=1 (usage
  is non-uniform: N_eff ≈ 0.51 N) and *under*-predicts m ≥ 8.
* The blocked rate is far above the naive ρ^m at the same nominal ρ (by 2–100×, largest at low load). The usage-weighted locked fraction
  ρ_eff is the right state variable, and slots within one footprint are positively correlated.
* Null-space buys +1–4% durable facts and loses bit-exactness.
* There are about 2^87 addressing patterns (2×4) against at most 0.39 N ≈ 1600 durable facts.
* Byte efficiency at the E1 operating point (ρ_seal = 0.5, dense float64 values): about 170 B per durable fact, or
  about 144 B with sparse rows. A plain hash map storing (64-bit hash(x), float64 y) needs 16 B per fact and has no
  blocking. At full single-bank saturation PSM stores 8/(D/N) ≈ 14–33 B of value memory per fact.

## 7. Generalisation, plasticity, transfer (E3)

Streams, all task-agnostic at test time with boundaries known (`BOUNDARIES`):

* comp: `compositional_nonlinear`, T=200 training tasks plus up to 20 held-out combinations, scored zero-shot.
* ci: `gaussian_class_incremental`, T=100, 200 classes, single head.
* mech: `mechanism_regression`, T=100 (reduced from 200 because of compute on the shared lane), 5 recurring
  mechanisms, one-hot context.

PSM hyper-parameters were chosen on seed 100 with short streams (`tune_general.py`, results/tune_*); evaluation seeds
are 0–2.

Baselines:

* `analytic_1k`: `clr.analytic.AnalyticLearner`, ReLU random features, d=1024, exact joint ridge.
* `mlp_m`: MLP plus reservoir replay, with persistent bytes (weights, Adam state and buffer) matched to *one* PSM bank.

PSM-bitwise grows beyond one bank; its final bytes are in the table. "Late plasticity" = just-trained score on the
last 20% of tasks relative to a fresh learner of the same kind. "FWT" = zero-shot score before training minus a fresh
learner's zero-shot score. A bytes-matched `analytic_m` (d chosen to match one PSM bank, capped at 1536) ran for ci
seed 0 only; the FLOPs-matched MLP was dropped for compute.

**The MLP baseline is untuned** (Adam, lr 1e-3, 4 steps per batch). On ci its just-trained accuracy is ≈ 0.01, which
is too weak to be informative there. On comp and mech it is a strong baseline even at 0.33 MB.

PSM protection settings in E3: protect at most 8 verified training inputs per task (comp/mech), or 4 (ci); seal at a
locked fraction of 0.5.

<!-- BEGIN general -->
### E3 generalisation / plasticity / transfer


**comp**

| learner | final mean score | final min | just-trained | forgetting mean / max | late plasticity vs fresh | FWT vs fresh zero-shot | held-out combos (zero-shot) | direct fresh on held-out | bytes (MB) | active FLOPs | protected probes bit-identical | certified test frac | routing own-mass | banks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| analytic_1k | 0.834 [0.832, 0.836] | 0.574 [0.438, 0.711] | 0.808 [0.805, 0.811] | 0.000 [-0.001, 0.001] / 0.021 [0.018, 0.024] | 1.051 [1.008, 1.094] | 0.902 [0.862, 0.942] | 0.814 [0.747, 0.881] | 0.791 [0.749, 0.832] | 8.40 [8.40, 8.40] | n/a | n/a | n/a | n/a | n/a |
| mlp_m | 0.818 [0.796, 0.840] | 0.518 [0.176, 0.860] | 0.691 [0.683, 0.698] | 0.014 [-0.012, 0.040] / 0.119 [-0.036, 0.273] | 6.788 [2.585, 10.990] | 0.824 [0.783, 0.865] | 0.810 [0.741, 0.880] | 0.120 [0.009, 0.231] | 0.32 [0.32, 0.32] | 25796 [25796, 25796] | n/a | n/a | n/a | n/a |
| psm_bitwise | 0.209 [0.170, 0.248] | -1.000 [-1.000, -1.000] | 0.318 [0.292, 0.343] | 0.177 [0.150, 0.203] / 1.208 [0.759, 1.657] | 0.821 [0.433, 1.210] | 0.394 [0.340, 0.449] | 0.089 [-0.537, 0.715] | 0.263 [0.193, 0.332] | 2.34 [2.34, 2.34] | 517888 [517888, 517888] | 1.0000 [1.0000, 1.0000] | 0.000 [0.000, 0.000] | 0.042 [0.041, 0.043] | 7.0 [7.0, 7.0] |
| psm_none | 0.431 [0.407, 0.454] | -0.891 [-1.361, -0.421] | 0.448 [0.431, 0.464] | 0.078 [0.067, 0.090] / 0.517 [0.403, 0.630] | 1.635 [1.390, 1.879] | 0.473 [0.439, 0.508] | 0.267 [-0.064, 0.599] | 0.263 [0.193, 0.332] | 0.33 [0.33, 0.33] | 73984 [73984, 73984] | n/a | 0.000 [0.000, 0.000] | 0.585 [0.577, 0.594] | 1.0 [1.0, 1.0] |

**ci**

| learner | final mean score | final min | just-trained | forgetting mean / max | late plasticity vs fresh | FWT vs fresh zero-shot | held-out combos (zero-shot) | direct fresh on held-out | bytes (MB) | active FLOPs | protected probes bit-identical | certified test frac | routing own-mass | banks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| analytic_1k | 0.988 [0.980, 0.997] | 0.897 [0.803, 0.991] | 0.995 [0.988, 1.001] | 0.008 [0.001, 0.014] / 0.073 [0.035, 0.111] | 0.989 [0.975, 1.003] | 0.000 [0.000, 0.000] | n/a | n/a | 10.03 [10.03, 10.03] | n/a | n/a | n/a | n/a | n/a |
| analytic_m | 0.986 (n=1) | 0.900 (n=1) | 0.995 (n=1) | 0.010 (n=1) / 0.060 (n=1) | 0.991 (n=1) | 0.000 (n=1) | n/a | n/a | 6.56 (n=1) | n/a | n/a | n/a | n/a | n/a |
| mlp_m | 0.300 [0.267, 0.332] | 0.000 [0.000, 0.000] | 0.009 [0.008, 0.011] | -0.010 [-0.078, 0.059] / 0.207 [-0.124, 0.537] | 0.000 [0.000, 0.000] | -0.005 [-0.008, -0.003] | n/a | n/a | 6.53 [6.53, 6.53] | 541200 [541200, 541200] | n/a | n/a | n/a | n/a |
| psm_bitwise | 0.328 [0.287, 0.369] | 0.087 [0.011, 0.163] | 0.858 [0.830, 0.885] | 0.535 [0.504, 0.565] / 0.857 [0.769, 0.944] | 0.741 [0.700, 0.782] | 0.000 [0.000, 0.000] | n/a | n/a | 26.29 [26.29, 26.29] | 149504 [149504, 149504] | 1.0000 [1.0000, 1.0000] | 0.000 [0.000, 0.000] | 0.121 [0.121, 0.122] | 4.0 [4.0, 4.0] |
| psm_bitwise+regiongate | 0.049 [0.048, 0.049] | 0.000 [0.000, 0.000] | 0.050 [0.050, 0.051] | 0.001 [0.001, 0.002] / 0.063 [0.012, 0.115] | 0.001 [-0.001, 0.004] | 0.000 [0.000, 0.000] | n/a | n/a | 105.14 [105.14, 105.14] | 598016 [598016, 598016] | 1.0000 [1.0000, 1.0000] | 0.996 [0.995, 0.998] | 0.034 [0.032, 0.036] | 16.0 [16.0, 16.0] |
| psm_none | 0.392 [0.385, 0.399] | 0.003 [-0.011, 0.018] | 0.981 [0.973, 0.988] | 0.595 [0.581, 0.609] / 0.993 [0.979, 1.008] | 0.981 [0.977, 0.985] | 0.000 [0.000, 0.000] | n/a | n/a | 6.57 [6.57, 6.57] | 37376 [37376, 37376] | n/a | 0.000 [0.000, 0.000] | 0.743 [0.738, 0.747] | 1.0 [1.0, 1.0] |

**mech**

| learner | final mean score | final min | just-trained | forgetting mean / max | late plasticity vs fresh | FWT vs fresh zero-shot | held-out combos (zero-shot) | direct fresh on held-out | bytes (MB) | active FLOPs | protected probes bit-identical | certified test frac | routing own-mass | banks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| analytic_1k | 0.857 [0.838, 0.875] | 0.784 [0.725, 0.842] | 0.806 [0.790, 0.822] | -0.000 [-0.003, 0.003] / 0.145 [-0.001, 0.292] | 0.876 [0.851, 0.901] | 0.744 [0.726, 0.762] | n/a | n/a | 8.40 [8.40, 8.40] | n/a | n/a | n/a | n/a | n/a |
| mlp_m | 0.954 [0.949, 0.959] | 0.932 [0.920, 0.943] | 0.654 [0.600, 0.707] | -0.006 [-0.009, -0.002] / 0.014 [0.001, 0.026] | 6.764 [6.290, 7.237] | 0.614 [0.581, 0.647] | n/a | n/a | 0.33 [0.33, 0.33] | 26836 [26836, 26836] | n/a | n/a | n/a | n/a |
| psm_bitwise | 0.174 [0.059, 0.290] | -0.143 [-0.521, 0.235] | 0.174 [0.102, 0.246] | 0.095 [0.047, 0.143] / 0.360 [0.179, 0.541] | 2.981 [2.562, 3.401] | 0.148 [0.073, 0.223] | n/a | n/a | 1.33 [1.33, 1.33] | 306176 [306176, 306176] | 1.0000 [1.0000, 1.0000] | 0.000 [0.000, 0.000] | 0.047 [0.047, 0.048] | 4.0 [4.0, 4.0] |
| psm_none | 0.227 [0.157, 0.297] | -0.032 [-0.371, 0.307] | 0.215 [0.156, 0.275] | 0.095 [0.043, 0.146] / 0.387 [0.200, 0.573] | 3.410 [2.983, 3.837] | 0.171 [0.107, 0.236] | n/a | n/a | 0.33 [0.33, 0.33] | 76544 [76544, 76544] | n/a | 0.000 [0.000, 0.000] | 0.350 [0.346, 0.355] | 1.0 [1.0, 1.0] |
<!-- END general -->

Reading E3:

* **What fails, and how much.** PSM is far below the analytic learner on every generalisation stream, and below the
  MLP on comp and mech. Its protected probes
  are 100% bit-identical, yet its test scores decay (forgetting > 0): protection covers footprints, not regions.
  Certified test fraction is 0, and the read mass on the task's own slots ("routing own-mass") is 4–12% for
  PSM-bitwise against 35–74% for PSM-none.
* **Why it fails.** Growth makes every unprotected old input also read the new banks. That is interference through
  growth, unless the gate closes for it.
* **What protection costs.** Compared with PSM-none it lowers late plasticity and final scores on comp/ci. It is not
  the main reason PSM loses, though: unprotected PSM also loses badly, because random addressing does not generalise.

**Region-gate ablation** (`psm_bitwise+regiongate`, `gate="sigwm"`). A sealed bank also closes the next gate for
inputs whose read mass lies ≥ 50% on written slots, and banks are sealed every 5 tasks.
* It freezes most inputs: high certified fraction, forgetting ≈ 0.
* It also kills plasticity: just-trained accuracy collapses. The same happened on the tuning seed
  (`results/tune_region_ci_T25_seed100.jsonl`: just-trained accuracy 0.20–0.35).
* With random addressing, "written" regions cover the whole input space after a few tasks, so occupancy cannot be
  used as a router.

## 8. Growth vs novelty (E6)

Recurring stream: 50 base fact-sets × 10 facts, presented for 1000 tasks. Each presentation draws a fresh input
jitter (σ = 0.05). Novel information is 500 facts; experience is 10^4 samples.

<!-- BEGIN growth -->
### E6 growth vs novelty (recurring jittered facts: 50 base sets x 10 facts, T=1000)

| policy | sigma | locked slots after 1 pass (50 tasks) | locked after 1000 tasks | ratio (20x more experience) | written slots | used MB | protected probes | protected ratio (1000 vs 50 tasks) | bit-identical | final mean R^2 | banks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.05 | 0 [0, 0] | 0 [0, 0] | 0.00 [0.00, 0.00] | 4912 [4879, 4944] | 0.15 [0.15, 0.15] | 0 [0, 0] | 0.0 [0.0, 0.0] | n/a | 0.990 [0.987, 0.992] | 1.0 [1.0, 1.0] |
| novel_verified | 0.05 | 3095 [2991, 3199] | 4206 [4106, 4307] | 1.36 [1.32, 1.40] | 4912 [4879, 4944] | 0.16 [0.16, 0.16] | 1192 [1143, 1241] | 2.6 [2.5, 2.7] | 1.0000 [1.0000, 1.0000] | 0.976 [0.957, 0.995] | 1.0 [1.0, 1.0] |
| verified | 0.05 | 3370 [3354, 3386] | 4912 [4879, 4944] | 1.46 [1.44, 1.47] | 4912 [4879, 4944] | 0.18 [0.17, 0.18] | 8360 [7953, 8767] | 16.7 [15.9, 17.5] | 1.0000 [1.0000, 1.0000] | 0.981 [0.967, 0.994] | 1.0 [1.0, 1.0] |
<!-- END growth -->

* **Slots.** Locked slots grow strongly sublinearly in experience: ×1.36 [1.32, 1.40] under novelty gating and ×1.46
  under `verified`, for 20× more experience. Written slots end at ≈ 4.9k under every policy. The residual growth comes
  from jitter crossing top-k boundaries. So on recurring inputs, slot growth does track novelty.
* **Protection metadata.** Protected probes, each carrying an 8 B signature, grow ×16.7 under `verified` (linear in
  experience) and ×2.6 under novelty gating (1.2k vs 8.4k probes).
* **Cost.** Retention is unaffected (100% bit-identical); final mean R² is 0.98 (novelty-gated) vs 0.99 for
  unprotected PSM.
* **Contrast with novel streams.** On random facts (E1), slots and banks grow linearly, as they must.
* **Contrast with generalisation streams.** On comp and mech, banks keep growing because every task's probes lock
  fresh slots, and PSM cannot compress the shared mechanism (§7).

## 9. Resources (final state; dense float64 storage unless "used")

* Persistent bytes are in the E1/E3 tables: dense, and "used" (only written rows, plus bitmaps, signatures and
  constraints).
* Active compute per query for one PSM bank = query map `2·d_in·H·d_k` + sub-key scoring `2·H·2·n·(d_k/2)` + value read
  `2·k·H·out` FLOPs, plus `H·2·n·log2 n` sort comparisons. This is about 8.2×10^4 FLOPs for the E1 configuration
  (2 banks), against 1.4×10^5 for the bytes-matched MLP.
* Active parameters per query are the address-map parameters plus `k·H·out` values. For E1 that is 41k of 172k total:
  the "active ≪ total" property holds for values only.
* Training cost per write: one ridge solve of size (batch) on ≤ batch·k·H columns.
* Learner state never contains raw inputs, except the current-task buffer, which is discarded at consolidation. The
  evaluator's probe files (tracker) are outside the learner.
* Compute used here: CPU only, 2 threads per process on a shared lane.

## 10. Twelve nines: what can and cannot be claimed

**Failure** = any bit difference between a protected probe's current output and its recorded output, under OC1–OC5 (§2).

* **Architectural claim** `[THM-ours]`: under OC1–OC5 the failure probability of a protected computation is exactly
  0 (Theorem 1). This is the only basis on which "12 nines" (or any number of nines) can be stated for PSM.
* **Empirical claim** `[EMP-ours]`: zero failures in all bitwise probe re-evaluations (the table in §5). The exact
  one-sided 95% upper bound on the per-evaluation failure rate is 1 − 0.05^{1/n} ≈ 3/n. With n ≈ 9.0×10^5 that is
  ≈ 3.4×10^-6: nowhere near 10^-12. Testing 12 nines empirically would need about 3×10^12 *independent* trials. Repeated
  evaluations of a deterministic program are not independent trials anyway: they test the implementation, not a
  probability.
* **Residual risks live entirely in the operating conditions:**
  * code or library changes (OC1/OC2): mitigated by refusing loads on an address-map hash mismatch and by
    version-pinning the read path;
  * cross-CPU `exp` differences: not tested; `weights="uniform"` removes them;
  * silent memory or disk corruption (OC5): *detected*, not prevented, by the locked-state digest, which caught 6/6
    1-ulp tampers where probe checks caught about 3/6. Detection plus a versioned snapshot turns corruption into an
    availability problem rather than a silent retention failure.
* **Unregistered inputs:** no nines at all. The test points of protected tasks drift (E3 forgetting), unless the
  per-query certificate (Corollary 1) holds for them, and with random addressing it essentially never does.

## 11. Falsifiable predictions and their status

| # | prediction (made before the corresponding run) | test | status |
|---|---|---|---|
| P1 | PSM-bitwise: 0 bit failures for protected probes under any update sequence, across processes and batchings | E1–E6, E4 | not falsified (0 failures, §5) |
| P2 | Training query/keys changes top-k sets of old probes; freezing their value rows does not restore outputs | E5-A | confirmed |
| P3 | BLAS GEMM read paths make outputs batch-composition dependent; the sequential kernel does not | E5-C | confirmed |
| P4 | AdamW(wd>0) changes all N value rows per step; Adam(wd=0) rows outside the footprint; SGD only footprint rows | E5-B | confirmed |
| P5 | Null-space value projection keeps protected outputs within ~1e-12 but not bitwise | E2, E5-A, E1 | confirmed |
| P6 | A new fact is learnable iff its footprint has ≥ 1 unlocked slot (blocked = not learned) | E2 | confirmed (except intra-batch collisions at k·H = 1) |
| P7 | Durable facts per bank ≈ (1/m)∫(1−(1−e^{-u})^m)du · N within ±25% | E2 | confirmed within ~20% |
| P8 | Growth (seal + signature-gated bank) restores late-stream plasticity; the mask gate causes a coverage trap | E1 | confirmed (last-10% recall ≈ 1.0 with sig gate vs 0.93 with mask gate) |
| P9 | PSM (random addressing) generalises worse than analytic random features on comp/mech held-out data | E3 | confirmed (§7) |
| P10 | Bitwise protection of a few probes per task does NOT preserve task test scores (no region protection) | E3 ci/comp | confirmed: protected probes 100% bit-identical while test accuracy decays |
| P11 | On recurring jittered facts, written/locked slots grow sublinearly in experience; novelty gating makes protection metadata sublinear | E6 | confirmed (§8) |
| P12 | Occupancy-based (written-mass) region gates give region retention without killing plasticity | E3 ablation | **falsified**: retention ≈ 1, plasticity collapses |

## 12. Failure analysis (what breaks, and when)

1. **Addressing drift.** Any change to the query path, keys, normalisation or post-memory projection (C1, C5)
   invalidates retention, and this is not repairable by freezing values (C1b). Learned address maps are admissible
   only as new frozen versions attached to new banks.
2. **Numerical path.** BLAS GEMM, FMA contraction, thread-count-dependent reductions, non-deterministic top-k (for
   example GPU `topk` with ties, or `argpartition`) and cross-CPU transcendental functions each break bitwise identity
   (C2). The read path must be a specified, row-local program.
3. **Optimizer coupling** (C3). Momentum, Adam moments and decoupled weight decay all write outside the footprint.
4. **Saturation.**
   * The blocked rate rises with ρ_eff, much earlier than ρ^m.
   * Small free-slot weights cause value inflation (max |V| up to 10^2–10^4).
   * Durable capacity per bank is (H_m/m)·N, so large footprints (k·H = 32–64), which are needed for smooth
     interpolation, cut protected capacity by 10–30× relative to k·H = 1.
5. **Coverage trap** (mask gate). Fixed by the signature gate, which has no false negatives.
6. **Protection ≠ generalisation.**
   * A probe protects one footprint, not a region. Test inputs read many unlocked slots and drift (E3).
   * Locking whole regions (via footprints of dense probes, or occupancy gates) freezes most of the space and kills
     plasticity (P12).
   * This is a structural conflict: generalisation in a slot memory *is* slot sharing, and protection *is* the
     prohibition of changing shared slots.
7. **Growth tracks experience on non-recurring inputs.** Every protected item consumes at least one slot (Corollary,
   §3). Sublinear growth requires inputs to recur in address space (E6) or the memory to generalise, and random
   addressing does not generalise.
8. **Byte efficiency.** For exact retention of memorised items, a plain hash map is about 10× more compact and never
   blocks. The parametric slot memory earns its keep only if its interpolation is useful, and §7 says it mostly is not
   with random addressing.
9. **Correctness.** Protection freezes the verified output. Revising a wrong-but-protected item requires an explicit,
   audited version change (§4.4); it cannot happen silently.

## 13. Reproduction

All commands run from `proposals/H2/proto/` with `OMP_NUM_THREADS=2 taskset -c 48-55,96-103
/workspace/venvs/clr/bin/python`. Results go to `proto/results/`, and `python analyze.py` regenerates every table
(`python fill_tables.py` writes them into this file).

* E5 (counterexamples): `exp_drift.py --part {A,B,C,D} --seed {0,1,2}` (A: `--tasks 300`).
* E1:
  * `run_facts_queue.sh small` (10^4 facts; PSM bitwise+grow, mask-gate ablation, null-space, none, analytic, MLP+replay).
  * `run_facts_large.sh large` (10^5 facts, N = 2^20 slots per bank).
* E2: `exp_saturation.py --seed {0,1,2}` and `--weights uniform --modes bitwise`.
* E3:
  * comp/mech: `run_general_par.sh SEED comp:psm_bitwise comp:psm_none comp:analytic_1k comp:mlp_m mech:...`.
  * ci: `run_general_queue.sh ci "psm_bitwise psm_none analytic_1k mlp_m"`, then `REGION=1 run_general_queue.sh ci ""`.
  * Each item is one `exp_general.py --stream S --learner L --seed s` call.
  * Hyper-parameter probes: `tune_general.py`, `run_tune.sh` and `tune_region.py` (seed 100).
* E4: `exp_persist.py --seed {0,1,2}`, which spawns the verifier processes itself.
* E6: `run_growth_queue.sh`.
* Reference code inspected: https://github.com/facebookresearch/memory @ `7f85280cee4a4696f5e0444d5657dc09282408ff`
  (shallow clone, deleted after reading).

## 14. Sources actually checked

* Lample, Sablayrolles, Ranzato, Denoyer, Jégou. *Large Memory Layers with Product Keys.* NeurIPS 2019,
  arXiv:1907.05242. `[PR]` Fetched: title, authors, venue. The exact-product-key top-k construction was verified in
  the code, not the paper text.
* Berges, Oğuz, Haziza, Yih, Zettlemoyer, Ghosh. *Memory Layers at Scale.* arXiv:2412.09764 (2024). `[PP]` The arXiv
  page lists no venue. The directive's "ICML 2025" could **not be verified** from the fetched page.
* Lin, Zettlemoyer, Ghosh, Yih, Markosyan, Berges, Oğuz. *Continual Learning via Sparse Memory Finetuning.*
  arXiv:2510.15103 (2025). `[PP]` Checked in the HTML version:
  * it trains only the values of the top-t memory slots, ranked by TF-IDF against background batches
    (t = 500 / 10000);
  * it uses SGD for the sparse method because of the quoted AdamW/sparsity interaction;
  * abstract: NaturalQuestions F1 drop of 89% for full finetuning, 71% for LoRA and 11% for sparse memory finetuning
    `[EMP-src]`.
* `[CODE]` facebookresearch/memory @ 7f85280: `lingua/product_key/memory.py:126-128` (keys), `:168-175` (QueryMLP),
  `:261-328` (forward, softmax re-scoring, swilu projection at :304), `:330-380` (product-key top-k), `:245-257`
  (per-parameter fixed learning rate on values); `lingua/optim.py:18` (weight_decay 0.1) and `:101-120` (AdamW param
  groups by fixed_lr, weight decay applied to all groups).
* Not fetched, hence not cited as fact: Kanerva's Sparse Distributed Memory, OWM, GPM, the Ideal Continual Learner.
  The null-space mode is "OWM/GPM-style" by construction only; no claim is made about those papers' results.

## 15. Open questions / not done

* Global (multi-hop) null-space compensation, which could reach the N-facts-per-bank rank bound at tolerance-exactness.
  Not built.
* Learned address maps as new frozen versions (for example query maps trained on the stream so far and attached to the
  next bank). This is the obvious route to better generalisation, and it is untested here. Theorem 1 already covers it,
  provided the learned map is frozen once its bank exists.
* A hybrid of a PSM exception layer with an evolving generalising backbone cannot be bitwise for protected items unless
  their read path excludes the evolving part, i.e. a per-item version binding. That binding is equivalent to an
  episodic index, so its "parametric" status is debatable.
* Cross-hardware bit identity (other CPU dispatch targets, GPUs) was not tested.
* The 10^5-fact runs used one seed for the baselines (compute); PSM used three.
* E3 gaps:
  * the bytes-matched analytic learner ran for ci seed 0 only;
  * the FLOPs-matched MLP was dropped;
  * the MLP+replay baseline was not tuned and is uninformative on ci;
  * mech used T = 100;
  * PSM hyper-parameters come from a small grid on one tuning seed (results/tune_*); a larger search could narrow, but
    is unlikely to close, the gap to analytic: unprotected PSM-none is also far behind.
* The region-gate result and the tuning-grid conclusions about coarse addressing (n_sub = 16 saturates immediately)
  use the tuning seed; the region gate was then re-run on seeds 0–2 for ci.

## 16. Proposed kb entries (for the coordinator to merge; this team writes only in proposals/H2/)

Claims (`kb/claims.md` format):

- [C-H2-1] A product-key slot memory gives bit-identical outputs for protected probes BY CONSTRUCTION when its update
  operator set is:
  - frozen, versioned address maps;
  - value-only writes, masked off locked footprints;
  - growth by sealed banks behind gates computed from frozen state (64-bit footprint signatures);
  - a row-local, batch-invariant read kernel (no BLAS, no FMA).

  Conditions: OC1–OC5 — [THM-ours] proposals/H2/PROPOSAL.md §2 (Theorem 1); [EMP-ours] 0 bit failures over all probe
  re-evaluations, proto/analyze.py nines
- [C-H2-2] Training the query map and keys of a product-key memory re-routes ~99.5% of old probes: the top-k set
  changed, 7.8 of 8 slots on average after 300 tasks. Freezing the protected probes' value rows does not prevent it
  (final R² ≈ −0.45 on random facts) — [EMP-ours] proto/exp_drift.py --part A
- [C-H2-3] OpenBLAS GEMM (numpy 2.5.4, scipy-openblas 0.3.34) is not batch-invariant: a query at batch size 1 differs
  in bits from the same row inside a batch of 4000 for 100% of rows. A sequential multiply-add kernel removes this —
  [EMP-ours] proto/exp_drift.py --part C
- [C-H2-4] With value-only training, AdamW with wd=0.1 (as in facebookresearch/memory lingua/optim.py@7f85280) changes
  every one of N=16384 value rows per step, for a footprint of ≤ 80 rows. Adam with wd=0 still changes ~670 rows per
  step outside the footprint; SGD changes none — [EMP-ours] proto/exp_drift.py --part B; [CODE]
- [C-H2-5] Null-space-projected slot-value updates keep protected outputs within ~1e-13 to 1e-10, but bit-identical
  for only ~0.1–90% of probes, depending on load. They give only +1–4% more durable facts than write-masking at the same footprint —
  [EMP-ours] proto/exp_saturation.py, exp_facts.py
- [C-H2-6] In a bitwise-protected slot bank a new fact is learnable iff its footprint has ≥ 1 unlocked slot (blocked ==
  not-learned). Durable facts per bank ≈ (H_m/m)·N; the ~2^87 addressing patterns are irrelevant to durable capacity —
  [THM-ours] §3; [EMP-ours] proto/exp_saturation.py
- [C-H2-7] Protection and generalisation conflict structurally in slot memories. With random addressing, PSM loses to
  AnalyticLearner(relu 1024) on compositional held-out combinations and on class-incremental Gaussian, while its
  protected probes stay 100% bit-identical. Occupancy-based region gates restore retention but kill plasticity —
  [EMP-ours] proto/exp_general.py, tune_region.py
- [C-H2-8] On recurring jittered facts, written and locked slots grow ×1.36–1.46 for 20× more experience.
  Novelty-gated protection keeps protected-probe metadata at ~1.2k probes instead of ~8.4k — [EMP-ours]
  proto/exp_growth.py
- [C-H2-9] Output-probe audits are weaker than state audits. A 1-ulp change of one locked value went undetected by
  bitwise probe re-evaluation in ~half of the cases, but a sha256 digest of the locked state always detected it —
  [EMP-ours] proto/exp_persist.py

Open questions:

- [Q-H2-1] Can a learned address map, frozen as a NEW versioned bank, close the generalisation gap to analytic random
  features without re-routing protected items?
- [Q-H2-2] What capacity does GLOBAL (multi-hop, compensating) null-space slot learning reach, and at what
  constraint-storage cost?
- [Q-H2-3] Can bitwise identity of a read path hold across CPU dispatch targets and GPUs, or must exact retention
  always be scoped to a pinned numerical platform?

Disagreements:

- [D-H2-1] "Sparse value-only updates of a memory layer give low forgetting" (Lin et al. 2025 [PP]) vs H2: without
  write masking, sparse value-only updates still forget once footprints overlap (value-only SGD final R² ≈ 0.6; exact
  sparse writes ≈ 0.75 on random facts) — status: different regimes (pretrained LM with TF-IDF slot selection vs
  synthetic streams); open.
- [D-H2-2] "More latent or addressing patterns ⇒ more durable memory" vs the H2 Corollary: durable bit-protected
  capacity is bounded by exclusively owned slots, and only generalisation can exceed it — status: needs independent
  review.
