# High-dimensional, superposed and sparse neural memory: the quantitative literature

Literature team E (LIT-E), 2026-12-08. This answers the literature side of Part 3 of DIRECTIVE.md ("High-dimensional interference-free neural knowledge") and the capacity questions of Part 4. The ICL citation graph is covered in `lit/ICL_citations.md`. The per-paper records (73, all fetched) are in `kb/papers_E.jsonl`. The `facebookresearch/memory` code audit is in `kb/repos_E.jsonl`.

**Tags** are those of the lab README. In addition, **heuristic** marks a back-of-envelope argument made in a source, and **[HYP-arith]** marks arithmetic I did on a source formula (not a new result). Symbols:

- d or N is the dimension of a vector or the number of neurons;
- P is the number of parameters;
- s (or k) is the number of items simultaneously superposed or active;
- m (or D) is the vocabulary or dictionary size;
- ε is the per-item retrieval error;
- δ is the failure probability.

---

## 0. The central distinction the directive asks for

The literature supports a sharp separation between three different "capacities". They differ by orders of magnitude and should never be conflated in CAM's claims:

| quantity | what is counted | scaling | status |
|---|---|---|---|
| **(A) representable / distinguishable states** | number of ε-near-orthogonal directions, attractors or energy minima that *exist* in d dimensions | **exp(Θ(ε² d))** | [THM-src] JL and its optimality; Hopfield minima count |
| **(B) simultaneously superposed, retrievable items** | number s of items that can be bundled in *one* d-dim activation vector and read back at error ε | **s ≈ d / (4 ln(m/2ε))** on average; **s ≈ √(d / ln m)** for worst-case exactness | [THM-src] VSA/HDC, compressed sensing |
| **(C) durably stored information in parameters** | bits about the data or task that the weights retain and that can be retrieved | **≤ b bits per b-bit parameter**. Theory: ≈ 2 bits per real weight (perceptron/Gardner). Empirically 2–5 bits/param across architectures | [THM-src] + [EMP-src] |

**Representable states are exponential; durable, accurately retrievable information is at most linear in parameter bits.**

- Item counts per dimension can be raised by sparsity, higher-order interactions or explicit pattern storage.
- Bits per parameter cannot be raised by any of these.

Every "exponential capacity" result in the associative-memory literature either counts (A), or stores all patterns explicitly so that parameters grow with items (Sections 2.1, 2.3).

---

## 1. Count of representable states (A): exponential in d

- **Johnson–Lindenstrauss, upper side [THM-src].** Dasgupta & Gupta 2003, Thm 2.1: n points embed into k dimensions with (1±ε) distortion whenever k ≥ 4(ε²/2 − ε³/3)⁻¹ ln n.
  - Inverted, there are configurations of **n = exp(k(ε²/2 − ε³/3)/4)** points that random projection maps near-isometrically. In particular there are exponentially many ε-near-orthogonal directions.
  - Worked numbers from that sufficient condition [HYP-arith]:
    - k = 4096, ε = 0.3: n ≈ 10¹⁶;
    - k = 16384, ε = 0.3: n ≈ 10⁶⁴;
    - k = 65536, ε = 0.1: n ≈ 10³³.
- **JL is tight for any map [THM-src].** Larsen & Nelson (FOCS 2017): some n-point sets need m = Ω(ε⁻² lg n) for any embedding, linear or not. So exp(Θ(ε² d)) is the right order for distance-preserving codes.
- **Hopfield minima [THM-src as cited].** Ramsauer et al. (ICLR 2021), background section: "In contrast to the storage capacity, the number of energy minima (spurious states, stable states) of Hopfield networks is exponential in d." The *storage* capacity of the same network is about 0.138d.
- **Representation vs computation [THM-src].** Adler & Shavit (2024/2026 workshop) point to an "exponential gap between the capacity for passive representation and active computation in superposition":
  - n neurons can *represent* 2^{O(n)} sparse features (JL/Bloom-filter style);
  - they can *compute* only O(n²/log n) features, since computing m′ features needs Ω(m′ log m′) bits of parameters.
- **Toy models [heuristic].** Elhage et al. (2022) say "exp(n) many almost orthogonal vectors" (pointer to JL). Their own appendix theorem gives a *linear* bound for exact recovery (Section 2.2).

**Consequence for CAM.** Latent spaces of 4,096–65,536+ dimensions (Part 3 Q3) give astronomically many addressable directions or slots. That is an *addressing* resource, not a storage resource.

---

## 2. Items retrievable from a superposition (B), and interference vs overlap

### 2.1 The interference law (linear readout of a superposition)

If items x_j are stored as Σ_j x_j w_j and item i is read by ⟨w_i, ·⟩, the readout is:

  x̂_i = ‖w_i‖² x_i + Σ_{j≠i} (w_i·w_j) x_j, with crosstalk variance Var = Σ_{j≠i} (w_i·w_j)² E[x_j²].

- **Random unit codes [THM-src].** Liu, Liu & Gore (NeurIPS 2025) give the squared overlap distribution as Beta(1/2, (d−1)/2), with mean 1/d. So with s active items the noise-to-signal variance ratio is ≈ (s−1)/d.
- **The same law for superposed whole models [THM-src / heuristic].** Cheung et al. (NeurIPS 2019):
  - Prop. 1: zero-mean interference;
  - Prop. 2: variance ≈ 1/M per key (exact for Haar rotations);
  - aggregate (heuristic): "ε ∝ ((K−1)/M)|⟨w,x⟩|²". K models superposed in M-dimensional keyed weights interfere with relative standard deviation ≈ √((K−1)/M).
- **Welch-type floor [THM-src as cited].** Liu et al. Eq. 5: for ν ≫ m vectors in R^m, the maximum overlap satisfies max|w_i·w_j| ≥ √((ν−m)/(m(ν−1))) ≈ 1/√m. Equiangular tight frames exist only for ν ≤ m(m+1)/2.
- **Measured in real models [EMP-src].** LLM output-layer rows have a mean squared overlap ≈ 1/m. Loss scales as m^(−0.91±0.04) (Liu et al.).
- **Nonlinear toy model [heuristic/analytic in source].** Elhage et al.:
  - loss = Σ_i I_i(1−‖W_i‖²)² ("feature benefit") + Σ_{i≠j} I_j(W_j·W_i)² ("interference"), each interference term weighted by the probability that features co-activate;
  - with a ReLU and 1-sparse inputs, "negative interference … is free". Thresholding removes small crosstalk.
- **Conserved capacity budget [THM-src in model].** Scherlis et al. (2022): C_i = (W_i·W_i)² / Σ_j (W_i·W_j)², with 1 ≤ Σ_i C_i ≤ D. Raising one item's capacity takes capacity from others.

### 2.2 How many items fit at error ε

| setting | formula | source / tag |
|---|---|---|
| Bundled sequence/set of M symbols (alphabet D) in N-dim ±1 code, average case | s² = N/M = 4[ln(D−1) − ln(2ε)] (Eq. 24), so **N ≈ 4M ln((D−1)/2ε)**; tighter Eq. 25 with β = 1.08 | Frady, Kleyko & Sommer 2018 [THM-src approx., matches simulation] |
| Information per dimension | → 1/(4 ln 2) = 0.36 bits/neuron (0.39 with Eq. 25). Full theory ≈ 0.4 (D = 27) and > 0.5 bits/neuron for large D. **1 bit/neuron without superposition** (M = 1). M = 2 gives ≈ 0.5, large M ≈ 0.2 (N = 100) | Frady et al. [THM-src/EMP-src] |
| Membership in a sign-bundle (MAP-B) of n atoms out of d | m = O(n log(d/δ)) | Clarkson, Ubaru & Yang 2023, Thm 16 [THM-src] |
| Exact rounded inner products for M set pairs | m = O(N log(M/δ)) | Clarkson et al. Thm 6 [THM-src] |
| **Worst-case exact decoding of every set of size ≤ s** | 1/(2s)-incoherence suffices (Thm 2); random codes are μ-incoherent with d = O((2/μ²) ln(m/δ)), so **d = O(s² ln m)** | Thomas, Dasgupta & Rosing 2021 [THM-src] |
| Typical (fixed random) set of size s | subset incoherence: **d = O(s ln m)** | Thomas et al. Thm 7 [THM-src] |
| k-sparse codes over N atoms, stable recovery (RIP) | **k ≤ c₁ n / log(N/k)**, i.e. n = O(k log(N/k)) measurements | Baraniuk et al. 2008, Thm 5.2 [THM-src] |
| Toy-model exact recovery with RIP | m = Ω(k log(n/k)), so features ∝ "linear in m but modulated by the sparsity" | Elhage et al. 2022, App. Thm 1 [THM-src] |
| Sparse corruption | exact recovery by l1 decoding if ≤ ρ·m coordinates are corrupted | Candès & Tao 2005 [THM-src] |
| Memory of a stream held in an N-dim state | total Fisher memory ≤ N (= 1 for normal networks); ≤ √N with saturating units | Ganguli, Huh & Sompolinsky 2008 [THM-src] |

**Worked numbers [HYP-arith on Frady Eq. 24].** The required N/M (dimensions per stored symbol) is:

| alphabet D | ε = 10⁻² | ε = 10⁻⁶ | ε = 10⁻¹² |
|---|---|---|---|
| 10³ | 43 | 80 | 135 |
| 10⁶ | 71 | 108 | 163 |

- Going from 99% to twelve nines (99.9999999999%) per item costs only about 2.3× more dimensions under **random** crosstalk, because ε enters as ln(1/ε).
- Under **worst-case** (adversarial or structured) content the cost is quadratic in s (Thomas et al.).
- Under **zero-crosstalk** (deterministic) requirements items must be orthogonal, so **s ≤ d**.

### 2.3 Items stored in parameters (associative matrices)

| model | items stored | bits per parameter | source / tag |
|---|---|---|---|
| Linear threshold readout with d weights | separates any labelling of ~2d generic points. C(N,d) = 2Σ_{k<d} C(N−1,k) | ≈ 2 bits per weight | Cover 1965, Thm 1 [THM-src] |
| Perceptron, optimal couplings (Gardner volume) | α_c = p/N = 2 (κ = 0, unbiased). Grows with pattern bias/correlation. Sparse coding level p: α_c ~ (p\|ln p\|)⁻¹ | still O(1) bits per coupling, because each sparse pattern carries ~N p log(1/p) bits | Gardner 1988; Tsodyks & Feigel'man 1988 [THM-src, replica] |
| Hebbian Hopfield, small errors | α_c ≳ 0.14 (0.138) | ≈ 0.14 N² bits over ~N²/2 couplings | Amit, Gutfreund & Sompolinsky 1985 [THM-src, replica] |
| Hebbian Hopfield, exact recall | M = C N/log N; C < 1/2 for one pattern, C < 1/4 for all | → 0 | McEliece et al. 1987, as restated by Demircigil et al. [THM-src] |
| Dense associative memory F(x) = xⁿ | αₙ N^{n−1} (small errors); N^{n−1}/(2(2n−3)!! ln N) (exact) | the N^{n−1} patterns are stored explicitly (or in an Nⁿ tensor), so O(1) bits per stored entry | Krotov & Hopfield 2016 [SNR estimate]; Demircigil et al. 2017 [THM-src rigorous] |
| Exponential DAM / modern Hopfield | exp(αN) patterns, α < I(1−2ρ)/2 (cue noise ρN); N ≥ √p c^{(d−1)/4} | patterns are stored explicitly (memory grows per item) | Demircigil et al.; Ramsauer et al. Thm 3 [THM-src] |
| Kanerva SDM (r hard locations) | m = (E[I*]²/z² − E[I*]) / (E[I≠] + E[I≠]²) + 1, with E[I*] = pr, E[I≠] = p²r. LIT-E simplification: **m ~ r/z²**, linear in hard locations | O(1) per hard-location bit | Bricken & Pehlevan 2021, Eq. 26 [THM-src, random patterns] |
| SDM vs Hopfield vs higher-order | "The stored information is proportional to the number of connections, and … this proportionality constant is the same for the SDM, the Hopfield model, and higher-order models." | same constant | Keeler 1988 [THM-src, abstract] |

### 2.4 Bits per parameter, measured and proven (C)

**Empirical [EMP-src]:**

- **RNN architectures:** ~5 bits/param (range 3–6), linear in P over orders of magnitude (Collins, Sohl-Dickstein & Sussillo, ICLR 2017).
- **GPT-2 facts:** 2 bits/param at 1000 exposures and 1 bit/param at 100 exposures (Allen-Zhu & Li 2024/ICLR 2025).
  - Quantization: int8 keeps 2 bits/param; int4 drops to 0.7.
  - MoE with 32 experts loses only 1.3× capacity while using 8.8% of parameters per token.
  - A 1:7 useful:junk mix cuts useful capacity about 20×.
- **GPT-style models:** ~3.6 bits/param; they memorize until capacity is full, then "grokking" begins (Morris et al. 2025).

**Theory [THM-src]:**

- **Memorization by parameter count.** Memorizing N points needs only Õ(√N) parameters, but only with weights of large bit complexity, so total *bits* remain Θ̃(N) (Vardi, Yehudai & Shamir, ICLR 2022).
- **Computation in superposition.** Computing m′ boolean features needs Ω(m′ log m′) parameter bits (Adler & Shavit).
- **Usable capacity ~d².** "around Õ(d²) (… the information-theoretic limit)" (Hänni et al. 2024, App. B) [heuristic]. Liu et al. find about m²/2 well-represented ETF-like vectors [EMP-src].

Taken together: the durable, retrievable knowledge of any parametric memory is **≈ c·P bits with c ≈ 1–5**. It degrades with low exposure, noisy streams and low precision.

### 2.5 Continual (palimpsest) storage with bounded parameters

- **Plain online learning on bounded synapses** retains only **O(log N)** memories (Amit & Fusi 1994) [THM-src]. Low coding level (sparsity) plus balanced depression restores optimal efficiency.
- **Cascade (metaplastic) synapses** reach √N; multi-timescale coupled variables reach **almost linear in the number of synapses** (Fusi, Drew & Abbott 2005; Benna & Fusi 2016) [THM-src, abstract]. Forgetting is graded (power-law), not zero.

**Consequence for CAM.** A continually written shared memory without protection or sparsity degrades to O(log N) retention. Multi-timescale "nested" designs bring it back to O(N) but are still palimpsests: no exact retention.

---

## 3. Memory layers (product keys) and what sparse updates actually protect

### 3.1 Mechanism

- **Product-key memory** (Lample et al., NeurIPS 2019; Berges et al., ICML 2025):
  - a query q(x) ∈ R^{d_q} is split into halves q₁, q₂;
  - each half is scored against √N sub-keys of dimension d_q/2;
  - the top-k of each half are taken, then the exact top-k over the k² candidate sums (scores are additive, so the true top-k is guaranteed to be among them);
  - the k scores are softmaxed and the value rows combined: y = Σ_{i∈I} s_i v_i;
  - H heads with independent queries and sub-keys share one value table, and their outputs are summed.
- **Memory+** (Berges): output = (y ⊙ silu(xᵀW₁))ᵀW₂. One value pool is shared by 3 memory layers that replace FFNs, for example layers 4, 12 and 20 of 24.
- **Cost (PKM Sec. 3.2) [THM-src].** Lookup is O((√N + k²) d_q) per query instead of O(N d_q). Value reads cost H·k·d_v. Parameters N·d_v (+ 2H√N·d_q/2 for keys).
  - So **parameters scale with N while active compute scales with √N + k²**. This is the decoupling asked for in Part 3 Q3.
  - Examples: N = 1024² slots × 1024 dims ≈ 1.07B value parameters, with 4×32 = 128 rows touched per token. Berges et al. go up to 64M keys (128B parameters).
- **Evidence [EMP-src].**
  - At 1M values, Memory+ on a 1.3B base model: NQ 13.68 vs 7.76 dense, TQA 42.89 vs 32.64.
  - Factual QA rises predictably with memory size. A 1.3B model with 64M keys approaches Llama-2 7B, which uses 10× the FLOPs.
  - 8B base + 64B memory parameters at 1T tokens: MMLU 63.0 vs 59.7.
  - **No continual-learning experiment.** Sec. 6 only hopes that sparse updates enable "less forgetting … and continual learning".

### 3.2 Code audit of `facebookresearch/memory` @ 7f85280 (CC BY-NC 4.0)

[CODE] Details and line numbers are in `kb/repos_E.jsonl`.

- **Shapes.**
  - keys: `(2·heads·n_keys, k_dim/2)`, viewed as `(heads, 2, n_keys, k_dim/2)`;
  - values: `xFormerEmbeddingBag(n_keys², v_dim)`, shared across layers through a class attribute;
  - query: a single `Linear(dim, heads·k_dim)`;
  - lookup as above (`memory.py:330-380`).
- **Sparse gradient, dense optimizer.**
  - The custom backward allocates a dense `(n_keys², v_dim)` gradient and writes exact zeros for rows not retrieved (`xformer_embeddingbag.py:302-343, 378`).
  - Values get their own AdamW param group with lr = 0.001 (`memory.py:245-257`, `optim.py:104-119`). They also get the global `weight_decay = 0.1` (`optim.py:18`, not overridden in the pk configs).
  - The value-gradient norm is clipped separately (`train.py:426-433`).
- **The structural protection of untouched slots is therefore NONE:**
  1. Decoupled weight decay shrinks every row by (1 − lr·wd) each step.
  2. Adam's first moment keeps moving rows that were touched in the last ~10 steps.
  3. Keys, query projection, W₁, W₂ and the gate are dense and updated by every token. So *which* slots an old input retrieves, and *how* their values are read out, drift.
  4. One value table serves 3 layers.
- **Confirmed by follow-up.** Lin et al. 2025 note that AdamW's "adaptive per-parameter step sizes, weight decay, and momentum can interact with sparsity in unexpected ways". They switch to SGD with all other parameters frozen.

### 3.3 Follow-ups for continual learning

- **Sparse memory finetuning** (Lin, Zettlemoyer, Ghosh, Yih, Markosyan, Berges, Oğuz; arXiv 2510.15103) [PP][EMP-src].
  - Freeze the whole model. Train only the values of the top-t slots, ranked by TF-IDF of slot access on the current batch against 1000 background DCLM batches. t = 500 for facts and 10,000 for documents. SGD.
  - Learning 1000 TriviaQA facts in sequence, NaturalQuestions F1 drops 89% with full FT, 71% with LoRA and **11%** with sparse memory FT, at matched new-fact acquisition. It Pareto-dominates over hyperparameter sweeps.
  - TF-only ranking forgets more. Forgetting is reduced, **not eliminated**: updated slots are still read by held-out inputs.
- **Replications.** Goyal et al. 2026 (arXiv 2604.05248, retrofitting Qwen-2.5-0.5B, KL-based slot selection) and Gupta et al. 2026 (arXiv 2605.03229, MedMCQA; forgetting probes within ~1 point; smaller target gains than LoRA/FT). Both read at abstract level [PP].
- **Related sparse-memory architectures.** PEER (He 2024, rank-1 experts via product keys) and UltraMem (ICLR 2025, 20M slots). Neither has CL results.

**What a provably protected memory layer would need [HYP, derived from the audit].**

- **(i) Frozen addressing for protected inputs.** Query and keys frozen, or constrained so that the top-k index sets and scores of protected inputs are invariant.
- **(ii) Frozen readout path.** W₁, W₂ and the gate frozen, or updated only in the null space of the protected inputs' activations.
- **(iii) No implicit updates.** No weight decay and no momentum on protected rows.
- **(iv) Write masks.** Writes masked to unprotected slots, or to slots whose protected-retrieval weight is below a bound.

Under (i)–(iv), outputs on protected inputs are exactly invariant. The per-step cost is a slot mask plus a projector on the small dense path. This is ICL's "K_t" realized as *slot ownership* instead of a d×d null-space projector.

---

## 4. Superposition and dictionary learning (what interpretability says about features vs d)

The verified details are in `kb/papers_E.jsonl` (records `elhage2022toy`, `henighan2023superposition`, `hanni2024mathematical`, `adler2024complexity`, `liu2025superposition`, `scherlis2022polysemanticity`, `bricken2023monosemanticity`, `cunningham2023sparse`, `templeton2024scaling`, `gao2024scaling`, `engels2024darkmatter`, `masip2026face`, `wasilewski2026sparsity`, `zhang2026saefd`, `vaintrob2024toward`, `cheung2019superposition`).

- **Toy models (Elhage et al. 2022) [EMP-src].**
  - Superposition appears only with sparse features and nonlinearity. Linear models learn the top-m features (PCA-like).
  - Geometry is a tegum product of uniform polytopes, with "sticky" dimensions-per-feature 1, 3/4, 2/3, 1/2, 2/5, 3/8, and no interference across tegum factors.
  - Adversarial vulnerability rises > 3× as superposition forms.
  - Learning moves in discrete jumps between geometries. For CAM's stability, this means stored directions can **re-arrange abruptly** when new features enter.
- **Memorization (Henighan et al. 2023) [EMP-src].**
  - With few data points a model stores *data points* in superposition; with many it stores *features*. The transition shows double descent.
  - "Can memorize any number of orthonormal training examples … if given infinite floating-point precision": precision, not dimension, caps memorization. This is consistent with Section 2.4.
- **SAEs (dictionary learning).** They recover 10³–10⁷ features from d-dim activations, far more features than dimensions:
  - Bricken et al. 2023: up to 256× expansion of 512 neurons, recovering 79–94.5% of the loss.
  - Templeton et al. 2024: 34M features with ~12M alive, < 300 active per token, ≥ 65% variance explained. A concept gets its own feature once its frequency is ≳ 1/(number of alive features).
  - Gao et al. 2024: a 16M-latent GPT-4 SAE with 7% dead latents. Reconstruction follows L(n,k) = exp(α + β_k log k + β_n log n + γ log k log n) + exp(ζ + η log k), with α = −0.50, β_k = 0.26, β_n = −0.017, γ = −0.042, ζ = −1.32, η = −0.085. Splicing it in costs as much as cutting GPT-4 to ~10% of its pretraining compute.
  - Engels et al.: > 90% of the SAE error norm is linearly predictable ("dark matter").

  So decoding many sparse features from d dims is feasible (category A/B), but with *irreducible reconstruction error*. Even very large dictionaries leave a non-trivial loss gap [EMP-src].
- **Superposition and forgetting (2026).** Masip et al. (to appear at CoLLAs 2026, per arXiv comment; read at theorem level) [THM-src in a toy model]: if tasks activate disjoint feature sets, the expected gradient update to old features is zero under plain gradient descent, and weight decay breaks this. This matches the memory-layer audit (Section 3.2): **disjoint activation + no weight decay** is the minimal condition for non-interference.

---

## 5. Minimum description length and sublinear growth

- **MDL / stochastic complexity.** Rissanen 1978, 1986 [THM-src, abstract]: the shortest code length of data relative to a model class is lower-bounded by a fundamental theorem. The standard parametric form "−log-likelihood + (k/2) log n" is well known, but the exact expression was **not verified from fetched text** here.
- **Prequential (online) codes** (Blier & Ollivier, NeurIPS 2018) [EMP-src]:
  - L_preq = t₁ log₂K + Σ_s −log₂ p_{θ̂_{t_s}}(y_{t_s+1:t_{s+1}} | x).
  - "The difference between L_preq and the final model's log-loss … can be interpreted as the amount of information that the trained parameters contain about the data."
  - Deep nets compress well under prequential coding; variational codes compress poorly; float32 two-part codes are useless.
  - **This is a directly measurable "durably stored information" metric for CAM.** Compare it against P·(bits/param) and against cumulative experience to test "growth tracks novel information".
- **Prediction = compression** (Delétang et al., ICLR 2024) [EMP-src]. Chinchilla 70B compresses ImageNet patches to 43.4% and LibriSpeech to 16.4%.
- **ICL's own "New Knowledge = New Parameters" rule** (Remark 4) is the linear-algebra special case: parameters grow by the rank of the novel residual. For a stream whose items lie in a low-dimensional subspace (or a low-complexity class), total growth is bounded by that rank, not by the number of experiences [THM-src for matrix factorization].

---

## 6. Proven vs empirical: summary ledger

| claim | status |
|---|---|
| exp(Θ(ε²d)) near-orthogonal directions; tight | [THM-src] (Dasgupta–Gupta; Larsen–Nelson) |
| Superposed retrieval: N ≈ 4M ln(D/2ε) average case; O(s ln m) typical sets; O(s² ln m) all sets | [THM-src] (Frady approx.; Thomas; Clarkson) |
| k-sparse recovery needs O(k log(N/k)) dims | [THM-src] (Baraniuk et al.; Elhage App.) |
| Linear readout separates ~2d points; Gardner α_c = 2 | [THM-src] (Cover rigorous; Gardner replica) |
| Hopfield 0.138N (small errors), N/(4 ln N) (exact) | [THM-src] (replica; rigorous) |
| Exponential DAM capacity requires explicit pattern storage | [THM-src] (Demircigil; Ramsauer) + LIT-E reading |
| Stored information ∝ number of connections, same constant across SDM / Hopfield / higher-order | [THM-src] (Keeler, abstract) |
| 2–5 bits/param durable capacity in trained nets | [EMP-src] (Collins; Allen-Zhu & Li; Morris) |
| Computing m′ features in superposition needs Ω(m′ log m′) bits; n neurons → O(n²/log n) features | [THM-src] (Adler & Shavit, workshop) |
| ~d² usable features | heuristic (Hänni), [EMP-src] (Liu et al. m²/2) |
| Online learning on bounded synapses: O(log N) → √N → ~N memories (palimpsest) | [THM-src] (Amit–Fusi; Benna–Fusi) |
| Memory layers improve factual QA with memory size at ~constant FLOPs | [EMP-src] (Berges) |
| Sparse slot updates reduce forgetting (−11% vs −89%) | [EMP-src] (Lin et al., preprint) |
| Released memory-layer training gives no structural protection to untouched slots | [CODE] (this audit) |
| Disjoint feature activation ⇒ zero expected update to old features under plain GD | [THM-src] (Masip et al., toy) |

---

## 7. The 10 most decision-relevant findings for an interference-free high-dimensional memory in CAM

1. **Budget knowledge in bits, not dimensions.**
   - Durable, retrievable capacity is ≈ 1–5 bits per trained parameter, whatever the architecture [EMP-src: Collins, Allen-Zhu & Li, Morris; THM-src: Keeler, Cover/Gardner].
   - A 65,536-dim latent adds addressing states, not storage.
   - Any CAM claim of storing more than ~5 bits/param (or > b bits per b-bit weight) is a measurement error.
2. **Use high dimension for addressing and orthogonality, and store content in sparse slots.**
   - Product-key memories decouple parameters (N·d_v) from active compute (O((√N + k²)d_q + Hk·d_v)) [THM-src PKM]. They scale factual knowledge empirically up to 64M (6.7×10⁷) slots / 128B memory parameters [EMP-src Berges].
   - This is the best existing substrate for Part 3 Q3/Q6 ("parametric associative memory inside the weights").
3. **Sparsity alone is not protection.**
   - In the reference implementation every slot is decayed by AdamW weight decay, recently touched slots keep moving under momentum, and the dense query/key/readout paths drift [CODE].
   - Even with SGD and frozen dense parameters, sparse memory finetuning still forgets ~11% [EMP-src].
   - Exactness requires frozen addressing and readout for protected inputs, plus slot ownership masks and no decay or momentum on protected rows [HYP, Section 3.3]. This gives a constructive "forgetting impossible for protected computations" invariant that can be tested in `src/clr/`.
4. **Random-crosstalk retrieval is cheap to make extremely reliable; worst-case exactness is not.**
   - Under random codes, per-item error ε costs dimensions ∝ ln(1/ε): about 135–163 dims per stored symbol for ε = 10⁻¹², versus 43–71 for ε = 10⁻² (D = 10³–10⁶) [HYP-arith on Frady Eq. 24].
   - Guaranteeing every subset (adversarial or structured content) costs d = O(s² ln m) [THM-src Thomas].
   - Deterministic zero crosstalk forces s ≤ d (orthogonality).
   - **Twelve-nines claims must state which regime they are in.**
5. **Exact retention in shared weights has a hard plasticity ceiling.**
   - Layer-wise null-space learning (ICL/GPM/OWM) keeps old features exactly invariant [THM-src Math of CL Thm 6].
   - It stops learning once the protected inputs span the layer's input space.
   - Each exactly-protected linear map of input dimension d can absorb at most d independent input directions in total. Choosing very wide random or sparse feature layers raises this ceiling linearly in d, not exponentially [THM-src + HYP].
6. **Exact retention costs Θ(d²) state per protected layer unless the protected subspace is low rank.**
   - No citer of ICL achieves sub-quadratic exact storage for many tasks.
   - O(kd) or O(d) variants lose exactness; small replay can increase forgetting [THM-src: Memory-Statistics; Levinstein et al.; Mahdaviyeh et al.].
   - Storing a basis of rank r (O(d·r)) is the only exactness-preserving compression [THM-src ICL Sec. 3.2].
7. **Superposition of whole models is viable with keys but needs the key at test time.**
   - K superposed models in M dims interfere with relative std ≈ √((K−1)/M).
   - 50 permuted-MNIST tasks reach 97.6% mean accuracy on the last 10 [THM-src/EMP-src Cheung].
   - Context or routing must be inferred at test time. That inference is CAM's real problem (routing accuracy must be measured).
8. **Unprotected continual writes collapse retention; multi-timescale helps but never gives exactness.**
   - Bounded-precision online learning keeps O(log N) memories (Amit–Fusi). Cascade and multi-timescale models reach √N → ~N, still as palimpsests (Benna–Fusi) [THM-src].
   - Nested or multi-timescale learning should be evaluated as graded-forgetting machinery, not as a zero-forgetting guarantee.
9. **Superposed representations re-organize abruptly and are adversarially fragile.**
   - Toy models move between feature geometries in discrete jumps, and adversarial vulnerability rises > 3× with superposition [EMP-src Elhage].
   - SAEs leave a persistent reconstruction gap even at 16M–34M latents [EMP-src Gao, Templeton].
   - Protected computations should therefore not rely on *learned* superposed features staying put. Fix or freeze the protected code, or verify invariance by test [HYP].
10. **Sublinear growth is measurable and has a principled target.**
    - Prequential code length minus final log-loss measures information actually stored [EMP-src Blier & Ollivier].
    - ICL's rank-of-novel-residual rule bounds growth by the intrinsic rank of new information [THM-src].
    - CAM's growth experiments should report bits stored, bits per parameter and rank added per experience, not parameter count alone.

---

## 8. Open questions (also appended to `kb/open_questions.md`)

1. Is there a sub-quadratic *exact* representation of the ICL feasible set K_t for streams whose protected subspace is not low rank? For example structured (Kronecker, block-sparse, slot-partitioned) projectors. No citer of ICL provides one.
2. What is the exact plasticity frontier of a slot-owned product-key memory with frozen addressing? Specifically:
   - how many new facts can be written before protected-slot exclusion starves new writes;
   - how this scales with N, k and the protected fraction;
   - whether addressing can be frozen for protected inputs while still learning for new ones (requires per-input invariance of top-k sets).
3. Can the ln(1/ε) cost of random-crosstalk exactness (Section 2.2) be combined with error-correcting readout (thresholding, l1 decoding) to give *certified* per-item bounds at 10⁻¹² for structured, non-random content? Thomas et al. say worst-case needs s² ln m.
4. Does the 2-bits/param knowledge capacity (Allen-Zhu & Li) hold for sparse memory layers written by sparse finetuning? Equivalently: bits per *touched* parameter, and does capacity degrade as protected slots accumulate?
5. How should "durable stored information" be measured for CAM? Candidates: prequential minus final code length (Blier & Ollivier) vs membership-inference capacity (Morris et al.) vs the knowledge-bit count of Allen-Zhu & Li. These are not known to agree.
6. Is ~d² (Hänni heuristic; Liu m²/2 empirical) the right *computational* capacity for features computed in superposition in trained networks, or only for random constructions? Adler & Shavit give O(n²/log n) as an upper bound.

---

## 9. Sources

Every paper cited above has a record in `kb/papers_E.jsonl` with the URL actually fetched:

- 46 records by LIT-E directly;
- 11 deep-read ICL citers;
- 16 superposition and SAE records, fetched and verified by a LIT-E sub-agent from primary sources and spot-checked against the fetched texts.

Metadata-only records (title, authors, year and venue verified, content not read) are marked with the tag `metadata-only` and are not used as the sole source for any formula above.
