# X1 Appendix A — statements and proofs

All results in this file are tagged **[THM-ours]**. They are elementary; the value is in pinning down the
*exact* conditions under which "additive", "exact" continual learning is possible, and in reducing the
design question to one about the growth of an immutable feature ledger. Known results we rely on are tagged
[THM-src] with the source.

Notation. A data point is d = (x, y) in a universe 𝒟. Θ is a parameter set. ℓ(θ; d) is the per-sample loss.
A (weighted) dataset is a finite family {(d_i, w_i)} with w_i ≥ 0; its objective is
L_D(θ) = Σ_i w_i ℓ(θ; d_i). Functions Θ → ℝ are considered *modulo additive constants* (a constant does not
change the minimiser or the Gibbs posterior ∝ exp(−L_D)). F := span{ℓ(·; d) : d ∈ 𝒟} / constants.

**Definition (additive state).** A learner has an additive state of dimension m if there is s: 𝒟 → ℝ^m with
S(D) = Σ_i w_i s(d_i), and every prediction / decision is a function of S(D).

**Definition (objective-exact).** The learner is objective-exact if L_D (mod constants) is a function of S(D),
i.e. S(D) = S(D') ⇒ L_D − L_{D'} is constant. Objective-exactness is what is needed to continue learning
exactly under *any* future data, regulariser or constraint, and to reproduce the joint-training posterior;
it implies joint-ERM equivalence for every future dataset.

---------------------------------------------------------------------------------------------------------
## Theorem 1 (additive exactness ⇔ finite loss span)

An objective-exact learner with an additive state of dimension m exists **iff** dim F ≤ m.

*Proof.* (⇐) Let g_1..g_k (k ≤ m) be a basis of F. Every loss can be written ℓ(θ; d) = Σ_j s_j(d) g_j(θ) + c(d)
with unique coefficients s_j(d). Take s(d) = (s_1(d), …, s_k(d), 0, …). Then L_D = Σ_j S_j(D) g_j + const, a
function of S(D).

(⇒) Suppose dim F > m. Choose n = m + 1 points d_1..d_n whose losses are linearly independent in F. The linear
map M: ℝ^n → ℝ^m, c ↦ Σ_i c_i s(d_i) has a non-trivial kernel; pick c ≠ 0 in it and split c = c⁺ − c⁻ into
its positive and negative parts (both ≥ 0, not both 0). The weighted datasets D⁺ = {(d_i, c⁺_i)} and
D⁻ = {(d_i, c⁻_i)} satisfy S(D⁺) − S(D⁻) = M c = 0, but L_{D⁺} − L_{D⁻} = Σ_i c_i ℓ(·; d_i) is not constant
by linear independence. Hence the state cannot be objective-exact. ∎

*Remark (why weights / regularity are needed).* With only integer multiplicities and no regularity, a
1-dimensional additive state can be exact for *everything*: map each d to an element s(d) of a Hamel basis of
ℝ over ℚ; then Σ_i n_i s(d_i) determines the multiset. This "Cantor coding" is numerically meaningless, which is
why the theorem is stated for non-negative real weights (importance weights, discounting, or simply robustness
to rescaling). Under smoothness assumptions on the family, the classical Pitman–Koopman–Darmois theorem gives
the analogous statement for general (not necessarily additive) fixed-dimension sufficient statistics of i.i.d.
samples: only exponential families admit them [THM-src: Koopman 1936; Pitman 1936; Darmois 1935 — the last
not verified from the primary source]. Knoblauch et al. (2020) show that optimal continual learning in general
requires perfect memory and is NP-hard [THM-src].

## Corollary 1 (squared loss: finite separation rank)

Let ℓ(θ; x, y) = (y − h(x; θ))² and suppose for every x at least two different y are possible (y ∈ ℝ).
A finite objective-exact additive state exists **iff** h has finite separation rank:
h(x; θ) = Σ_{j=1}^{k} φ_j(x) g_j(θ) for some finite k and functions φ_j, g_j. In that case the statistics
A = Σ w φ(x)φ(x)ᵀ, b = Σ w φ(x) y (and Σ w y², irrelevant mod constants) suffice, for *any* parametrisation g
of the coefficients (e.g. low-rank, factored, constrained heads).

*Proof.* (⇐) ℓ = y² − 2y Σ_j φ_j(x) g_j(θ) + Σ_{j,j'} φ_j φ_{j'}(x) g_j g_{j'}(θ) ∈ span{g_j, g_j g_{j'}} + const,
finite-dimensional; the coefficients are exactly the entries of b and A. (⇒) ℓ(θ; x, 1) − ℓ(θ; x, 0)
= 1 − 2h(x; θ), so every h(x; ·) lies in F + constants, which is finite-dimensional by Theorem 1. Choose a
basis g_1..g_k of span{h(x; ·)} and write h(x; θ) = Σ_j φ_j(x) g_j(θ). ∎

## Corollary 2 (networks with trainable hidden units admit no finite exact additive state)

Already h(x; a, v) = a·tanh(v x) (x ∈ ℝ, one hidden unit) has infinite separation rank: the functions
v ↦ tanh(v x_i) for distinct x_1 > … > x_n > 0 are linearly independent. *Proof.* Suppose Σ_i c_i tanh(v x_i)
≡ 0 on ℝ. The left side extends meromorphically to ℂ; tanh(v x_1) has a pole at v = iπ/(2x_1), which is the
pole closest to 0 among all terms and belongs to no other term (other terms have poles at iπ(k+½)/x_i with
|·| ≥ π/(2x_i) > π/(2x_1)). Hence c_1 = 0; induct. ∎ Consequently a learner whose hidden features are trained
on the stream must either store data (or a growing state), or be approximate. This is the precise sense in which
"representation learning" and "bounded exact additivity" are incompatible.

## Proposition 1 (the exact operator, and what EWC / OGD / GPM / OWM approximate)

For a model linear in parameters, f(x) = wᵀφ(x), with ridge prior λ, the exact sequential update after a sample
(x_t, y_t) is recursive least squares:
w_t = w_{t−1} + P_t φ_t (y_t − φ_tᵀ w_{t−1}),  P_t = (λI + Σ_{s≤t} φ_s φ_sᵀ)^{−1},
and w_t equals the joint ridge solution on all data seen so far [standard RLS identity, via Sherman–Morrison].
The induced change of an old prediction is Δf(x′) = φ(x′)ᵀ P_t φ_t e_t, i.e. the interference kernel is the
*posterior* kernel k_t(x′, x) = φ(x′)ᵀ P_t φ(x), whereas plain SGD uses η φ(x′)ᵀφ(x) (the NTK of a linear model;
Doan et al. 2021 analyse forgetting through the corresponding NTK overlap [THM-src]). Hence, for linear-in-
parameter models, *forgetting relative to joint training is exactly the error of replacing P_t by ηI*.
Known projection methods are approximations of P_t: (i) λP_t → Π_{null(A)} as λ → 0 (projector onto the
orthogonal complement of all past features), which is the idealised constraint of OGD/GPM-style methods
(they approximate the span by stored gradients / top singular vectors); (ii) OWM uses exactly the RLS
correlation-inverse matrix as its projector (Zeng et al. 2019, verified in the full text); (iii) EWC keeps
diag(A) (a diagonal Laplace approximation). *Proof of (i).* With A = Q diag(α) Qᵀ, λ(A + λI)^{−1}
= Q diag(λ/(α_i + λ)) Qᵀ → Q diag(1[α_i = 0]) Qᵀ. ∎ For nonlinear models the analogue is the extended Kalman
filter / online natural gradient (Singhal & Wu 1988; Ollivier 2018 [THM-src]), which is exact only to first
order because φ = ∂f/∂θ itself moves (Corollary 2).

## Proposition 2 (lazy materialisation is exact)

Let the ledger feature map be extended by a feature ψ with ψ(x_n) = 0 for every past input x_n. Then the
statistics of the extended map are exactly [A, 0; 0, 0] and [b; 0], so zero-padding is exact and the extended
ridge solution assigns ψ weight 0 until ψ is first active. *Proof.* Every new entry is a sum of terms containing
the factor ψ(x_n) = 0. ∎ AEN materialises a tile feature at its first activation, so every feature it ever adds
by materialisation satisfies the hypothesis, whatever the order of the stream.

## Proposition 3 (when can a *new* feature be admitted without the data?)

Let the stored state be the additive statistics (A, b) of a feature map φ: 𝒳 → ℝ^p, over weighted histories.
The statistics of an extended map (φ, ψ) are a function of (A, b) for **all** histories iff ψ ∈ span(φ_1..φ_p)
as functions on 𝒳 (then they are obtained by exact linear transport: with ψ = Tᵀφ, Σψψᵀ = TᵀAT, Σψφᵀ = TᵀA,
Σψy = Tᵀb). For a *particular* history the statistics are exact without data iff ψ restricted to the history is
in that span, the main case being ψ ≡ 0 on the history (Prop. 2).
*Proof (only if, for all histories).* Σ_n w_n ψ(x_n) y_n must be a function of S = Σ_n w_n s(x_n, y_n) with
s = (vec φφᵀ, φy) for all non-negative weights. As in Theorem 1, a linear functional of the weight vector that
is a function of a linear image of it must vanish on the kernel of that image, so ψ(x)y = Σ α_ij φ_i(x)φ_j(x)
+ Σ β_i φ_i(x) y for all (x, y); comparing the coefficients of y (y free) gives ψ = Σ β_i φ_i. ∎
Consequence: **exactly admitting a genuinely new nonlinear feature requires either the raw history (backfill),
or that the feature be silent on the history; anything else is an approximation**, whose error must be
measured (Exp2 measures zero-padding and reservoir backfill).

## Proposition 4 (exact pruning, exact linear compression)

Removing any subset of features from the head is exact: the statistics of a sub-map are the corresponding
sub-blocks of (A, b). Replacing the ledger by a linear re-mixing z = Tᵀφ (e.g. a compressed basis) is exact
with statistics (TᵀAT, Tᵀb) and keeps receiving exact future evidence because φ remains computable. ∎

## Proposition 5 (memory of sparse evidence)

Let every input activate at most a features, and let each feature co-activate (on the visited set) with at
most c others. Then nnz(A) ≤ D(c + 1) and nnz(A) ≤ Σ_n a². For an AEN family of L tilings on an r-dimensional
view with widths w_0 > w_1 > … (w_{l+1} = w_l/2), a tile at level l intersects at most 2^r tiles of any tiling
at the same or a coarser level, so counting each co-active pair from its finer member,
nnz_upper(A) ≤ D · (L · n_levels · 2^r + 2) (the +2 covers the diagonal and the always-on bias feature).
For several families the cross-family pairs are bounded only by the data, nnz ≤ Σ_n a², so families on
unrelated views make A denser (Exp2 reports the measured nnz). The number of materialised features is at most
1 + Σ_l L · N_l, where N_l is the number of width-w_l grid cells meeting the visited region of the view, so
D is bounded by the covering numbers of the visited region and **does not grow with the number of
experiences once the region is covered**. ∎ (Exp1/Exp1b measure the actual constants.)

## Proposition 6 (order invariance, mergeability, restart)

Because (A, b, n, Σy²) are sums over samples and the registry keys are content-addressed
(family id, level, tiling, cell), the AEN state after a multiset of data is independent of presentation order,
and two replicas with the same families can be merged exactly by key-wise addition (a state-based CRDT of
G-counter type in the sense of Shapiro et al. 2011; merging the *same* evidence twice double-counts, so replicas
must exchange per-source deltas). The weights are a deterministic function of the persisted state, so a fresh
process reproduces predictions up to the linear solver's tolerance (bit-exactly if the solved view is persisted
as well). ∎

---------------------------------------------------------------------------------------------------------
## §R Reference verification (sources actually fetched for this proposal, 2026-12-08)

Some publisher sites refused automated access. For those, the publisher-registered metadata was read from
Crossref, Europe PMC or Open Library; the "Fetched" column says which.

| ref | verified | fetched |
|---|---|---|
| Koopman, "On distributions admitting a sufficient statistic", Trans. AMS 39(3):399–409, 1936 | yes | api.crossref.org/works/10.1090/S0002-9947-1936-1501854-3 |
| Pitman, "Sufficient statistics and intrinsic accuracy", Proc. Camb. Phil. Soc. 32(4):567–579, 1936 | yes | api.crossref.org/works/10.1017/S0305004100019307 |
| Darmois, "Sur les lois de probabilité à estimation exhaustive", C. R. Acad. Sci. Paris 200, 1935 | **no** (secondary source only: MacTutor biography) | mathshistory.st-andrews.ac.uk/Biographies/Darmois/ |
| Albus, "A New Approach to Manipulator Control: The Cerebellar Model Articulation Controller (CMAC)", J. Dyn. Sys. Meas. Control 97(3):220–227, 1975 | yes | api.crossref.org/works/10.1115/1.3426922 |
| Fahlman & Lebiere, "The Cascade-Correlation Learning Architecture", NIPS 2 (1989); abstract: "Once a new hidden unit has been added to the network, its input-side weights are frozen." | yes | papers.nips.cc/paper/1989/hash/69adc1e107f7f7d035d7baf04342e1ca-Abstract.html |
| Ollivier, "Online natural gradient as a Kalman filter", Electron. J. Statist. 12(2):2930–2961, 2018 | yes | arxiv.org/abs/1703.00209; doi 10.1214/18-EJS1468 |
| Zeng, Chen, Cui, Yu, "Continual learning of context-dependent processing in neural networks", Nat. Mach. Intell. 1(8):364–372, 2019. The full text says the OWM projector is updated "in a way similar to calculating the correlation-inverse matrix … in the RLS algorithm". | yes | arxiv.org/abs/1810.01256 (+ PDF) |
| Shapiro, Preguiça, Baquero, Zawirski, "Conflict-Free Replicated Data Types", SSS 2011, LNCS 6976, pp. 386–400 | yes | doi 10.1007/978-3-642-24550-3_29 (Crossref) |
| Doan et al., "A Theoretical Analysis of Catastrophic Forgetting through the NTK Overlap Matrix", AISTATS 2021, PMLR 130:1072–1080 | yes | proceedings.mlr.press/v130/doan21a.html |
| Knoblauch, Husain, Diethe, "Optimal Continual Learning has Perfect Memory and is NP-hard", ICML 2020, PMLR 119:5327–5337 | yes | proceedings.mlr.press/v119/knoblauch20a.html |
| Müller, Evans, Schied, Keller, "Instant Neural Graphics Primitives with a Multiresolution Hash Encoding", ACM TOG 41(4) art. 102, 2022 | yes | arxiv.org/abs/2201.05989 |
| McDonnell et al., "RanPAC: Random Projections and Pre-trained Models for Continual Learning", NeurIPS 2023 | yes | arxiv.org/abs/2307.02251 |
| Zhuang et al., "ACIL: Analytic Class-Incremental Learning with Absolute Memorization and Privacy Protection", NeurIPS 2022 | yes | arxiv.org/abs/2205.14922 |
| Ghorbani, Mei, Misiakiewicz, Montanari, "When Do Neural Networks Outperform Kernel Methods?", NeurIPS 2020. Cited only for the abstract's claim: "If covariates are nearly isotropic, RKHS methods suffer from the curse of dimensionality, while NNs can overcome it by learning the best low-dimensional representation." | yes | arxiv.org/abs/2006.13409 |
| Radhakrishnan, Beaglehole, Pandit, Belkin, "Mechanism for feature learning in neural networks and backpropagation-free machine learning models", Science 383(6690):1461–1467, 2024 (AGOP; the arXiv title differs) | yes | arxiv.org/abs/2212.13881; doi 10.1126/science.adi5639 |
| Evron et al., "How catastrophic can catastrophic forgetting be in linear regression?", COLT 2022, PMLR 178 | yes | proceedings.mlr.press/v178/evron22a.html |
| Saha, Garg, Roy, "Gradient Projection Memory for Continual Learning", ICLR 2021 | yes | arxiv.org/abs/2103.09762 |
| Farajtabar et al., "Orthogonal Gradient Descent for Continual Learning", AISTATS 2020, PMLR 108 | yes | proceedings.mlr.press/v108/farajtabar20a.html |
| Kirkpatrick et al., "Overcoming catastrophic forgetting in neural networks", PNAS 114(13):3521–3526, 2017 | yes | Europe PMC record for doi 10.1073/pnas.1611835114 |
| Dohare et al., "Loss of plasticity in deep continual learning", Nature 632:768–774, 2024 | yes | doi 10.1038/s41586-024-07711-7 (Crossref) |
| Singhal & Wu, "Training Multilayer Perceptrons with the Extended Kalman Algorithm", NIPS 1 (1988) | yes | papers.nips.cc/paper/1988/hash/38b3eff8baf56627478ec76a704e9b52-Abstract.html |
| Kanerva, "Sparse Distributed Memory", MIT Press 1988 | yes (catalogue) | openlibrary.org/isbn/0262111322 |
| Dasgupta, Stevens, Navlakha, "A neural algorithm for a fundamental computing problem", Science 358:793–796, 2017 | yes | Europe PMC record for doi 10.1126/science.aam9868 |
| Engel, Mannor, Meir, "The Kernel Recursive Least-Squares Algorithm", IEEE TSP 52(8):2275–2285, 2004 | yes | doi 10.1109/TSP.2004.830985 (Crossref) |
