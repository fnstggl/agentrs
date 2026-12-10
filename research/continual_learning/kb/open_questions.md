# Open questions (append-only)
- [Q-RETG-1] Can protected layers use exact (integer / fixed-point / rational) arithmetic so that dense null-space updates become bitwise-exact (Thm 2d)? Cost and expressivity unknown.
- [Q-RETG-2] What probe-coverage criterion (every expert, routing branch, code path exercised) makes the verifier's VIOLATION_WITH_UNCHANGED_CLOSURE alarm reliably catch under-declared closures?
- [Q-RETG-3] Per-query silent-data-corruption rates for our workloads are unknown; without them (plus a redundancy model) no numeric 10⁻¹² retention rate can be derived. Is dual execution of protected computations affordable?
- [Q-RETG-4] Does the ICL guarantee (Peng, Giampouras, Vidal, ICML 2023) correspond to objective/solution-set retention (our Thm 3a type) rather than output retention? RET-G read only the abstract — ICL team to confirm from the proofs.
- [Q-RETG-5] Retention across machines/library versions is impossible bitwise (DETERMINISM.md); can we certify decision retention with measured tolerance bounds + decision margins per (library, ISA) pair?
- [Q-AUD1-1] Does CAM's experiential network lose functional plasticity (ability to fit a new mechanism) over its lifetime? Weight-level proxies are flat over 4.6 k updates, but no activation-level or fresh-task adaptation test exists; needs a cached-embedding replay of stored live records through successive checkpoints (no backbone needed if embeddings are cached).
- [Q-AUD1-2] How much of run-22's measured forgetting on old families (decision agreement 1.0→0.0-0.25) is caused by the near-zero-target LCL per-decision steps vs the matured-outcome steps? A replay of the lineage on CPU with the standalone baseline, toggling the per-decision steps, would separate them.
- [Q-AUD1-3] Any exact/analytic readout on CAM needs a frozen or versioned feature map; is a frozen CAM trunk (as of some checkpoint) expressive enough for the live outcome-prediction tasks, or does the representation itself have to grow?
- [Q-LITC-1] How large is the gap between OA's sparse block-coordinate W and the exact joint ridge solution on CAM-like streams, and does a periodic dense Cholesky re-solve (or more sweeps over the latest active set) close it? (Reproduction plan in lit/C_modular_plasticity_crl.md §6.)
- [Q-LITC-2] Does OA's non-forgetting survive genuinely conflicting dynamics (same (s,a) -> different s' across tasks, or a changed mechanism)? A ridge/FTL model averages conflicting targets; a mechanism-indexed or change-detecting model is needed — test on a controlled MDP with a switched mechanism.
- [Q-LITC-3] How does OA scale with state dimension (26 in Continual Bench) given O(D^2) statistics? What D (grids x bins^rho) is needed for CAM-scale state, and does a block-diagonal or low-rank A lose the FTL equivalence?
- [Q-LITC-4] Can expansion triggers (CoPE probe recruitment, LMC outlier z-scores, CN-DPM/CRP novelty) be made per mechanism (per factor j of s'[j]=f_j(parents_j,a)) rather than per task, so that growth tracks mechanism count?
- [Q-LITC-5] Li et al. (ICLR 2025) need gating updates to terminate; Abel et al. (NeurIPS 2023) define CRL as never-ending search. What router protocol (frozen old routes + new routes only for novel inputs) is both convergent and open-ended?
- [Q-LITC-6] How much of OA's success is the world model vs the planner's privileged reward/goal access? Bound with the oracle-simulator iCEM MPC in ContinualBench tests/control_env.py.
- [Q-LITC-7] Which plasticity metric best predicts loss of adaptation speed in CAM's own trainable modules (dead units, tau-dormant, effective rank, srank, NTK conditioning, gradient l0)? Needs a measured comparison, not literature.
- [Q-THEORY-1] Is there a quantitative version of Thm 2.8 for analytic nets (e.g. via analytic-continuation/three-circle bounds) that limits how much a function can change at distance r from a region where it changed by ≤ε? Our check suggests the constant is huge (10⁻⁷ → 8.8).
- [Q-THEORY-2] Cost-effective retraction onto the zero-forgetting manifold (Thm 2.7) for deep nets: how many stored inputs/Gauss–Newton corrections per step are needed for 10⁻⁸ drift at useful plasticity? (Replay-class memory cost.)
- [Q-THEORY-3] Saturation rate of layer-wise exact projection (Prop 3.5) for CAM's actual input dimensionality and feature ranks — how many tasks until layer 1 / all layers freeze? Needs the CAM audit numbers.
- [Q-THEORY-4] Kronecker-factored (K-FAC/Shampoo) preconditioners commute with input-side projectors iff RΠ_in=Π_inR (Thm 6.1) — can one construct a preconditioner that is both commuting and effective (e.g. restricted to the allowed subspace)? Not checked numerically.
- [Q-THEORY-5] Horizon bound for planning with a cumulatively learned (possibly locally misspecified) world model in CAM-like environments — we did not derive or source a simulation-lemma bound.
- [Q-THEORY-6] How to choose the reservoir ψ (Thm 7.5) so that later features of interest lie in span(ψ) while O(D²) memory stays affordable (D=4096 → 67 MB float64; 65 536 → 17 GB)? Structured/block-local reservoirs?
- [Q-LITD-1] Do TTT-E2E/Titans memories retain anything useful across documents if the per-sequence reset is removed, and how fast does the forget gate erase it? No paper measures this (planned no-reset ablation on a recurring-task stream).
- [Q-LITD-2] Slot-capacity curve of sparse memory finetuning: forgetting vs number of facts written relative to pool size and top-t beyond 1000 facts; behaviour of hub slots over 1e4-1e5 writes.
- [Q-LITD-3] Can the address encoder of a sparse store keep learning without invalidating stored values (SDMLP failed when trained jointly)? Backward-compatible training vs versioned addresses vs re-keying from an archive.
- [Q-LITD-4] Is there any HDC/VSA method that learns new nonlinear features (not only prototypes on fixed codes) without interference? None found.
- [Q-LITD-5] AlphaEdit-style null-space projection: saturation rate of the protected subspace at CAM core scale, and policy at saturation (allocate capacity vs relax eigenvalue threshold)?
- [Q-LITD-6] Does the official Nested Learning/Hope design persist the lowest-frequency CMS level across documents at deployment? Unspecified in the paper; no official code found.
- [Q-ICLMATH-1] Adaptive-design (self-normalised martingale) version of the RLS confidence-ellipsoid ICL relaxation for RL data streams, with explicit constants (ICL_EXTENSIONS Thm Q2.4 is fixed-design only).
- [Q-ICLMATH-2] Capacity law and storage-efficient exact form of ReLU-polyhedral protection on realistic (non-Gaussian, correlated) activations; is there an exact representation between the per-unit margin budget and storing all protected activations? (Thm E4)
- [Q-ICLMATH-3] Can ICL-complete exact updates (paths through the full ICL set beyond the layer-wise inner approximation, Thm E3c) be made storage-bounded for ReLU networks, or do they inherently require stored protected inputs?
- [Q-ICLMATH-4] Leakage dynamics of thresholded rank-driven expansion with periodic re-estimation: non-asymptotic bound on spurious/missed expansions over 10^3-10^4 experiences (Thm Q4.2).
- [Q-ICLMATH-5] Matrix-concentration bound for backfilling new features on a random subsample of an experience archive (remedy R5 in ICL_EXTENSIONS §5); how small can the archive be for a target head error?
- [Q-ICLMATH-6] Is "polyhedral/ReLU-aware exact protection" (Thm E4) and "exact unit freeing by redistribution" (Thm Q10.4c) already in the literature? Not searched by ICL-MATH; the literature team should check before novelty is claimed.
- [Q-B-1] On CAM-like streams, how fast does an exact (unthresholded) layer-input null space saturate per layer, and how large is the retention gap between stored/spanned old inputs (guaranteed) and unseen old inputs (empirical)? Needed before architecture C claims any invariant.
- [Q-B-2] Can Adam/momentum state be made constraint-consistent (project first moment, reset/adapt second moment, decoupled weight decay inside the projection) without losing Adam's optimisation benefit? Quantify constraint violation from momentum carried across constraint changes.
- [Q-B-3] Does a stability gap appear under exactly projected realised updates (Adam-NSCL-style), given that it persists under exact incremental joint training (Hess 2023)?
- [Q-B-4] With an append-only archive allowed, is there any regime (stream length, storage cap, compute cap) where projection or regularisation beats compute-matched uniform replay + DER-style stored outputs? (Prabhu 2023 says no for image streams.)
- [Q-B-5] Do model-generated transitions used as gradient signals (CPLUS-style masking) broaden preservation for world models compared with a few archived transitions?
- [Q-B-6] Does novelty/verification-gated consolidation (synaptic-tagging-and-capture analogue) outperform boundary- or loss-plateau-triggered consolidation on task-free streams?
- [Q-B-7] (answering Q-ICLMATH-6 partially) Not found in LIT-B's corpus: "exact unit freeing by redistribution" or ReLU-aware exact protection; closest are GPM/Adam-NSCL (linear-layer null spaces), TRGP/CUBER (subspace reuse), CPL/CPLUS (coordinate sign masks). A targeted search is still needed before claiming novelty.
- [Q-IMPLN-1] Displacement projection leaves Adam's moments fed with gradients that have protected components (they are only removed from the applied step); does that cost plasticity vs projecting the moments too (cf. Adam-NSCL, which projects the Adam update)? Untested.
- [Q-IMPLN-2] Under Adam, sequential fine-tuning on class-incremental Gaussian tasks shows falling just-trained accuracy over tasks while SGD does not (dev seed); is this old-logit dominance in the shared head or genuine loss of plasticity? Needs fresh-learner and reset-head controls.
- [Q-A-1] Can a growing feature map be versioned so each head's statistics stay exact while the combined predictor's error vs true joint ridge on [phi_old, phi_new] is provably bounded without full backfill; what minimal archive subsample suffices (cf. Q-ICLMATH-5)?
- [Q-A-2] Does Theobald 2006 prove NP-hardness of DECIDING emptiness of intersections of tropical hypersurfaces (so that knoblauch2020optimal Thm 1 survives via that branch)? Paper not fetched by LIT-A.
- [Q-A-3] How fast do CAM's (random- or learned-) feature Gram matrices become ill-conditioned over 10^3-10^4 task shifts, and which remedy (larger ridge, square-root/Cholesky form, truncation as in LoRanPAC) costs least retention?
- [Q-A-4] Where do CAM's protected-update experiments sit on the Shan et al. phase diagram (alpha = P/N, gamma_sim)? Can alpha/gamma_sim be measured to predict "zero forgetting but no new-task generalisation" before training?
- [Q-A-5] Is the VAW variant (hallucinated current input) worth using for CAM's multi-output world-model head (better constant, no clipping) at CAM horizons, versus plain ridge/FTL?
- [Q-A-6] How large is the lag of OA's sparse block-coordinate FTL update to the dense joint ridge solution on CAM-like streams with task shifts, and does it produce measurable forgetting?
- [Q-AUD2-1] Does the Superlearner CAM's rehearsal retention (92/94%) survive (a) task-agnostic replay (no arm labels), (b) arm-neutral goal text, (c) removal of the eval-summary echo from the hub? Needs a rerun; current evidence is task-aware.
- [Q-AUD2-2] Is swapping rx_cond between C6 worlds (same seed/layout) a valid "changing mechanism / contradictory observation" task (admission, invariants, identifiability)? Untested; would give Stage 8 clean same-appearance-different-law shifts.
- [Q-AUD2-3] Can a second, independent implementation of C6 laws (JAX backend or our own) be made available on CPU for Stage 8 verification, or do we accept same-code replay + conservation invariants as "independent"?
- [Q-AUD2-4] Licensing: will the repository owner license Crucible 6 (and C5) for use/publication of Stage 8 results? Until then results are internal only.
- [Q-AUD2-5] Is C6's next-tick front-cell target (89% bin 0) informative enough for continual prediction, or must Stage 8 use L2 near-gate discriminating queries (costlier fork search)?
- [Q-LITE-1] Is there a sub-quadratic exact representation of the ICL feasible set K_t (structured, Kronecker, block or slot-partitioned projectors) for protected subspaces that are not low rank? No ICL citer provides one (lit/ICL_citations.md).
- [Q-LITE-2] What is the plasticity frontier of a product-key memory with slot ownership, frozen addressing for protected inputs, and no decay or momentum on protected rows? In particular, how many new facts can be written before excluding protected slots starves new writes, as a function of N, k and the protected fraction?
- [Q-LITE-3] Can error-correcting readout (thresholding, l1 decoding) turn the ln(1/ε) cost of random-crosstalk retrieval into certified per-item 10⁻¹² bounds for structured, non-random content? Worst-case theory says d = O(s² ln m).
- [Q-LITE-4] Does knowledge capacity (~2 bits/param, Allen-Zhu & Li) hold for sparse memory layers written by slot-sparse finetuning, and does it degrade as protected slots accumulate?
- [Q-LITE-5] Which "durable information" metric should CAM use, and do the candidates agree? The candidates are prequential minus final code length, membership-inference capacity (Morris et al.), and knowledge-bit counts (Allen-Zhu & Li).
- [Q-LITE-6] Is ~d² the right computational capacity for features computed in superposition in trained networks (Hänni et al. heuristic; Liu et al. find ~m²/2 empirically), or only for random constructions? Adler & Shavit give O(n²/log n) as an upper bound.
- [Q-ICL-1] Is there an O(r d)-memory representation of the ICL solution set that is numerically stable over long horizons with incremental novelty (no multiplicative basis drift), or is O(d^2) state (Gram re-anchoring) necessary? Candidates: periodic re-orthogonalisation against a compressed sketch of S, mixed-precision U with float64 S only for re-anchoring.
- [Q-ICL-2] Which relaxation gives a per-task retention guarantee with sub-linear storage under noise? The energy-threshold ICL (DERIVATIONS §D5) bounds forgetting by tau_i ||w_T - w_i|| with O(min(r, d-r) d) storage but does not average noise; the chi^2-relaxed Def. 3 averages but stores one constraint per task.
- [Q-IMPLW-1] The factored mechanism library composes zero-shot to unseen variants only when told which inputs are each variable's mechanism code; can the variable-to-context layout (and the parent sets) be discovered from interventional data and still give the same composition (e.g. effect_matrix-based structure + per-variable modules)?
- [Q-IMPLW-2] FTL is "joint training on all data", so with finite features it still loses accuracy on old variants as new ones compete for capacity (C2 control, OA forgetting max 0.68 on one task): what feature-growth rule (Architecture D) keeps the joint fit within tolerance of per-variant fits?
- [Q-X3-1] How should a library choose between "drift" and "new version" for mechanisms that change continuously? (The prototype's slow-drift stress test did not trigger runaway growth; faster drift is untested.)
- [Q-X3-2] Can latent parents be inferred from version co-switching statistics, before version counts explode under partial observability (hidden stress test)?
- [Q-X3-3] Which robust (tempered or "safe") likelihood makes spawn and merge tests calibrated when the model is misspecified? The prototype needed a hand-set noise prior to stop fragmentation.
- [Q-X3-4] What are the in-degree and recurrence statistics of CAM's real effect data? These decide whether mechanism versioning applies.
- [Q-IMPLN-3] CBP at its published replacement rate (1e-4) replaced only 3–11 units per layer in our 400–1,000-step sanity runs, so it was not really tested; what replacement rate / maturity is meaningful at 20 steps per task without destroying protected pathways?
- [Q-H3-1] Output-only exact protection: can a retraction onto {θ : f_θ(P) = Y_P} (Gauss–Newton per commit, exact to solver tolerance) close the gap between layer-wise exact capacity (≈ max site width) and the parameter-counting bound (≈ #params), and at what per-commit cost? (proposals/H3/PROPOSAL.md Prop A7)
- [Q-H3-2] Retention-safe routing: keyed learners are exact given the key, but the exact ridge router is joint-equivalent, not output-retentive. Can a router with invariant decisions on protected inputs (frozen acceptance regions / protected router sites) keep task-agnostic accuracy ≥ 0.97 over 100+ contexts?
- [Q-H3-3] Effective vs nominal null-space budget: plasticity collapsed at ≈ 0.35 × width (width 512) because new-input residual energy decays faster than nullity. Which representation (whitening, k-WTA, random lifting before protected sites) maximises usable residual per protected dimension?
- [Q-H3-4] Can a few exact anchors per task plus key decorrelation give a provable bound on off-anchor (test-distribution) forgetting, e.g. via Thm A3 with key-randomised residuals? Measured residual of old-task test inputs at the head input was 8–11%.
- [Q-H3-5] Dense projection costs O(d_out·d_in·rank) per committed step (≈ 2.3× forward+backward at saturation for 2×256); complement-basis or low-rank-update projections are untested.
- [Q-H2-1] Can a learned address map, frozen as a NEW versioned bank, close the generalisation gap to analytic random
- [Q-H2-2] What capacity does GLOBAL (multi-hop, compensating) null-space slot learning reach, and at what
- [Q-H2-3] Can bitwise identity of a read path hold across CPU dispatch targets and GPUs, or must exact retention
- [Q-X1-1] Can view discovery be made a function of additive statistics (moment-based sufficient dimension reduction: Σ y x xᵀ, sliced moments) so that representation growth in AEN is also order-invariant? (proposals/X1)
- [Q-X1-2] What change test on commutative evidence revises changed mechanisms with a controlled false-revision rate over 10^4+ shifts, and what does it cost in retention of unchanged knowledge? (proposals/X1 Exp3 is a first probe)
- [Q-X1-3] (for audit) Is CAM's encoder of (b, e_a) version-pinnable, i.e. stable enough that ledger views over it keep their meaning across updates? (proposals/X1 §7, F9)
- [Q-X1-4] At CAM's input dimensionality and stream lengths, where is the crossover at which sparse second-order evidence nnz(A) becomes smaller than the raw experience log? (proposals/X1 F4)
- [Q-H1-1] Storage lower bound for exact analytic memories whose co-activation span V is not inverse-closed (arrowhead, banded, winner-take-all geometric co-activation): is the exact state still >= dim V? Is nnz(S) of WTA codes asymptotically o(D^2) for fixed input dimension? (H1 T2, E8)
- [Q-H1-2] Can the router of a block memory be learned or adapted without losing exactness (frozen after warm-up; re-routing only during the raw-data/dual phase)? (H1 F9)
- [Q-H1-3] Can bit-exact protection coexist with sharing: protected local cells plus a global block constrained to the null space of protected inputs (exact constrained ridge) -- exact but no longer bitwise? (H1 T7, E4)
- [Q-H1-4] Do learned CAM keys have low numerical rank so that analytic capacity << D (H1 E2 with d = 8 keys as a proxy)?
- [Q-H1-5] How to choose compositional (tensor-product) feature maps without being told which input coordinates are the task descriptor? (H1 E4, P13)
- [Q-R2PROT-1] How to verify an append-only protected closure incrementally? The requirement: old locked rows and
  sealed banks unchanged while new locks are added. `clr.verify` hashes whole state-dict leaves and would flag every
  newest-bank write. A Merkle or prefix hash over (bank, slot, lock epoch) is a candidate.
- [Q-R2PROT-2] Cross-host bitwise identity of softmax read weights: a correctly rounded `exp`, fixed-point weights, or
  per-host-class scoping with an environment fingerprint and refuse/downgrade on mismatch?
- [Q-R2PROT-3] Can dense projection be given a horizon-free floating-point guarantee? Candidates: periodic exact
  re-imposition of protected outputs, compensated (Kahan) weight updates, or integer or fixed-point protected sites.
  Or must long-horizon bitwise protection be axis-aligned (slot)?
- [Q-R2PROT-4] What is the plasticity of `both` vs `disp` at H3's 100-task scale and in its capacity experiment (E6)?
  Do H3's capacity numbers (≈ width+1, ≈ 0.35 × width at 512) change?
- [Q-LITSYNTH-1] Does AlphaEdit-style protected-key projection degrade because the free null space saturates (rank of K0 ∪ edited keys → d) or because of numerical/threshold effects and architecture (post-edit normalisation)? Measure efficacy/specificity against (d − protected rank) and the eigenvalue threshold on one small LM; the reproduction (2606.26783) offers saturation only as an untested explanation.
- [Q-LITSYNTH-2] Can a Forget-me-not-style model pool (Bayesian segmentation + reuse of stored models on recurrence) be combined with BOCPD run-length inference and per-version exact statistics to give a label-free retention bound of the form old error + P(misidentification)·L_max (C-X3-2) with a measured P(misidentification) on CAM-like streams?
- [Q-LITSYNTH-3] Is there any non-linear model class and natural criterion whose satisfying sets include all tropical hypersurfaces (making Knoblauch's tropical branch bite), e.g. exact-fit criteria for piecewise-linear (ReLU) predictors viewed as functions of the parameters? If not, "optimal CL is NP-hard" has no instantiated example.
- [Q-LITSYNTH-4] Does an exactly protected memory layer (frozen query/keys and readout for protected inputs, owned slots, no decay/momentum on owned rows) retain sparse-memory-fine-tuning's acquisition rate on a small pretrained LM, or does ownership starve writes as in H2 (C-H2-6/7)?
- [Q-R2NUM-1] Can exact integer (fixed-point) accumulators for the evidence (A, b) be made cheap enough at CAM scale,
  and which quantisation of features and targets keeps them meaningful? They give bitwise order invariance,
  associative merge and bitwise retraction (R2-NUM_on_X1.md O1, O9)
- [Q-R2NUM-2] How does the ε-rank of the loss family of a small trainable network over a bounded parameter region
  grow with parameter dimension? Where does approximate additive sufficiency become more expensive than the raw log?
  (R2-NUM_on_X1.md O2(c))
- [Q-R2NUM-3] For a routed protected store, what router-margin policy (reject, duplicate-store, or deterministic
  tie-break for inputs within a rounding bound of a hyperplane) makes T7's bitwise guarantee independent of the query
  path's summation order? (R2-NUM_on_H1.md N4a)
- [Q-R2NUM-4] What is the ε-rank of V = span{φφᵀ} for CAM's actual encoder outputs? It, not D(D+1)/2, sets the exact
  (and the ε-exact) storage wall (R2-NUM_on_H1.md N3; H1 Q-H1-4)
- [Q-BENCH-1] E-B10 levels 2, 4, 5 need observation HISTORY at decision time, but `clr.planning.run_control_stream`
  gives agents only [o, a, ctx]; should the evaluator extend `AgentView` with a public history window, or are levels
  2/4/5 run with stateful agents only? (owner EVAL-HARDEN / IMPL-W follow-up)
- [Q-BENCH-2] E-B8 fresh-learner matching: the "fresh" baseline currently re-uses the cumulative learner's tuned
  hyper-parameters (lam = 10 tuned for 1,000 shifts is far from optimal for a 32-sample fresh ridge). Should §11 D
  ratios use a separately tuned fresh learner (fairer, more compute)?
- [Q-BENCH-3] E-B8 shows no loss of plasticity for MLP + replay at 10,000 shifts with a fixed input distribution.
  Which additional non-stationarity (input-distribution drift, target-scale drift, label permutation) is needed for
  the plasticity question of DIRECTIVE §21 to be decisive on this benchmark?
- [Q-BENCH-4] E-B7 phase-1 capabilities have small output variance (R^2 is computed per capability), so small absolute
  errors read as large R^2 losses. Report absolute MSE next to R^2 for E-B7, or rescale phase-1 targets?
- [Q-R2ROUTE-1] Does VFML remain the best world-model learner when every query must be answered from the learner's own online history (no evaluator windows), against a history-conditioned MLP+replay and an oracle-context library? Pre-registered criteria are in reviews/R2/R2-ROUTE_on_X3.md §6.
- [Q-R2ROUTE-2] Can a re-split test (residual bimodality inside a version) plus version-posterior mixtures with an explicit "ambiguous" state, followed by active identification, repair incorrect reuse (C-R2ROUTE-4) and confident misidentification on indistinguishable windows (C-R2ROUTE-5)?
- [Q-R2ROUTE-3] Does a Student-t likelihood in the spawn and switch tests restore T4-like false-spawn control under heavy-tailed noise, and does it remove the routing churn of misspecified worlds?
- [Q-R2ROUTE-4] Can a key selector that combines an x-only prior with a short labelled or outcome history (p(k | history) ∝ p(history | k) p(k | x)), plus a max-score novelty gate before a new key is spent, reach ≥ 0.9 of oracle-key ACC on mixed families of contexts (input shift, same-input conflict, recurrence) without boundaries? (E-ROUTE-H3, reviews/R2/R2-ROUTE_on_H3.md §6)
- [Q-R2ROUTE-5] Does an exact closed-form (or many-step) admissible update restore plasticity of H3's all-layer nsp/kns learners on perm and cig, as it does for a head-only model (C-R2ROUTE-15)? What is the resulting off-probe forgetting relative to byte-matched replay?
- [Q-THEORYR2-1] Extend the corrected false-spawn bound (R §7.3) to the Normal-Inverse-Gamma case (unknown noise variance): what variance-misfit term enters, and can a robust (e.g. prior-predictive-calibrated or tempered) fresh model restore a frequentist e^-τ guarantee?
- [Q-THEORYR2-2] Prove (with a verified source for the translation-invariant-subspace lemma) that one-hidden-layer networks with biases have a finite exact additive state only for polynomial activations; characterise deeper polynomial networks' state size.
- [Q-THEORYR2-3] Prove generic immersion of (x_1..x_N) ↦ Σφ(x_i)φ(x_i)ᵀ (Jacobian rank min(Nd, K)) for RFF and other feature families, making H1's Θ(min(Nd, D²)) unconditional for continuous states.
- [Q-THEORYR2-4] How does the ε-rank of the loss span of smooth networks scale with input dimension, parameter range and ε, and can an ε-approximate additive state be turned into a practical approximate-exact continual learner with a certified error bound?
- [Q-THEORYR2-5] Can an evaluator estimate TV/KL between regime-conditional history laws reliably enough (classifier two-sample tests) to report RI's minimum achievable misrouting at Crucible-6 scale?
- [Q-THEORYR2-6] For CAM-like agents, how much can active information gathering (Lemma Q2(iv)) reduce misrouting after a switch relative to passive windows, and at what action cost?
- [Q-THEORYR2-7] Can slot memories reach the shared-slot exact capacity N with *bitwise* exactness by computing the global null-space update in exact (integer/rational) arithmetic (RG Lemma Z / Thm 2(d) suggest exactness needs exact zeros or exact arithmetic)?
- [Q-OBS-1] Which experiment provides capability-frequency labels for "retention of rare capabilities" (DIRECTIVE §31)?
  No legacy artefact does; BENCH generators would need a per-capability frequency field.
- [Q-OBS-2] Should the PROTOCOL v1 `resources.json` split persistent state into raw archive / analytic statistics /
  optimizer / router / historical versions (DIRECTIVE §31 growth panel)? Only H3 records a partial breakdown today.
- [Q-R2CAP-1] Can LACE's promotion be made history-independent by keeping incremental count tables for the
  "MAP group + one variable" candidates (memory d_out·V·c^{k+1}·K, O(V) work per sample) instead of a raw ledger, and
  which useful promotions fall outside that move set (derived variables, encoder releases, synergistic groups)?
- [Q-R2CAP-2] Which context rule keeps the number of contexts bounded on never-recurring regime streams without losing
  plasticity (retirement with decay, split–merge over blocks, hierarchical prior from the parent context), and what
  does each cost in persistent memory per context (currently a full candidate statistic per output)?
- [Q-R2CAP-3] Can bit-exact protection be granted per fact rather than per routing cell (e.g. an immutable fact store
  consulted before the analytic readout) so that protecting a task does not freeze the input regions it touched, and
  what does it cost relative to a fingerprint hash map?
- [Q-R2CAP-4] What switching rule for exact hybrids (raw data ↔ statistic ↔ structured map) minimises persistent +
  active memory + restart time jointly, and at what N should a dual learner be retired?
- [Q-R2CAUSAL-1] What is the right null hypothesis for mechanism versioning, i.e. what counts as "the mechanism
  changed"? It must exclude:
  - observation-reliability change (noise level, bursts);
  - slow drift;
  - shift of the input distribution;
  - partial changes confined to a subset of cells or inputs.
- [Q-R2CAUSAL-2] How should a learner with bounded-order structure search find synergistic (parity-like)
  mechanisms and derived variables? Options: non-greedy search with a budget, additive readouts, learned frozen
  encoders with backfill. And at what ledger cost?
- [Q-R2CAUSAL-3] How should an acting agent obtain identification-quality data (excitation, X3 F9/H5) without a
  privileged exploratory window, and at what cost in return? On X3's world a 5-step or zero-action window loses
  0.15–0.30 of normalised return, and online identification from the planner's own actions loses 0.04–0.25
  (C-R2CAUSAL-8).
- [Q-R2CAUSAL-4] Which identification assumptions must a learned mechanism version satisfy before it may be called
  causal and planned through? Candidates: interventional data, exogenous action noise, invariance of the version
  across environments, absence of hidden common causes. How can an agent test them online? Evidence-selected
  parents are causal in X3's unconfounded world, but not under the agent's own state-dependent policy with a hidden
  common cause (C-R2CAUSAL-6).
- [Q-EVALX-1] The fresh-learner plasticity ratio (§11 D, Level-3 "≥ 95% of a matched fresh learner") is not a pure
  plasticity measure on single-head class-incremental streams: a fresh learner solves a 2-class problem, the
  cumulative learner a 2t-class problem. A capacity-limited exact learner (analytic, 64 random features) scores late
  ratio 0.82 with no optimisation-induced plasticity loss. Which reference makes the criterion fair (fresh learner
  with the same output space? fresh learner trained on the union?) — [EMP-ours tests run, see PROGRESS.md]
- [Q-EVALX-2] §11 E recoverability with tolerance 0.005 is below the resolution of a 100-item sealed split (0.01):
  "lost under budget" then counts one-item fluctuations. Use a statistical criterion (item-level paired test) or a
  resolution-aware tolerance? — [EMP-ours results/EVALX-VALIDATION/*/metrics.json E]
- [Q-EVALX-3] E-B10 (continual RL, events without x/y) has no scoring path in the evaluator yet: it needs
  evaluator-side environment rollouts against the learner's policy/model through the same process boundary.
- [Q-SYNVCEN-1] BENCH: can E-B5 (and E-B6 cued) declare `x_layout` as E-B3/4/8/9/10 do? Without it, history-level
  regime inference can only be learned from raw columns, and no structured learner can use the history block
  legitimately (DESIGN P5.4)
- [Q-SYNVCEN-2] BENCH: a ≥ 1,000-shift stream with never-recurring regimes, and a recurring-regime stream with slow
  drift. These are the only settings where consolidation (V5) or renewable capacity (V6) could earn their complexity,
  and the current bench has neither (DESIGN NW3/NW4)
- [Q-SYNVCEN-3] EVAL: add "B-RP-L", MLP + replay given the same declared schema as a structured learner (per-slot
  sub-networks, multiplicative descriptor interaction). Without it, gains of structured designs cannot be attributed
  to their learning operator rather than to the declared prior (DESIGN F2, P4.8, P12.3)
- [Q-SYNVCEN-4] THEORY: a frequentist false-spawn bound for a BOCPD-new / robust Student-t assignment operator under
  misspecified noise. THEORY-R2 C1's corrected X3 T4 covers only Bayesian well-specification
- [Q-REHABB-1] At what representation-drift magnitude does accumulating sufficient statistics over drifting features
  become measurably harmful, and is per-version backfill then necessary or is a short forgetting window enough?
  (B3 had small drift.)
- [Q-REHABB-2] Should promotion gates use verified-capability metrics (prediction of verified outcomes, routing
  correctness) as blocking metrics and decision agreement with a frozen reference only as a drift monitor? (C-REHABB-15)
- [Q-REHABB-3] Projection option for the operator: not implemented. If added, project both the raw gradient (before the
  optimiser moments) and the committed displacement, and project EMA increments too (R2-PROT note to REHAB-B).
- [Q-REHABB-4] How sensitive are the target classes and gating results to the reference feature basis of the
  information measure and to tau (only tau = 1e-3 and the initial-network basis were run)?
- [Q-REHABB-5] Do the B2 effects hold at CAM scale (d_model 768, 6 layers, F = 128) and on REHAB-A's environment?
- [Q-SYNMECH-1] Do templates shared across variables (role-aligned cross-variable merges) arise without labels? Does
  zero-shot novel-slot transfer (E-B4 `novelslot`, E-B9 `novelslot`) follow, given an alignment anchor? Pre-registered
  as P-B4-3 / P-B9-3.
- [Q-SYNMECH-2] What does bounded influence cost in detection delay? The prototype detects an abrupt change in ≈ 7
  steps where X3 takes 2 (contamination caps the evidence per observation). Is there a tempering / contamination
  schedule that is robust under heavy tails and as fast as X3 on clean data?
- [Q-SYNMECH-3] Does a history-conditioned MLP + replay (B-MLP-H) match explicit versioning on E-B6 and E-B10 L4-L5
  at equal planning budgets? This is R2-ROUTE's refutation criterion, adopted as kill criterion 2 of DESIGN.md §8.
- [Q-SYNMECH-4] Does per-template feature growth with exact backfill reduce misspecification-driven fragmentation and
  false switches (P-CD-6, P-B8-1)? Or does the residual-bootstrap self-calibration of τ do all the work?
- [Q-SYNMECH-5] Does CAM's effect data (typed fields) have sparse in-degree and recurring mechanism versions
  (Q-X3-4)? This is the pre-registered gate for Stage C (DESIGN.md §7 C0).
- [Q-SYNSIMPLE-1] Does the commit gate's repeated reuse of the same validation slice over hundreds of commits
  (adaptive holdout reuse) inflate its acceptance rate enough to let slow cumulative degradation through? A
  reusable-holdout variant (thresholdout) or a lineage-best reference would be needed for a rigorous G3.
- [Q-SYNSIMPLE-2] Can the deployment lag (just-trained 0.57 vs replay 0.75 on comp; large on E-B4 dev) be removed
  without giving up the separation between the gated deployed snapshot and the free working copy? For example, more
  frequent commits at O(M) re-encode cost, or a gated fast residual head.
- [Q-SYNSIMPLE-3] Is a fixed archive share (≥ 50% of the budget) wasteful on short streams? On E-B3 calib the archive
  capacity at 1 MiB far exceeds the 1,920-row stream, while RF ridge spends every byte on features. A self-sizing
  archive would hand unused capacity back to the readout.
- [Q-SYNSIMPLE-4] Is CAM's 86 M-parameter experiential stack unnecessary for the parametric learning CAM actually
  does? Pre-registered comparison in DESIGN.md §7.2 (REX-CAM vs existing learned CAM on camrehab.envs).
- [Q-R2GEN-1] Can AEN discover *decompositions* (which hidden directions share a family), not only subspaces, from
  order-invariant statistics — e.g. block structure of the AGOP / gradient covariance, additive-index models, ANOVA
  search admitted by X1's transaction? The oracle additive ledger is near-perfect on novel combinations (C-R2GEN-2).
- [Q-R2GEN-2] For any local / slot / tile substrate (X1, H2, H1-routed), what is the measured retention on fresh,
  tail, held-out-region and held-out-combination inputs at matched persistent memory against MLP + reservoir replay
  with an equal tuning budget? (E-GEN-X1 / E-GEN-H2 in the reviews; DIRECTIVE §25 E-B3/E-B9/E-B12.)
- [Q-R2GEN-3] Does a parametric slot memory beat a hash map (or kNN exception store) as the exception layer beside an
  analytic learner on δ-neighbourhood recall at matched bytes? If not, PSM's bit-exact discipline should be kept and
  its substrate dropped (R2-GEN_on_H2 §4).
- [Q-SYNWILD-1] Can a region certificate distinguish improvement from degradation (allow backward transfer through a certified region) without storing per-region D x D statistics? Exact per-region risk certificates cost D_active^2 per region.
- [Q-SYNWILD-2] Task-agnostic region formation that preserves exact exchangeability (split calibration with frozen scores per region): how much coverage is lost when assignment is data-dependent and regions are shared by several capabilities?
- [Q-SYNWILD-3] Sound and tight sup bounds of random-feature blocks over boxes (interval bounds are vacuous on large boxes; LP for piecewise-linear blocks scales with the number of linear pieces) — which feature families make region certificates both sound and useful?
- [Q-SYNWILD-4] Misspecification-robust bands: conformal residual quantiles or prequential residual scales instead of posterior sd — do they remove E-B3-type false interference without loosening E-B7-type protection?
- [Q-SYNWILD-6] Is there a pool-vs-isolate rule (noise reference, band, growth trigger) that keeps E-B7 phase-1 forgetting <= 0.005 with phase-2 >= 0.70 AND does not fragment the compatible E-B3 stream (<= 1 local block, forgetting_max <= pooled)? CRISP-0 and CRISP-0b each fail one of the two.
- [Q-SYNWILD-5] Does a pre-declared dormant in-region reservoir (exact in-region refinement, FT Thm 7.5) solve E-B7 overlap without an archive, and at what memory per region?
- [Q-REHABA-1] Does the absence of measurable plasticity loss survive live scale (768-d, 86 M parameters, 4.6 k
  applied updates per lineage) and longer lifetimes, and is the aged models' faster early fitting only the missing
  warm-up (schedule step carried, moments cleared by rollback)? — open
- [Q-REHABA-2] On tasks that require integrating long histories (non-Markov, delayed effects), does training the
  ExperientialCore become decision-useful, or does a frozen / random core plus a trained decision path still suffice?
  — open (A4 used nearly Markov tasks)
- [Q-REHABA-3] Why does a kNN episodic retrieval baseline match the parametric CAM learner at 120 episodes (A2)? Is
  there any budget or task family on which CAM's parametric learning beats retrieval (generalisation to unseen
  regions / families)? — open
- [Q-RESG-1] Case-1 certificates protect only history covered by the certificate AT ADMISSION TIME (E-B7 overlap: a family admitted at event 20-60 is shared by later phase-1 tasks and phase 2, and certzero forgot 1.0-1.3). Can certificates be made incremental (re-gate / split a family when new data would make it active on certified history) while staying exact and cheap?
- [Q-RESG-2] Admission-time old-capability gates cannot see interference that later evidence produces on shared features (zero-fill and dense backfill passed the gate at admission and lost phase 1 afterwards). What continuous retention monitor (over which probes, at what cost) closes this gap without storing the archive?
- [Q-RESG-3] Exact integer accumulation costs O(d^2) interpreter operations per row; a vectorised superaccumulator (int64 limbs per exponent bin) would make the bitwise tier usable at d ≥ 1,024 — not attempted.
- [Q-EA1B-1] Does the ρ threshold (large float32 errors at ρ ≳ 1e6) hold at d ≫ 64 (H1/X1 scale, d = 4096–65,536) and with exponential forgetting (γ < 1, covariance wind-up)? Not tested here.
- [Q-EA1B-2] A mechanistic bound for the symmetrised P-form error as a function of u·ρ and n (the error decays with n at small λ in our data) is not derived; THEORY-R2 could prove or refute it.
- [Q-RESF-1] Projecting only the first moment at a constraint change (keeping v) lowered plasticity relative to
  carrying or resetting both moments (C-RESF-4). Is a consistent second-moment treatment better? Candidates: v
  restricted to the null space, or a preconditioner computed in a null-space basis. Or does the Adam
  preconditioner inherently fight the projection?
- [Q-RESF-2] 'both' makes H3-style protected learners plastic, but the extra plasticity shows up as off-probe
  forgetting (C-RESF-2). Is there an update rule between 'both' and exact anchors that minimises the A3 / §7.5
  leverage term on the old task's input distribution rather than on finitely many probes? Example: an old-task
  residual covariance kept as a sufficient statistic.
- [Q-RESF-3] E-B3 shows that a 257-dim site holds about 16 tasks at 16 anchors each (C-RESF-11). Can protection be
  made to scale? Candidates: protect a low-rank summary (old-task residual covariance, §7.5) instead of individual
  anchors; grow units at the rate of new constraints; route to separate protected modules (keys / routers,
  Component D).
- [Q-RESF-4] Versioning by visit fragments under misspecification and indistinguishable regimes (C-RESF-15). Which
  revision test separates "statistical revision of the same mechanism" from "new version"? Candidates: a tempered or
  robust evidence ratio, or a minimum-description-length penalty.
- [Q-RESF-5] The routing bounds of theory/ROUTING_IMPOSSIBILITY.md were vacuous on E-B5 and E-B6 (KL 200–500 nats per
  observation). A benchmark level with per-observation KL of about 0.01–0.1 nats is needed to test whether routers
  approach the Thm Q3 / Q3.1 bounds.
- [Q-ADVFAIR-1] (EVAL) Persistent bytes should be measured by the evaluator, identically for every learner, as the size
  of the serialized state needed for a bitwise resume (E-B11-style), instead of each learner's own formula. Who owns
  this, and does it apply retroactively to Round-5 manifests?
- [Q-ADVFAIR-2] (EVAL / BENCH) Should every compositional family (E-B3, E-B8 as well as E-B4, E-B9) carry a
  descriptor-removed or descriptor-shuffled control arm for designs that use a declared schema, so that L4 claims are
  separated from generator-shaped priors?
- [Q-ADVFAIR-3] (EVAL) Exact specification of the schema-matched baselines B-RP-L (per-slot MLP + replay) and B-RF-L
  (per-slot exact ridge) — inputs per slot (cue/ctx included?), widths, byte budget, buffer, tuning grid — before any
  VCEN run; without it F2 is not decidable.
- [Q-ADVFAIR-4] (EVAL) Harmonise head-to-head protocols: sealed seeds (VCEN 5, REX ≥ 10), tuning budgets (VCEN ≤ 4,
  REX ≤ 8, BENCH 3–4), refutation reading (point vs CI; REX P12a is ambiguous), and fix the rung/arm per test in advance
  (VCEN F1 uses "best rung").
- [Q-ADVCAM-1] Does VMWM's C0 (sparse in-degree, recurring versions) hold for CAM-contract typed quantities on
  LabWorld (irregular observation, hours-days delays, counts), and with what pre-registered statistic and threshold?
- [Q-ADVCAM-2] Can the change core keep VMWM's robustness to noise jumps / drift / heavy tails while fixing the false
  drift under exact-zero silence (variance floor, count likelihood) and reaching forgetting-RLS onset latency?
- [Q-ADVCAM-3] With region coordinates = phi_v (128-d boxes, closed-form sup for the linear family), do CAM-like
  capabilities stay box-separable enough that CRISP pools instead of pinning or fragmenting?
- [Q-ADVCAM-4] What kind-aware consistency test and absolute band floor let CRISP keep its sealed-region guarantee
  on binary/count outcomes without freezing under silence or suppressing onsets?
- [Q-ADVMATH-1] What finite-sample, prior-corrected routability certificate (cross-fitted D_B or a two-sample test with
  a stated error) should replace VCEN's (R-a), and what is its power at the bench's window sizes?
- [Q-ADVMATH-2] Is there a frequentist false-spawn bound for VMWM's gate-triggered candidates that keeps fast detection
  (statistic after the gate) — and how much detection delay does excluding the trigger cost on CD-SUITE?
- [Q-ADVMATH-3] For CAM, which action sources see context the world model does not (S4 audit), and can their actions be
  logged with exogenous replacement dithering at acceptable cost?
- [Q-ADVMATH-4] Should "not worth it" predictions be re-registered as equivalence tests with stated power before Round 5?
- [Q-RESE-1] Which query-time prior over mechanism versions should a label-free learner use when a query carries no
  evidence about its regime: the stream's current version (right for E-B6 prequential prediction) or the usage
  mixture (Bayes for E-B4 no_cue)? Both are evaluated by current benchmarks; no single learner can be optimal for both
  without knowing the query distribution.
- [Q-RESE-2] How should a label-free learner learn the context-to-variable association (which public context chunk
  announces which variable's mechanism) robustly when its own version segmentation is imperfect? The likelihood-ratio
  test used here fails even when the data identify the association (C-RESE-9); candidates: test the reverse direction
  (chunk -> version predictability), merge versions that share a chunk value before testing, or test on held-out
  compositions. When the variant pool is small the association can also be genuinely unidentifiable (E-B10: 7/18
  variables).
- [Q-RESE-3] Can mechanism SHARING across variables (a mechanism learned on one variable re-used on another) be
  discovered without a declared typed layout (parent-slot alignment), e.g. by permutation-invariant parent encodings?
- [Q-ADVEMP-1] Is there a commit test for a replay-trained encoder with an archive-rebuilt readout whose decision agrees with the sign of the fresh-sample change in ≥ 90% of attempts at n/M ≥ 30 (symmetric HT rebuild of both readouts, minimum rows per bin, lineage-best reference)? Cheap to measure with the counterfactual audit of ADV-EMP_on_REX_gate.py.
- [Q-ADVEMP-2] Which σ² should a prequential local-vs-cumulative change detector use so that task switches between compatible tasks do not fire it (long-run residual floor, prequential residual of the cumulative model on the new event's support, overlap-conditioned test R1), and what does it cost in detection delay on E-B6?
- [Q-ADVEMP-3] Can CRISP's new local gates exclude a coverage envelope of every old capability (not only its boxes) without an archive — e.g. a margin of k box scales, or per-region convex hulls of the creating batch — and what does that cost in phase-2 acquisition on E-B7 with r2 ∈ {1.1, 1.3, 1.6}?
- [Q-ADVEMP-4] What bounds the region ledger on streams whose support keeps moving (E-B8's per-task descriptors): W4 merges, a covering criterion, or region coordinates that exclude descriptors? Without it, per-batch certificate work is O(R) = O(shifts).
- [Q-IMPLA-1] Tuning-grid size for Phase 5: VCEN READY lists 4 configurations, REX READY lists 4 (+ the design's 8);
  which size do the baselines get (R5 PLAN: "equal per arm")?
- [Q-IMPLA-2] VCEN/REX query mode (independent vs stream; REX-0 vs REX-C) is chosen per family from the evaluator's query
  protocol. Should the main comparison fix one mode for all families and report the per-family choice as
  protocol-conditional, like the schema-conditional arms?
- [Q-IMPLA-3] The REX-C "refuse" K_max policy keeps every readout intact but leaves an over-capacity regime unlearned by
  any readout; is a counted scratch readout (never promoted) preferable for EVAL-P5's §11 E/H accounting?
- [Q-IMPLB-1] (EVAL) BC.2 per capability: should the evaluator call the learners' `diagnostics(x)` with each old
  capability's fresh inputs at every row (CRISP-lite returns per input: box grade, in_gate, unchanged_since_seal;
  certgate: in evicted-history box)? `clr.evalx` currently never calls `diagnostics`; CRISP-lite's own per-row monitor
  pools all queried inputs (it cannot tell which belong to an old capability).
- [Q-IMPLB-2] Is there an exclusion geometry that removes the gap counterexample without the phase-2 cost of the 0.5
  margin (C-IMPLB-3) — a smaller margin, a coverage envelope per capability, or gating new blocks only on the new
  data's support (ADV-EMP O2's other candidates)? The margin is a named Round-4 change and is not in the R5 grid.
- [Q-IMPLB-3] Does a richer shared family (concat RF, in the R5 grid) rescue CRISP on E-B7 overlap, where the affine
  family cannot fit the phase-1 sub-box trends (DESIGN §8.2 item 5)? Smoke, dev seed 0, affine family: crisp-design
  phase-1 −0.48 / phase-2 0.32 with evalx flags no_acquisition and plasticity_below_fresh; crisp-posthoc100 0.06 / 0.57.
- [Q-EVALP5-1] Byte budgets are enforced at evaluation rows and restart points only; a learner whose state grows
  between rows and shrinks before the next row is not caught. Measuring after every event costs one serialisation
  per event — worth it for the finalists?
- [Q-EVALP5-2] A "fresh learner per task" arm evaluated by rows is meaningless when the evaluator calls end_task
  (and the arm resets) before the row; its acquisition must be read from the within-segment curve (EVAL-P5 selection
  deviation, registry 2026-12-09). Should the evaluator take boundary-setting rows BEFORE end_task?
- [Q-REHABC-1] Is the C0 gate's false-recurrence rate a property of MechLearner's detector under misspecification
  (threshold / gated mechanisms, clipping, hidden lagged actions) or of the statistic itself? A count/binary likelihood
  or variance floor (ADV-CAM item 5) and a stationary-null calibration per task should be tried before using C0 as a gate.
- [Q-REHABC-2] mech's advantage combines (a) a world model with versioned mechanisms, (b) a planner that reads the
  typed goal, (c) fixed authority. Which part carries it? A `mech` arm with the goal learned from verified outcomes only,
  and REX-CAM / CAM with the same planner on their own predictions, would separate them.
- [Q-REHABC-3] Why does the betting test grant authority to no learned arm on delayed and almost none on recurring
  although the full-authority policies of mech / REX gain there? (bet_increment uses the immediate verified reward of the
  executed decision; with delayed effects the immediate reward of decision t is caused by decision t-1.)
- [Q-RCV-1] Does any learner keep mech's recurring / delayed advantage when the goal semantics (which variable,
  threshold, direction count as success) must be learned from verified outcomes instead of hand-coded? (= Q-REHABC-2's
  first half; VC1 settles its second half for delayed.)
- [Q-RCV-2] Is a minimal versioned model (two ridge versions + in-episode routing on the previous transition) enough to
  match mech on recurring, or do MechLearner's parent search / change detection matter?
- [Q-RCV-3] Why does kNN value retrieval beat the goal-parse planner on markov (-0.16) — planner horizon / soft
  heuristic, or model error on the informative task's mechanisms?
- [Q-RCV-4] What property of task families 0-2 makes MechLearner report false recurrences (11-41 switches) that
  families 40-44 do not (0-4)?
- [Q-R6-1] Where does mech-layout's residual +0.028 over the schema-matched replay on E-B4 come from — the mechanism operator (spawning, routing, per-mechanism refits) or its stored raw archive used for refits? A layout-given mixture-of-experts / more-steps replay and an archive-ablated mech would discriminate. Repeat on a stream where buffers bind (E-B4 `full`, or n_tasks 480 as in E-B12)
  (R7 status: answered on E-B4 — calib margin reproduced by a 32-step schema-matched replay and beaten by a cue-routed exact ridge; archive refits irrelevant; weak-cue margin survives: C-R7-2..C-R7-5, D-R7-1)
- [Q-R6-2] Re-test the R5 / R6 byte comparisons on streams longer than the replay / kNN capacity (e.g. E-B12's 30,720 rows): on the calib streams the 1 MiB budget never binds the retrieval / replay baselines (C-R6-7)
  (R7 status: run for E-B4 at 30,720 rows — at a binding 1 MiB budget replayL and routeL are equivalent and mech-layout's archive reaches 8-9 MiB: C-R7-6)
- [Q-R6-3] Should the R5 byte rule let larger budgets buy MLP width (ladder capped at 128) so that replay / DER++ can use 4-16 MiB, as ridge does?
- [Q-R6-4] crisp-posthoc100-schema keeps +0.021 over plain ridge but is equivalent to the schema-matched ridge at 4 MiB: is any CRISP gain left beyond its tensor encoder once the 100-nat threshold is pre-registered on fresh seeds?
- [Q-R7-1] Is mech-layout's weak-cue margin (C-R7-5) explained by outcome-informed assignment of training rows alone? A routeL variant whose training-time route assignment uses cue distance plus the per-route prediction residual (prediction still from the cue only) would isolate it; also tune every arm on hard_cue dev seeds (R7 reused the calib selections) and run ≥ 20 seeds
- [Q-R7-2] Can mech-layout keep its weak-cue behaviour without a raw archive that grows with the stream (C-R7-6: 8-9 MiB at 30,720 rows, behind 1 MiB baselines), e.g. with the archive capped at a fixed byte budget or replaced by per-version sufficient statistics?
- [Q-R7-3] routeL's cue-clustering threshold is fragile (tau 1.1 merges mechanisms in 18/40 dev episodes; tau 0.8 hurts under a noisy cue): would a merge test on per-route statistics, or a threshold set from the cue noise estimate, make one setting work on both presets?
