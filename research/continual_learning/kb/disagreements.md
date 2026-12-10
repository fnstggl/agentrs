# Disagreements (append-only)
- [D-RETG-1] "Null-space / orthogonal-projection updates (OWM, GPM, null-space ICL layers) give zero forgetting" vs RET-G: in IEEE arithmetic dense projections preserve protected outputs only to a tolerance that grows with the number of updates (E5: 3.6·10⁻¹⁶ → 2.1·10⁻¹⁵ over 200 steps), and projecting the gradient before Adam does not preserve them at all; only support-disjoint/isolated updates are bitwise — status: open, for adversarial review
- [D-RETG-2] DIRECTIVE Part 3 asks to "investigate 12-nines retention" as if it could be measured vs RET-G: it cannot be measured (≈3·10¹² independent distinct trials per model state); it can only be derived conditionally on premises whose violation probability is a hardware/software-verification property — status: open
- [D-LITC-1] OA paper: "online world model is immune to forgetting by construction with a proven regret bound under mild assumptions" vs LIT-C: the assumptions are not mild (A1 rules out novel-region visits, A2 needs non-negative state differences, A3 may force K=D) and the sparse update is block-coordinate, so non-forgetting is established exactly only for the dense FTL solve and otherwise empirically (6 tasks) — status: open, for theory team / adversarial review
- [D-LITC-2] LMC paper "LMC performs favorably without requiring task identities" vs official README configs for S-long/S-long30/OOD using --task_agnostic_test=0 — status: open; any CAM comparison must re-run with task_agnostic_test=1
- [D-LITC-3] L2P "task-agnostic at test" vs released code selecting prompts by majority vote over task-pure test batches (batchwise_prompt=True) and train-time task logit masking — status: open; per-sample (batch size 1) evaluation needed for a fair task-agnostic number
- [D-THEORY-1] DIRECTIVE §8 lists "project updates into protected null spaces" as a retention mechanism vs THEORY: Jacobian/gradient (OGD-type) null-space projection is only a first-order guarantee and can erase an old task completely (Ex 2.6, checks c05/c07); only layer-wise exact input-space constraints on the final displacement, linear-in-parameter models, or isolation give exact retention — status: open, for adversarial review (consistent with D-RETG-1)
- [D-THEORY-2] "Forgetting = drop relative to the old snapshot" (R[t,i] vs R[t_i,i]) vs THEORY: when ground truth can change, forgetting must be measured against the joint/Bayes reference under a declared drift model, otherwise correct revision is scored as forgetting (Thm 5.6) — status: open; proposal: report both
- [D-LITD-1] Nested Learning: "CMS design helps with continual learning; forgotten knowledge circles back from slower levels" (Behrouz et al. NeurIPS 2025, §7.1) vs LIT-D: informal argument, no bound, in-context evaluations only, and the authors' 2026 follow-up adds replay + distillation + growth for persistence (arXiv 2606.03979) — status: open; needs a cross-context/restart experiment
- [D-LITD-2] SDFT "enables a single model to accumulate multiple skills over time without performance regression" (Shenfeld et al. arXiv 2601.19897) vs Harrington et al. arXiv 2607.07847: SDFT/SDPO "degrade stable F1 sharply" on TemporalWiki and resist updating outdated knowledge — status: open; plausibly regime-dependent (skills from demonstrations vs discrete fact revision)
- [D-LITD-3] TTT layers as test-time memorisation/learning (Sun et al. 2024; Behrouz et al. 2025) vs "TTT with KV binding is secretly learned linear attention" (Liu et al. ICML 2026, arXiv 2602.21204) — status: open; irrelevant to the persistence verdict (state is reset either way)
- [D-LITD-4] awesome-continual-learning@4c46665 venues vs arXiv records: hypernetwork CL listed ICLR 2019 (arXiv: ICLR 2020); Lifelong Neural Predictive Coding listed NeurIPS 2022 (no venue on arXiv record) — status: resolved for this KB (arXiv/Crossref used; list venues not cited)
- [D-ICLMATH-1] Peng et al. 2023 (App. B.2): rehearsal bound holds "regardless of which samples we store" vs ICL-MATH: only for content-independent selection (random/reservoir); content-dependent selection breaks the i.i.d. uniform-convergence step — open for review (ICL_PAPER_NOTES §7.5)
- [D-ICLMATH-2] Peng et al. 2023 (App. F): the CMF basis update has no orthogonality-loss issue vs ICL-MATH: the single-pass projection loses orthogonality near the rank tolerance (C02f', 399 columns in R^50); re-orthogonalisation is required — resolved numerically, awaiting independent rerun
- [D-ICLMATH-3] Peng et al. 2023 (Sec 2.1): deciding whether the intersection of solution sets is empty is NP-hard even for simple polytopes (citing Tiwary 2008) vs ICL-MATH: for H- or V-polytopes this is LP feasibility (polynomial); Tiwary's hardness concerns computing intersection representations — Tiwary 2008 not fetched; needs verification by the literature team
- [D-ICLMATH-4] Common reading "projection methods (OGD/GPM/Adam-NSCL) implement ICL in deep nets" (paper Remark 3) vs ICL-MATH: they implement only a sound but incomplete inner approximation, and only if the final displacement (not the gradient) is projected — ICL_EXTENSIONS Thm E1.a/E3
- [D-B-1] Kirkpatrick et al. 2017/2018 (one EWC penalty per task, "empirically valid") vs Huszar 2018 (correct recursive Laplace = single penalty at latest mode; per-task penalties double-count) — theoretical point stands [THM-src]; empirical size of the difference not established in LIT-B's reading
- [D-B-2] GPM paper ("completely avoid forgetting (BWT=0.00)") vs LIT-B reading: result is multi-head Task-IL with test-time task ID, approximate (thresholded, 125-sample) bases and transductive BN in code; not a task-agnostic zero-forgetting result — open until rerun in single-head setting
- [D-B-3] Adam-NSCL paper (projection onto approximate null space of the uncentered covariance of all input features, Lemma 2 stability) vs official code (scaled projector, per-batch-mean covariance, BN running stats drift) — code-level fact [CODE]; effect on reported BWT unknown
- [D-B-4] O-LoRA paper (orthogonal LoRA subspaces minimise interference, squared penalty) vs code (L1 soft penalty, no projection) and LIT-B analysis (adapter-subspace orthogonality does not imply input-space non-interference) — open
- [D-B-5] Projection/constraint methods positioned as an alternative to replay (GPM, OGD) vs Hess et al. 2023 (should be complementary; but their pre-registered combination showed no clear consistent benefit) — open, testable in architecture C
- [D-IMPLN-1] kb/repos_C.jsonl (loss-of-plasticity entry) lists "next-layer bias += Σ w_out·f/(1-η^age) (mean-activation transfer)" as part of the CBP update vs IMPL-N: in gnt.py that line runs after test_features() zeroed mean_feature_act of the replaced units, so it adds 0 (and cbp_linear.py has no transfer at all) — status: open; settle with a 5-line runtime check of gnt.GnT on a toy net
- [D-A-1] Knoblauch et al. 2020 Thm 1 / Prop 3: optimal CL is NP-hard when SAT sets include polytopes, via deciding A∩B=∅ and "a simple application" of Tiwary 2008 vs LIT-A: Tiwary 2008 (abstract, author PDF) proves NP-hardness of computing facets/vertices of the intersection (mixed or V-representations), not of deciding emptiness, which for H-polytopes (their Example 1) is LP feasibility; supports D-ICLMATH-3. Tropical branch (Theobald 2006) unchecked — open, needs theory-team check
- [D-A-2] DS-AL (Zhuang et al. AAAI 2024): "We have theoretically demonstrated that the DS-AL achieves a phase-invariant property" vs LIT-A: Thm 1 covers only the main (C-RLS) stream; the compensation stream's targets depend on the phase-k main-stream weights (paper Eqs. 13-15; code analytic/DSAL.py:61-78@0afd6bf), so full-model phase invariance is empirical only — open, could be settled by a small registered experiment varying phase count on fixed features
- [D-AUD2-1] Superlearner docs "No loss of plasticity in six phases" (CONTINUAL.md:27, STATUS.md:57,134) vs logged probe loss 2.45→3.09 and rank 4.14→2.89 under naive training (continual_lifetime.json) — status: docs contradicted by own data; holds only for rehearsal/consolidation conditions.
- [D-AUD2-2] Crucible 5 SP-11.6c ReferenceLearner trained>frozen "4/4 seeds" (workstream L.json) vs earlier audit rerun "1/4" (CRUCIBLE5_AUDIT.md:540) — status: unresolved, raw log lost.
- [D-AUD2-3] Earlier C5 audit "16 unmerged c5c/w3b branches, nothing after Nov 27" vs origin/feat/crucible-5-recovered (79827475f) which merged all 18 w3b branches on Dec 6 — status: earlier audit stale.
- [D-AUD2-4] Superlearner STATUS.md:160 "written memory lowered success wherever it was tested" vs same-weights eval-time memory-on gains (47/44% vs 40/38%; PIT build 100% vs 50%) — status: doc overstates; training-with-memory did hurt (−25.4).
- [D-AUD2-5] CAM2_LIMITATIONS.md §3 "next-feature R² negative, reward R² near 0" vs CAM2_EXPERIMENTS.md §1 "next-feature R² 0.14–0.30, reward R² 0.62–0.74" — status: internal contradiction, raw logs absent.
- [D-AUD2-6] Correction to D-AUD2-1/D-AUD2-4 line anchors (superlearner/docs/STATUS.md has 85 lines): the plasticity claim is at STATUS.md:57 (and CONTINUAL.md:27); the memory claim is at STATUS.md:83 — status: anchors corrected, substance unchanged.
- [D-LITE-1] "High dimension gives exponential memory capacity" (Elhage et al. 2022 main text on exp(n) almost-orthogonal vectors; dense or modern Hopfield exponential capacity) vs "durable, retrievable information is linear in parameter bits" (Keeler 1988; Adler & Shavit; Hänni et al. App. B; 2–5 bits/param measured). — status: reconciled by LIT-E. The exponential results count representable or addressable states, or store patterns explicitly; they do not count information per parameter (lit/E_superposition_highdim_memory.md §0).
- [D-LITE-2] "Sparse updates in memory layers enable continual learning with less forgetting" (Berges et al. §6 hope; Lin et al. 2025: 11% vs 89% NQ drop) vs "sparse access by itself gives no structural protection" (code audit C-LITE-6; residual 11% forgetting). — status: open; needs an experiment with frozen addressing plus slot ownership to test exact invariance.
- [D-COORD-1] THEORY §4.6-4.7/c08: "naive P-form RLS governed by 1/λ, unusable in float32" (2.4e-2…23 rel. err) vs E-A1
  (results/E-A1/RESULTS.md): chunked, symmetrised Woodbury RLS-f32 ≤ 2.3e-4 up to κ=2e7, λ=1e-2. Status: OPEN —
  likely regime/implementation dependent (symmetrisation, per-sample vs block, λ); E-A1b planned.
- [D-ICL-1] Peng et al. 2023 App. F: the §3.2.2 update "is typically orthonormal up to machine accuracy" and avoids incremental-SVD's numerical issue vs ICL-IMPL E2/E1b: the literal single-projection update loses orthogonality completely at r*=64 (3/3 seeds) and every sequentially grown basis drifts multiplicatively out of the true span when novelty is incremental; Brand ISVD's orthogonality erodes only x7 over 10k updates. Status: OPEN until independently rerun (results/icl/E2.md, E1b.md).
- [D-IMPLW-1] "The online FTL world model is immune to forgetting by construction" (Liu et al. 2025 wording; IMPL-W read it in the arXiv HTML) vs IMPL-W: FTL equals joint ridge on all data (tested exact), so it cannot forget RELATIVE TO JOINT TRAINING, but per-task performance still drops when later data competes for finite features (control forgetting max 0.15-0.30, supervised T=1000 RFF500 max 0.157) and FTL cannot revise changed mechanisms (revision R2 0.32, Losse −0.12) — state "no forgetting relative to joint training, given stationarity and the feature map" — status: open
- [D-X3-1] Directive Architecture A/D target "equivalence to joint training on all historical samples" vs X3: under mechanism shift that target is provably wrong (T7); the target should be joint training *within each inferred latent cause* — open
- [D-X3-2] SF/GPI as the knowledge store for objective transfer vs X3: SFs are densely invalidated by mechanism shifts (T8); store mechanisms, derive SFs as caches — open
- [D-H3-1] "Superposition stores many models in otherwise unused capacity" (framing of Cheung et al. 2019) vs "keys never add exact capacity: exactly interference-free storage needs independent bound subspaces (sum r_s <= D, the null-space budget); random-key superposition only degrades gracefully and was never more accurate than an exact partition at equal D in H3's tests" — open; H3 position [THM-ours] proposals/H3/PROPOSAL.md Thm B2 + [EMP-ours] results/superpos.json; needs an independent rerun with gradient-trained superposed models at matched D.
- [D-H3-2] "Larger / deeper latent spaces raise durable exact memory" vs "for layer-wise exact protection depth adds nothing and width helps sub-linearly (≈ 0.35 × width at 512); parameter-free sparse routing is the lever (7.5×)" — open; H3 position [EMP-ours] proposals/H3/results/capacity/.
- [D-H2-1] "Sparse value-only updates of a memory layer give low forgetting" (Lin et al. 2025 [PP]) vs H2: without write masking, sparse value-only updates still forget once footprints overlap (value-only SGD final R² ≈ 0.6; exact sparse writes ≈ 0.75 on random facts) — status: different regimes (pretrained LM with TF-IDF slot selection vs synthetic streams); open. [line completed in session 2 from proposals/H2/PROPOSAL.md:792-795; the session-1 merge had truncated it]
- [D-H2-2] "More latent or addressing patterns ⇒ more durable memory" vs the H2 Corollary: durable bit-protected capacity is bounded by exclusively owned slots, and only generalisation can exceed it — status: needs independent review. [line completed in session 2 from proposals/H2/PROPOSAL.md:796-798; the session-1 merge had truncated it]
- [D-X1-1] Directive's hybrid "analytic heads + modular expansion (with routing)" vs X1 "analytic head over an append-only ledger of content-addressed sparse feature families, no learned router": X1 argues a learned router is itself a forgettable function, content addressing needs no task identity, and exact expansion requires either features silent on the past or backfill from the raw log (Prop 3), so the experience log is not optional for exact growth — open (Round 2)
- [D-H1-1] Directive Part 3 Q3/Q4 framing ("4k-65k-dim latent spaces without proportional growth of trainable parameters"; "sparse representations significantly increase representational capacity") vs H1 T3/E2: for fixed features + linear readout, durable capacity = rank <= D facts per output = trainable readout parameters / m (one stored real per parameter); sparse codes add addresses, not storable content, and k-of-D WTA sparsity *reduced* capacity at fixed D — status: proven for linear readouts over fixed features; open for learned / nonlinear readouts
- [D-R2PROT-1] H2 §10: "silent memory or disk corruption is *detected* by the locked-state digest" vs R2-PROT: the
  digest covers locked rows, address maps, signatures and sealed flags. It does not cover the unlocked sealed-bank
  values, the gate config or the signature function that protected reads depend on. Detection holds only for the
  hashed subset — status: open; fix proposed in §5.
- [D-R2PROT-2] H3 (C-H3-4, §4.3): "without keys, exact protection lost plasticity within 0–4 tasks because of the
  plasticity–retention duality" vs R2-PROT: at task 1 the new-task residual was still 0.49–0.67 at the hidden sites
  (cig). Projecting gradients as well as commits (`both`) learned task 1 to 0.88–1.00 where `disp` reached 0.29–0.45,
  with equal exactness. The early collapse is mostly caused by Adam's moments under commit-only projection. The
  duality binds later (C-R2PROT-11) — status: open; resolve by rerunning H3 streams with `both`.
- [D-R2PROT-3] H3 §7: "dense projection: measured drift ≤ 8e-13 … ≥ 3 orders of margin, an architectural property"
  vs R2-PROT: drift grows with the number and size of commits, especially in the saturated duality regime (B2: 1e-9
  after 5,000 futile commits on one site). The margin is empirical and horizon-dependent — status: open.
- [D-LITSYNTH-1] Status update for D-A-1 and D-ICLMATH-3: SETTLED in favour of LIT-A / ICL-MATH for the polytope branch (Tiwary 2008 body text: only representation-verification problems are NP-hard; emptiness is LP feasibility; Knoblauch's Example 1 is polynomial per task), and the tropical branch LIT-A left unchecked is valid but conditional (Theobald 2006 Thm 3.1/3.2(i): NP-complete only with an unbounded number of hypersurfaces; no model producing such SAT sets is given). Perfect-memory theorem unaffected — lit/CONSOLIDATED_REVIEW.md §4.2, C-LITSYNTH-1/2
- [D-LITSYNTH-2] Status update for D-LITE-2 (and D-H2-1): RECONCILED — "sparse updates reduce forgetting" (SMF 11 % vs 89 %; MEMOIR; Delta N-gram) and "sparse access gives no structural protection" (released code; residual 11 %) are both true; exact invariance requires frozen addressing/readout + ownership + no decay/momentum and was shown bitwise only in the lab's H2 at toy scale (C-H2-1), where it costs generalisation (C-H2-7); the LLM-scale exact version is untested (Q-LITSYNTH-4)
- [D-LITSYNTH-3] Status update for D-LITD-2: RECONCILED as regime-dependent — skill accumulation from demonstrations (SDFT) vs revision of discrete facts (Harrington et al.); retention of earlier parametric writes depends on later writes' data diversity (C-LITSYNTH-7)
- [D-LITSYNTH-4] Status update for D-LITD-1: still OPEN, sharpened — no cross-context/restart evaluation among 60 citers, no official code (C-LITSYNTH-5); grade U until the no-reset/restart ablation (Q-LITD-1) is run
- [D-LITSYNTH-5] Status update for D-LITC-1: RECONCILED — exact non-forgetting relative to joint ridge holds for the dense FTL solve (reproduced, C-IMPLW-7); the regret theorem's assumptions do not certify non-forgetting under task shift and the deep-model gap depends on visitation shift (C-IMPLW-9); sparse-vs-dense lag (Q-LITC-1) still unmeasured
- [D-LITSYNTH-6] Coordinator note: kb/disagreements.md lines for D-H2-1 and D-H2-2 are truncated after "vs H2: without" / "durable bit-protected"; the full text is in proposals/H2/PROPOSAL.md:792-798
- [D-R2NUM-1] X1: "cause 3 (moving hidden units) cannot be removed with any bounded additive state" vs R2-NUM: "true
  only in exact arithmetic over a continuum of inputs; on finite alphabets exact bounded states exist, and on bounded
  parameter regions ε-exact ones do; the operative obstruction is ε-rank growth with parameter dimension" — open
- [D-R2NUM-2] X1 G2/G3: "order-invariant, mergeable (CRDT), restart-safe" vs R2-NUM: "only to tolerance in IEEE
  float64 (float addition is not associative; w is not persisted; warm-start path dependence); bitwise only with
  canonical order, exact accumulation and persisted or cold-solved w" — open (resolvable by rewording + the O1 fixes)
- [D-R2NUM-3] H1: "exact joint equivalence for every exact variant (≤ 5e-11), bit-identical persistence for all nine
  learners" vs R2-NUM: "tolerance equality (sparse-CG is certified-approximate, not exact); bit identity is a property
  of (state, binary, thread count, batching), not of the state; protected W is not persisted" — open (resolvable by
  rewording + persisting protected W)
- [D-BENCH-1] "Exact cumulative (FTL / ridge) learning never forgets relative to joint training" (IMPL-W, X1) vs
  BENCH dev evidence that the exact joint optimum on fixed features loses old capabilities under capacity pressure
  (C-BENCH-3) and loses plasticity at long horizons (C-BENCH-4) and in few-shot adaptation (C-BENCH-5) — status: not a
  contradiction of the joint-equivalence theorem, a disagreement about what it implies for retention and plasticity;
  to be settled on sealed seeds with the screened survivors.
- [D-R2ROUTE-1] X3 (§6.6, C-X3-10): "seed 0 ends with exactly 18 = true mechanism count; growth tracks mechanisms" vs R2-ROUTE (C-R2ROUTE-4): the count matches by coincidence (one never-separated true mechanism, one duplicate), so module count is not evidence of correct mechanism identification. Mapping versions to mechanisms must be reported — open.
- [D-R2ROUTE-2] X3 (§1 Q2, §2.4): "merges are reversible via the archive" vs R2-ROUTE: no code path re-splits a version. Incorrect reuse via switch (C-R2ROUTE-4) and sub-threshold revisions (C-R2ROUTE-7) leave no archive entry, so reversibility holds only with the raw evidence log and a not-yet-implemented re-split rule — open.
- [D-R2ROUTE-3] H3 (§4.3, C-H3-10): "kns-ridge-m2 beats replay at matched memory on permuted digits (0.741 vs 0.585)" vs R2-ROUTE (C-R2ROUTE-14): the match excluded the 10.5 MB router; at equal total persistent bytes, replay is 0.756 vs 0.741 (3 seeds, paired) — open; needs the coordinator's ruling on which bytes count (router statistics vs raw samples).
- [D-R2ROUTE-4] H3 (Thm A3 consequence, C-H3-4, §4.3): "the A3 duality, not the nullity, binds first; new inputs in the protected span cannot be learned" vs R2-ROUTE (C-R2ROUTE-15): with an exact closed-form admissible update the same residual energy (0.11) suffices to learn new tasks at ≥ 0.99, and plasticity ends when the nullity budget is spent. The observed collapse is an optimiser / step-budget effect, and the duality governs off-probe forgetting — open; needs an all-layer rerun (Q-R2ROUTE-5).
- [D-THEORYR2-1] X3 App. A: T4 holds "under A5" vs THEORY-R2: the proof needs Bayesian well-specification, and under A5 as stated (frequentist) the bound fails by 16×–11,800× at τ = 10 — open (X3 authors not running; settled numerically unless X3 restates A5 as Bayesian)
- [D-THEORYR2-2] H2 capacity corollary ("capacity set by exclusively owned parameters; addressing patterns irrelevant") vs THEORY-R2 (exclusive ownership is not necessary for exact real-valued retention up to N; decisions exceed one fact per parameter; bits bound must count signatures and lock bitmaps) — related to D-H2-2, D-H3-1/2, D-LITE-1; open
- [D-THEORYR2-3] X2 §0/Q2 ("additive + exact + bounded ⇒ log-linear in a fixed statistic, by PKD") vs THEORY-R2 (false for general monoids; not sufficient for conditional models; the conditional criterion is finite span of the log-partition family) — open
- [D-THEORYR2-4] X1 summary ("trainable hidden units cannot have a bounded exact additive state") vs THEORY-R2 (polynomial-activation networks can) — open; agreement that non-polynomial activations cannot
- [D-THEORYR2-5] H3 A7 ("silent birth impossible when the protected span is full; growth linear in the protected count") vs THEORY-R2 / FT Prop 2.9 / ICL Q3.4 (ReLU silence is an inequality; growth per novel region) — open
- [D-THEORYR2-6] Brief: forgetting phenomena mapped one-to-one to families A–H vs THEORY-R2: the natural structure is an incidence matrix; the bijection in TX §3.1 marks two pairs as forced (G ↔ statistical revision weak; E defines both retrieval failure and destruction) — methodological, open
- [D-R2CAP-1] X2 §0 "LACE grows with the number of mechanisms × cells, not with experience or tasks" vs R2-CAP: true
  for the active model and, for the candidate statistic, only on schemas whose dictionary saturates and without
  ledger or forks; on continuous / identifier schemas the candidate statistic grows with experience and exceeds the raw
  data 20–70× at n = 3·10^5 (up to ≈ 1,000× early), and with promotion the ledger grows linearly and sleep compute super-quadratically — open; decide
  with the everything-counted, schema-scaled experiment of §4 (E-CAP-X2).
- [D-R2CAP-2] H1 §8.3 "fixed-router block memory as the protected store (the only 'forgetting impossible' mechanism)"
  vs R2-CAP: the guarantee is real but covers only frozen cells; per byte a plain / fingerprint hash map stores 4–150×
  more facts with the same bitwise retention and no rejection of new data, unprotected facts saturate (e 0.70), and
  task-level protection freezes the memory after ≈ 4 tasks — open; decide with E-CAP-H1 (§4).
- [D-R2CAP-3] H1.d "sparsity k cannot raise capacity; k-of-D WTA sparsity lowered it" vs R2-CAP: sparsity neither raises
  nor lowers the rank bound; H1's unbalanced winner selection lowered it (balanced k = 8 codes reach 1.0 D) — resolved
  by check 3 unless H1 shows a balanced sparse code below D.
- [D-REPRO1-1] results/icl/E1b.md (float32 span-gram: err 0.65 / 2.5, retention 2.1 / 9.5) vs a rerun of the committed builder code (err 0.037 / 0.84, retention 0.12 / 4.9, seeds 0-2): paper.py was modified (S accumulated in float64) at 11:19:10 UTC after E1b.json (11:06:28) and both were committed together in eee3751b3 — status: OPEN, the result file should be regenerated or annotated by its owner; conclusion "re-anchoring fails in float32" unaffected
- [D-REPRO1-2] H1 "exact joint equivalence for every exact variant (<= 5e-11)" (proposals/H1/PROPOSAL.md:18) vs REPRO-1: an independent dual (Gram-form) exact learner with N = 576 > D = 256 and lam = 1e-3 matches joint ridge only to 3.3e-9 (lam 1e-2: 3.1e-10) because ZZ^T + lam I is ill-conditioned when rank Z < N; the tolerance is a property of form and conditioning, not of the method — status: OPEN (scope note; the builder's own variants stay <= 5e-11 on old and new seeds)
- [D-REPRO1-3] C-ICL-8 "the ICL width equals the intrinsic rank of the inputs (r*+1 with bias) independent of the number of tasks" vs the builder's own results/icl/E4.md late-novelty row (ICL span final width 50 = r*+2 for r* = 48 with bias, 6/6 seeds incl. REPRO-1 rerun seeds 11-13): width = intrinsic rank only while no spurious direction is accepted (C-ICL-6) — status: OPEN, narrow C-ICL-8 to non-late streams or to re-anchored/conservative-threshold variants (REPRO-1 independent: 48/48 exact with a sqrt(eps) threshold)
- [D-REPRO1-4] H2 "895,063 re-evaluations, 0 failures, one-sided 95% upper bound 3.35e-6 per evaluation" (proposals/H2/PROPOSAL.md:388) read as a reliability estimate vs REPRO-1: the evaluations are repeated checks of the same few thousand probes at a handful of checkpoints (subsampled, e.g. 20,000 of 97,588 probes per check in E1), not independent trials; REPRO-1's own 7.1 M re-evaluations do not license a 4.2e-7 bound either. The integrity guarantee is Theorem 1 (structural) under OC1-OC5 — status: interpretation; propose citing the count only as a structural-check count
- [D-REPRO1-5] D-ICL-1 / D-ICLMATH-2 (Peng et al. App. F "no orthogonality issue" vs ICL-IMPL / ICL-MATH): independently reproduced by REPRO-1 (single-projection CMF collapses to 128 columns with ||K^T K - I||_2 = 64.0 in 9/12 runs at r* = 64; builder rerun 6/6) — status: propose RESOLVED in favour of ICL-IMPL / ICL-MATH; note that the threshold also matters (2 projections + plain machine threshold: 1/12 spurious)
- [D-REPRO1-6] D-RETG-1 (do dense null-space / projection updates give zero forgetting?): REPRO-1 shows layer-wise committed-displacement projection is exact in exact rational arithmetic (20/20) but in float64 only tolerance-exact (<= 1e-12, 0 bitwise rows except untouched ones), and only on the stored protected inputs (off-probe 0.15-0.84) — status: propose RESOLVED as "exact in R, tolerance in IEEE, stored samples only"; bitwise requires axis-aligned (slot) protection (H3 part 3 rerun: slot 0.0 deviation, all rows bitwise)
- [D-R2CAUSAL-1] X2 §7.1: "a commutative, integer-exact fold makes order invariance automatic" vs R2-CAUSAL: this is
  true only for a fixed partition of evidence. ForkLACE's partition (its contexts, i.e. its believed mechanisms) is
  a greedy online decision and is not order-invariant (see C-R2CAUSAL-5) — open
- [D-R2CAUSAL-2] X3: the library holds "causal mechanisms" and its planning bound (T6) holds for every objective vs
  R2-CAUSAL: the modules are evidence-selected predictive conditionals. They are causal only under causal
  sufficiency, exogenous actions and overlap (MechWorld's construction). With a hidden common cause and the agent's
  own state-dependent policy, 2–3 of 6 variables get spurious parents and do-R² falls 0.14–0.21 below predictive
  R², so T6's ε_j (which must hold under the planner's interventions) is not small (C-R2CAUSAL-6) — open
- [D-R2CAUSAL-3] X3 T4/T5: allocation is controlled and the learned count tracks Σ_j M_j vs R2-CAUSAL: the T4 null
  excludes reliability changes and drift. A noise-scale jump spawns a duplicate version (3/3 seeds), and drift is
  versioned as a chain of 2–4 never-recurring versions (C-R2CAUSAL-7). A count equal to the true count is therefore
  evidence of recovery only when non-stationarity consists of abrupt, noise-stationary regimes — open
- [D-R2CAUSAL-4] X3 §6.6–6.7: P1 supported, seed 0 ends with exactly the true number of mechanisms vs R2-CAUSAL: that
  run's library merges two distinguishable mechanisms and duplicates another (C-R2CAUSAL-9). P4 (≥ 0.8 of oracle)
  holds without the privileged identification window on seed 0 (0.85) but not on seed 1 (0.58) (C-R2CAUSAL-8) — open
- [D-REPRO2-1] "LACE shows zero forgetting on compositional streams" (X2 PROPOSAL E2, C-X2-5/6) vs REPRO-2: the zero holds only when the dictionary order matches the mechanism order and the model class is exact; it is a ceiling result (final accuracy 1.000 everywhere); with a mismatched order in either direction measured forgetting is 1.6-2.9 pp mean / 11-14 pp worst (directive thresholds 0.5 / 2 pp) — status: open; X2's own A2 already reports the k = 3 / order-4 case, REPRO-2 adds the k = 2 case and an independent code path
- [D-REPRO2-2] "0.93 zero-shot planning on unseen objective x unseen combination" (C-X3-13) vs REPRO-2: reproduced only with an evaluator-segmented clean identification window; boundary-free identification lowers it (online 0.81) or collapses it (window straddling a context change 0.15) — status: open; next step is a VFML evaluation where identification uses only the agent's own unsegmented history
- [D-REPRO2-4] "Mechanism count correlates with independent mechanisms rather than task variants" (C-IMPLW-4, DIRECTIVE §5.6) vs REPRO-2: reproduced only with task boundaries as allocation units; with 64-sample chunks the same learner allocates 83.2 modules for 44.4 true pairs (1.9x) — status: open; growth claims must be re-tested task-free
- [D-REPRO2-3] C-IMPLN-6 "rehearsal (200 samples): replay 0.646 ± 0.065" on cls vs REPRO-2 fresh seeds 3, 4: 0.474, 0.419 (builder code; 5-seed 0.566 [0.426, 0.705]) — the 3-seed interval understated seed variance — status: open (more seeds needed before replay is used as a reference number on cls)
- [D-EVALX-1] "Chance" for forward transfer on class-incremental capabilities: evalx uses the majority-class rate of
  the capability's sealed labels (a learner that knew the label subset); an untrained single-head learner cannot
  reach it, so forward_transfer_vs_chance is negative by construction (−0.54 on CI-gauss). Alternative: 1/n_classes
  over the whole head. — open; evalx reports both vs-chance and vs-fresh.
- [D-SYNVCEN-1] DIRECTIVE §23 ladder (V0 … V6 as cumulative additions) vs SYN-VCEN: insert a substrate rung V0+
  (structured registry + evidence-optimal priors), because the predicted gains on E-B1/E-B3/E-B8 are substrate
  effects that would otherwise be credited to versioning. Gate V2, V4, V5, V6 by pre-registered criteria; they are
  predicted not to be worth their complexity on the current bench — open; decided by NW1-NW7 (DESIGN §5.13)
- [D-SYNVCEN-2] R2-CAUSAL (C-R2CAUSAL-7: a σ × 3 noise jump spawns a duplicate version in X3, 3/3 seeds) vs SYN-VCEN
  checks (0 duplicates in a simplified NIG operator with learned noise posterior, τ = 10, persistence 2, all arms,
  3 seeds) — open; the failure is operator-specific; re-test X3's and VCEN's operators side by side on E-B6-style
  streams
- [D-SYNVCEN-3] DIRECTIVE §15 six-step protocol (always check reliability and drift before allocating) vs SYN-VCEN §9:
  on synthetic streams the extra hypotheses added no measured benefit. An accumulating drift hypothesis contaminated
  versions (C-SYNVCEN-6). The simplest rule surviving the controls should be the default, with reliability/drift as
  ablations — open
- [D-REHABB-1] REHAB-A INTERFACE v1: "there is no other write path in the research copy" vs CAM-REHAB-B6: true for
  parameters, not for learned non-parameter state (LCL authority state, anchors, agent RNG) — open, for REHAB-A
- [D-REHABB-2] Reading of the audit: near-zero-information per-decision steps are "learning on degenerate targets"
  (implicitly harmful) vs CAM-REHAB-B2: in the copy they are weakly beneficial per update but inefficient (68% of step
  length for about a quarter of the held-out improvement) and they drive the stable-rank decline — research-copy result;
  live scale untested
- [D-SYNMECH-1] X3 (§2.4): spawn when a fresh version beats the *active version* by τ_new. Versus SYN-MECH:
  reliability changes, drift and heavy tails all make the active version's sequential predictor lose log-loss, so
  raising τ cannot fix the T4 failures. The nuisance alternatives must enter the null (C-SYNMECH-2). Open; evidence in
  DESIGN.md §5.9.
- [D-SYNMECH-2] Directive §15 "Applicable context model" read as a separate classifier. Versus SYN-MECH: it should be
  an *emission* model per template (cue/code likelihood + input support), combined with the history filter by Bayes'
  rule. A separately trained router re-creates the boundary-trained task classifier that R2-ROUTE found in H3. Open.
- [D-SYNMECH-3] X3 / R2 usage: "causal mechanism" for evidence-selected parent sets. Versus SYN-MECH: for planning, the
  relevant notion is interventional validity with respect to the agent's own actions (C-SYNMECH-4), which needs no
  structural causal claims. Structural edges must carry identification labels (do-identified / invariance-supported
  / predictive-only). Open.
- [D-SYNSIMPLE-1] DIRECTIVE §36 ("do not prematurely settle for replay … investigate these as components and
  baselines") vs the Round-2 evidence (byte-matched replay ≥ kns-ridge-m2; replay ≥ dense ridge on E-B12). Position
  SYN-SIMPLE: replay plus an exact gated readout is the matched-memory reference that every complex design must beat
  outside the places §5 pre-registers as REX losses. A design that does not beat it there has not shown that its
  complexity pays — open until Round 5.
- [D-SYNSIMPLE-2] Exact protection placement: projection of encoder updates (H3, RES-F "both") vs equality-
  constrained exact readout over a version-pinned encoder (REX G4). Position SYN-SIMPLE: the readout constraint costs
  |P| of D dimensions and no encoder plasticity, with the same finite-sample scope — open (prediction P3e).
- [D-SYNSIMPLE-3] DER++-style stored-logit distillation as a default ingredient vs evidence in this lab (DER++ ≤ ER
  on both sanity streams, untuned). Position SYN-SIMPLE: ablation only (prediction PX2) — open.
- [D-R2GEN-1] X1 ("exactness buys uniform retention: lowest worst-task error and forgetting") vs R2-GEN ("uniform
  retention of the memorised support; off-support and on novel combinations X1's own untuned MLP + replay retains
  capability better, C-R2GEN-1/2") — open; decisive test E-GEN-X1 (R2-GEN_on_X1 §4).
- [D-R2GEN-2] H2 ("generalisation in a slot memory is slot sharing, protection is freezing shared slots: a structural
  conflict; learned frozen addressing is the route forward") vs R2-GEN ("the binding constraint on these streams is the
  local lookup function class, not protection: even unprotected, exactly solved PSM features reach 0.43 vs 0.79, and an
  oracle-learned frozen map still loses to the representation it came from", C-R2GEN-6/7) — open; partial agreement
  that protection and sharing conflict (C-R2GEN-7 local-write arm).
- [D-SYNWILD-1] Shared evidence should be deployed at the joint optimum (X1 G1, H1 T1, VCEN Component B) vs deployed under region certificates over exact evidence, with growth when they bind (CRISP) — status: open; SYN-WILD check: certificates win on E-B7 retention (bitwise vs forgetting 0.86-1.96) but lose on the compatible E-B3 stream (pooled W0 better), so the decision rule (when to pool) is the open part.
- [D-SYNWILD-2] Bayesian credible bands (protect what the evidence established) vs metric-aware bands (protect up to the acceptance tolerance) as the certificate tolerance — status: CRISP-0 evidence against pure Bayesian bands under misspecification (C-SYNWILD-7); metric-aware bands tested only post hoc.
- [D-REHABA-1] Audit §10 hypothesis "the stable-rank decline is produced by thousands of updates on a near-constant
  target" vs CAM-REHAB-A1: the decline is as large with informative targets (0.35 vs 0.31 of initial) and REHAB-B
  finds it tracks the number of AdamW steps — the near-constant target is not necessary; dormant units, however, appear
  only with near-zero targets — open (research scale only)
- [D-RESG-1] X1 §0 / G1 present exact backfill as the route to "no forgetting beyond joint training" vs RES-G E-B7: exact backfill = joint training exactly, and joint training on dense shared features is what forgets (0.46-1.74); the retention came from support locality (certified gated features), not from exactness — status: open; both statements are consistent (X1 F8 already says exactness is relative to the ledger), the disagreement is about which property the architecture should optimise.
- [D-EA1B-1] Resolution of D-COORD-1 (THEORY §4.3 / c08 "never use the P-form in float32" vs E-A1 "chunked re-symmetrised Woodbury RLS float32 ≤ 2.3e-4"): both measurements reproduce exactly and both are correct in their own regime. The c08 failure is caused by λ = 1e-12 (ρ ≈ 1e12), amplified by the absence of re-symmetrisation; it is not a property of the inverse form. THEORY's statement "governed by 1/λ, not by κ(A_N)" is confirmed; its recommendation should be narrowed from "never use the P-form in float32" to "never use the un-symmetrised P-form in float32, and not at all when λ ≪ E‖z‖² (ρ ≳ 1e6); prefer square-root or information form there". — resolved by E-A1b [EMP-ours] (pre-registered verdict rule: E4 confirmed, E1 refuted); THEORY team to confirm wording.
- [D-RESF-1] H3 (C-H3-4, §4.3): "without keys exact protection lost plasticity within 0–4 tasks because of the
  plasticity–retention duality" vs RES-F (C-RESF-1, C-RESF-4, extending R2-PROT D-R2PROT-2 to the 100-task streams):
  - the early collapse is mostly the committed-only operator: 'both' raises just-trained accuracy of nsp-probe-m2
    from 0.07 to 0.52 (cig) and from 0.38 to 0.84 (perm) at equal exactness;
  - the duality binds late (gradient energy kept 0.02–0.22 at the last task) and shows as forgetting.
- [D-RESF-2] DIRECTIVE §18 hypothesis "a closed-form admissible step on the head plus projected steps below should
  dominate projected optimisation" vs RES-F (C-RESF-11): on E-B3 it acquires equally but forgets far more on fresh
  samples. The minimum-norm admissible update concentrates on the residual directions that old inputs share. Status:
  open. The evidence comes from one benchmark at 16 anchors per task.
- [D-ADVFAIR-1] SYN-SIMPLE (C-SYNSIMPLE-10): an exact gated readout cuts forgetting 3–10× "at equal persistent bytes"
  vs ADV-FAIR: of the four cited cases, comp was at 1.65× bytes (4.7× at equal bytes, with lower final and
  acquisition); E-B4 at 1 MiB and E-B12 at 4 MiB (base E-B4, 2,560 rows) are memory-unconstrained for both learners,
  and on E-B4 the ratio is confounded by 3.6× lower acquisition (0.122 vs 0.439); only E-B8 h1000 (binding budget,
  acquisition 0.824 vs 0.853, forgetting 0.014 vs 0.038) supports it — open (Round-5 experiment in
  ADV-FAIR_on_REX.md §5)
- [D-ADVFAIR-2] SYN-VCEN (P4.4): "V1 − V0+ ≥ 0.15: versioning carries E-B4" vs ADV-FAIR: V0+ as specified has no cue
  family on E-B4, so P4.4 measures cue vs no cue; a cue-aware static per-slot ridge reaches novel_comp 0.617 at VCEN-scale
  bytes — open (compare V1 with B-RF-L at matched bytes)
- [D-ADVFAIR-3] SYN-VCEN / SYN-SIMPLE (E-B6 predictions vs replay and γ = 1 ridge) vs ADV-FAIR: the registered E-B6
  manifest's discounted ridge matches both designs' current-regime scores; only savings separates them — open
- [D-ADVCAM-1] SYN-MECH §7.5: `mech` ≥ `cam_live` + 0.25 and ≥ `parametric` + 0.15 on REHAB-A's world is the
  item-10 test vs ADV-CAM: that contrast is confounded by authority (betting gate withheld +0.55 of cam_live's own
  improvement in REHAB-A A2), omits retrieval (which matched parametric), is under-powered at 5 seeds (paired sd ≈ 0.31)
  and runs in VMWM's own model class — open
- [D-ADVCAM-2] SYN-WILD §7.3: CRISP's region ledger is a persistent lineage-wide retention baseline that can replace
  anchors in the promotion gate vs ADV-CAM: certificates are relative to the last certification (G3), so data that
  pass the kappa*sigma test (any binary label at p near 1/2) re-certify a region; slow destructive revision or labelling
  faults pass every certificate, and REHAB-B's LineageGate (historical best) must stay in front — open
- [D-ADVMATH-1] SYN-VCEN: "Do not version what you cannot route" is a corollary of RI Cor R1.2/R1.3 [THM-ours] vs
  ADV-MATH: it is a design heuristic; pooling destroys recoverable knowledge if a distinguishing channel appears later
  (C6), and as specified (R-a/R-b) it neither blocks unroutable versions (C2c, C3) nor guarantees routability (C2a, b) —
  open
- [D-ADVMATH-2] SYN-VCEN: G1.4 sealed versions recoverable within β = 0 vs ADV-MATH: selecting the right snapshot among
  O(M log n) needs β = O(B² log(N/δ)/ε²) labelled samples; β = 0 is an oracle choice — open
- [D-ADVMATH-3] SYN-MECH: "action dithering keeps S4 and positivity true by construction" vs ADV-MATH: perturbation
  dithering of a confounded base action stays confounded (V6); only replacement or IV on the logged perturbation works
  — open
- [D-RESE-1] R2-CAUSAL (X3 well-specified world: Student-t(3) noise of the same variance -> no false spawns) vs
  R2-ROUTE / THEORY-R2 (heavy tails break T4): RES-E-CAL reconciles both — X3's false spawns under heavy tails appear
  when the noise scale is comparable to or larger than its tuned noise prior / approximation error (10.2 spawns per
  3000 rows with sd 0.2; also 20 with Gaussian sd 0.2), not when the noise is small relative to them — reconciled
  (scale-dependent), [EMP-ours] RES-E-CAL
- [D-ADVEMP-1] SYN-SIMPLE: "the gate keeps the better of v and v+1; a replay-trained encoder can be worse than its random initialisation, so the gate is needed" vs ADV-EMP: the gate's decisions agree with the true improvement sign in 21-92% of attempts and rejected 40-100% improving candidates; on a stationary world the gate-off trajectory ends at or above the gated one at every archive size (0.767 vs 0.655 at n/M = 133; +0.005-0.013 at n/M ≤ 33), while on an early capability with its own function the gate partially protects it (−1.00 vs −2.70 mean R², both below v0) — status: open; decisive test = arms (a)-(c) of ADV-EMP_on_REX.md §5.
- [D-ADVEMP-2] SYN-WILD: "region, not sample, is the unit of protection; a certified region covers fresh draws of the capability that built it" vs ADV-EMP: the protected unit is the box; on E-B7 with r2 = 1.1 the designers' own fresh phase-1 inputs outside the boxes are overwritten by dilated phase-2 gates (forgetting 0.69-1.16) while all certificates hold — status: open; decisive test = the r2 sweep in ADV-EMP_on_CRISP.md §5.
- [D-IMPLA-1] ADV-MATH O1(ii): routability must use "the mode's actual prior" (independent mode: usage counts, so a
  freshly spawned version needs D_B >= log(1/eps) + 1/2 log(n_old/n_new)) vs IMPL-A observation: the usage prior AT
  SPAWN TIME is not the steady-state query prior of a recurring regime, and the corrected rule blocks most spawns on
  E-B4 schema-free (23-42 blocked events per slot, dev s0, final code); IMPL-A implements ADV-MATH's form (plus a blocked-row
  buffer that lets later evidence raise the candidate's usage) and offers `routability="off"` — open; EVAL-P5's arms
  decide.
- [D-IMPLB-1] certgate's base: the brief says "an exact RF-ridge base"; RES-G's E-B7 arm (the configuration the brief
  points to) uses the affine declared map, and with an RF base the certificate mechanism is inert on E-B7 (C-IMPLB-4).
  IMPL-B put base ∈ {affine, rf} into the 8-configuration grid (R5-DEC-2: per-family choices inside the 8, selected on
  dev seeds) instead of fixing either — open for the coordinator / EVAL-P5.
- [D-IMPLB-2] DESIGN §6 builds CRISP on Component B (`LinearEvidence`: evidence ids, de-duplication, retraction);
  IMPL-B built CRISP-lite on plain float64 statistics like the prototype, so the port is bitwise-checkable against
  CRISP-0c and stores no per-event ledger (G6) — at the price of no evidence-level de-duplication or retraction.
  Status: open (no Round-5 family replays or retracts evidence).
- [D-REHABVERIFY-1] cam_rehab/B/RESULTS.md:71-72 and brief headline "lineage gate ... 0 false blocks" vs REHAB-VERIFY fresh seeds 3-5: 2/5 non-degraded attempts blocked in the aggressive condition, and false-block rates 0.51-0.58 in default / destructive lineages (vs CAM 0.23-0.26) — status: OPEN; propose restating as "0 degraded admitted (0/76) at the price of blocking about half of non-degraded checkpoints outside aggressive learning; zero false blocks only in the frozen control"
- [D-REHABVERIFY-2] cam_rehab/B/RESULTS.md:40 "gate_info ... final KL unchanged" vs REHAB-VERIFY: fresh seeds 3/3 worse (+0.0003, +0.0044, +0.0075), pooled +0.0019 [-0.0008, 0.0046] (6/8 worse) — status: OPEN; propose "no detected loss; cost < ~8 % of the learning gain not excluded (n = 8)"
- [D-REHABVERIFY-3] cam_rehab/B/RESULTS.md:68 "the per-run gate replica reproduces 9/9 live decisions" vs REHAB-VERIFY: 6 trivially (no baseline), 2 by the rule, 1 injected — status: interpretation; propose citing "2/2 non-trivial retention refusals reproduced"
- [D-REHABVERIFY-5] cam_rehab/A/RESULTS.md:10-12, 116-137 (parametric +0.94 over frozen, = retrieval, combined adds nothing, betting gate withholds +0.55; development seeds 0-4) vs REHAB-VERIFY fresh seeds 5-9 with the builder's code: +0.34 over frozen, worse than retrieval (-0.30 [-0.56, -0.03]), combined > parametric (+0.19 [0.07, 0.31]), withheld +0.08 [-0.06, 0.22] — status: OPEN; propose reporting pooled 10-seed values with raw-return effects and stating "parametric <= retrieval; combined = retrieval; withholding depends on how often the betting test grants authority"
- [D-REHABVERIFY-6] cam_rehab/A/RESULTS.md:203, 219 "removing [the trunk] costs -0.46 [-0.54, -0.37] return" (n = 3, t with 2 df) vs REHAB-VERIFY fresh seeds 3-5: -0.26 [-1.10, 0.58]; pooled n = 6 -0.36 [-0.61, -0.11] — status: OPEN; propose the pooled value and noting that n = 3 contrasts cannot reach exact significance
- [D-REHABVERIFY-4] cam_rehab/A/RESULTS.md:61,79 "every granted first promotion after a warm start would have been refused with a carried baseline" read as evidence of forgetting vs REHAB-VERIFY: about half of these refusals are argmax noise of the copy's agreement metric (simplification 9) — status: interpretation; the statement about CAM's gate stands
- [D-REHABC-1] REHAB-A A2 / RESULTS §2: "parametric equals kNN retrieval" vs CAM-REHAB-C1 (20 families incl. 15 new):
  kNN retrieval is better than existing CAM's executed and full-authority policies on markov — agrees with
  REHAB-VERIFY's fresh-family rerun; settled against A2's statement.
- [D-REHABC-2] SYN-MECH §7: "C0 measures whether CAM's typed fields show recurring mechanism versions" vs
  CAM-REHAB-C0: the label-free statistic fires on stationary worlds; as operationalised it does not discriminate — open.
- [D-RCV-1] REHAB-C: mech passes Level 6, i.e. "learned state causally improves verified returns beyond memory-only
  retrieval" (recurring, delayed) vs REHAB-C-VERIFY: on delayed the advantage is the goal parse + planner (global
  linear ridge = mech; a memory-only transition store passes the same criterion); on recurring versioned statistics
  are needed but only in combination with the goal parse; on markov the planner loses to retrieval — status: open,
  evidence CAM-REHAB-VC1 / VC3
- [D-RCV-2] REHAB-C (tasks.py docstring, test_family_label_withheld_and_regime_silent): the regime is identifiable only
  from history vs REHAB-C-VERIFY: evaluation episode ids carry the regime label; training ids encode it via the counter —
  status: open (no arm exploits it; fix proposed)
- [D-RCV-3] REHAB-C methods: the operator governs ALL learned state vs REHAB-C-VERIFY: context / retrieval memories,
  experience store and archive contents of the rehab arm are outside the seal — status: open
- [D-RCV-4] CAM-REHAB-C2 manifest: MSD exponent from |theta_{1+m} - theta_1|^2 vs analyze_c2.py: time-averaged MSD over
  origins (1.33 vs 0.86 for sparse cam_live) — status: open (verdict unaffected; deviation not recorded)
- [D-R6-1] SYN-VCEN's falsifier F2 ("the gain is the declared schema, not the operator", P4.8 / P12.3) vs the RES-E mech-layout arm's R5 advantage on E-B4 — status: R6 supports F2 for every E-B3 candidate (the schema-matched ridge ties or beats them) and mostly for E-B4 (the schema-matched replay closes ~86% of the gap), but a significant residual advantage of mech-layout (+0.028 [0.016, 0.040]) remains on E-B4
- [D-R6-2] R5 screening reading "CRISP-schema / VCEN V1 / VCEN V0+-schema beat exact ridge on E-B3" vs R6 — status: resolved against the R5 reading at matched bytes (ridge given the candidate's measured budget ties or wins), except crisp-posthoc100-schema vs plain ridge (+0.021, post-hoc rule; tie with the schema-matched ridge)
- [D-R6-3] Matched-budget rule for candidates smaller than 1 MiB (brief: next of {2, 4, 8, 16} MiB, which only enlarges the baselines) vs candidate-matched sub-MiB budgets (R6 D-R6-DEV-3) — status: both run on E-B7; no effect (kNN stores the whole stream at 128 KiB); the rule matters only on streams where the budget binds
- [D-R7-1] R6 reading of D-R6-1 ("a significant residual advantage of mech-layout remains on E-B4") vs R7 — status: on the calib cue the residual is real (+0.025 pooled, n 50) but not specific to the mechanism learner: a 32-step schema-matched replay ties it and a constant-memory cue-routed ridge beats it (+0.022); SYN-VCEN F2 ("the gain is the declared schema, not the operator") holds on calib. It does NOT hold under a weak cue, where mech-layout beats every schema-matched baseline tried (+0.031 to +0.096, n 10, calib-tuned baselines)
