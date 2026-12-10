# RD literature synthesis: can a continual learner keep improving its features while its head stays exact?

Team RD, 2026-12-10.

**Sources.** Three RD literature readers read the primary sources (arXiv / OpenReview / CVF HTML, appendices) and the
official code (raw files on GitHub) for the papers below.
* Equations were transcribed through a page summariser and then spot-checked against the code. Code line numbers are
  approximate.
* Cascade-Correlation was read from Fahlman's own Lisp code (`cascor1.cl`), because the paper PDF was not extractable.
* Items the readers could not verify are marked [unverified].
* I did not re-read every source myself. The numbers below are the readers' transcriptions.

Frame used throughout: y = W φ_θ(x). Knowledge can live in three places:
1. θ (the representation);
2. the head state (W, or the statistics S = Σφφᵀ, B = Σφyᵀ);
3. stored data (raw, latent, or synthetic).

Every method below is a choice about which of these may change and how the others are kept consistent with it.
THEORY.md (RD-1 … RD-6) gives the exact conditions referred to here.

---------------------------------------------------------------------------------------------------------------------

## Part A. The eleven questions, per key paper

Q1 problem solved · Q2 persistent state · Q3 assumptions · Q4 inference-time information · Q5 does the representation
learn · Q6 growth · Q7 protection (and in what sense) · Q8 forward transfer · Q9 restart · Q10 scale · Q11 why it does
not already solve RQ-B.

### A1. Analytic CL (ACIL NeurIPS'22, GKEAL CVPR'23, RanPAC NeurIPS'23)

* **Q1.** Exemplar-free class-incremental learning (CIL). The head is the exact joint ridge solution over a *frozen*
  map: ACIL/GKEAL after base training, RanPAC after first-session parameter-efficient fine-tuning (PETL).
* **Q2.** ACIL stores the *inverse* R = (S+γI)⁻¹: 8k² on CIFAR, 15k² ≈ 225 M entries on ImageNet, fp64. γ is therefore
  baked in for the whole stream. RanPAC stores the raw G = Σhhᵀ (10k², fp32, ≈ 400 MB) and C = Σhyᵀ. Raw sums allow a
  fresh solve and re-selecting λ at any time.
* **Q3.**
  * φ is fixed.
  * ACIL/GKEAL need a constant γ.
  * GKEAL fixes its Gaussian-kernel centres from base-session features.
  * RanPAC needs a good pretrained model and a representative first task.
* **Q4.** No task id.
* **Q5.** No, after the base or first session.
  * ACIL's code caches features and replaces the backbone with `nn.Identity`.
  * RanPAC calls `freeze_backbone()`.
* **Q6.** Only head columns grow. RanPAC preallocates them for a known total class count.
* **Q7.** Joint-training equivalence for the frozen φ. *Not* per-task retention: ACIL forgetting is F = 9-10 on CIFAR
  and 2.75-3.45 on ImageNet.
* **Q8.** Only RanPAC's first-session adaptation, and no forward-transfer metric is reported.
  * Ablation, no Phase 1 → full: CIFAR 89.0 → 92.2, Cars 66.0 → 77.5.
  * Random-projection size M: M = 100 → 71.6, M = 10k → 88.8.
* **Q9.** The states are plain sums, so they are restartable in principle. Neither repo saves them.
* **Q10.** ImageNet-1k (ACIL, d_fe = 15k). Seven CIL datasets plus DomainNet (RanPAC).
  * RanPAC vs joint full fine-tuning: CIFAR-100 92.2 vs 93.8, ImageNet-R 77.9 vs 86.6, Cars 77.5 vs 86.9.
* **Q11.** φ never changes, so there is nothing to transport. The authors themselves name this limitation:
  * ACIL: "obsolete feature extractor".
  * RanPAC: future work asks "whether training PETL parameters beyond the first session is feasible".
* **Code-vs-paper notes.**
  * RanPAC re-selects λ each task on a split of the *current task only*, then applies it to the cumulative G.
  * ACIL picks its backbone checkpoint on phase-0 test accuracy.
  * GKEAL tuned hyperparameters on novel-class data beyond the 5 shots.

### A2. DPCR (ICML'25): the only analytic method that moves θ and transports (S, B)

* **Q1.** Cold-start exemplar-free CIL with a plastic backbone.
* **Q2.**
  * Per class: Φ_c = Σ_{i∈c} f fᵀ (d² = 262k floats at d = 512, ≈ 1 GB fp32 for 1,000 classes) and μ_c.
  * In the code, also a per-class d×d projector.
  * The previous backbone is kept during each task.
  * N_c is a *nominal constant* (500 for CIFAR), not the true count.
* **Q3.**
  * The feature shift is linear and class-restricted.
  * A shift fitted on current data generalises to old classes.
  * Distillation (LwF, α = 10) keeps the shift small.
  * Targets are one-hot.
* **Q4.** No task id.
* **Q5.** Yes. All layers train every task, with batch-norm in train mode.
* **Q6.** Head and per-class statistics grow, O(C·d²).
* **Q7.** Approximate only. No bound, and transport error is never measured directly.
* **Q8.** Plasticity gain over frozen analytic methods in cold start (CIFAR T = 10, final accuracy Af):
  * DPCR 50.24;
  * ACIL 35.53 and DS-AL 36.83, both run by DPCR in cold start.
* **Q9.** Statistics are not saved. `resume` re-streams every task's data, which contradicts the exemplar-free premise.
* **Q10.** ResNet-18; CIFAR-100, Tiny-ImageNet and ImageNet-100 at T = 10/20; ImageNet-1k at T = 10 (35.49 Af).
* **Q11.**
  * The transport is P = (X_oldᵀX_old + εI)⁻¹X_oldᵀX_new, fitted on *current-task* inputs only.
  * Old statistics move as Φ̂_c = P_cᵀΦ_cP_c, μ̂_c = μ_cP_c, with P_c = P·U_cU_cᵀ (the class row space).
  * In RD-4 terms it drops the residual energy Σeᵀe and the extrapolation cross-terms.
  * Above all, it cannot recover Σ_old e yᵀ: the evidence that the new representation carries about old labels.
* **Ablation (CIFAR T = 10, Af).** Ridge-only 32.17 → + linear shift 40.86 → + class projection 45.56 → + per-class
  weight normalisation 51.04. The last step patches the non-unitary P.

### A3. Drift compensation for prototype classifiers

**SDC (CVPR'20).**
* Mechanism: each old prototype moves by a Gaussian-kernel-weighted mean of current-data drifts (σ = 0.2-0.3):
  μ̂_c += Σ w_i (z_i^t − z_i^{t−1}) / Σ w_i.
* **Q2.** Prototypes plus the previous model.
* **Q5.** Yes.
* **Q11.** The decisive number is in the SDC paper itself. Freezing after task 1 (E-Fix: 46.3 CIFAR-100, 50.5
  ImageNet-Subset) matches the best exemplar-free result: "methods without exemplars do not significantly outperform
  this baseline". Continued representation learning bought nothing.

**EFC (ICLR'24) and EFC++.**
* Regulariser: an empirical-feature-matrix penalty (f_t − f_{t−1})ᵀ(λE_{t−1} + ηI)(f_t − f_{t−1}), with
  E = Wᵀ E_x[diag(p) − ppᵀ] W.
  * Its rank is ≤ the number of classes minus 1, so the "stiff" directions lie in the span of the head weights.
  * The representation is elastic elsewhere.
* Class model: Gaussian per class (mean plus full covariance, ≈ 1 MB per class at d = 512).
  * Means drift with an EFM-metric SDC kernel.
  * Covariances stay *stale*; the paper calls covariance drift "an open question".
* Cold-start CIFAR-100, 10 / 20 steps: 43.62 / 32.15.
* **The key evidence (EFC++ Table 6)**, CIFAR-100 cold start, A_step at 10 / 20 steps:
  * stale statistics: 46.30 / 31.71;
  * drift-estimated means: 47.52 / 33.71;
  * true means recomputed on old data: 49.22 / 37.04;
  * true means and covariances: 49.33 / 38.59;
  * joint training: 71.00.
* Perfect transport is worth ≈ 3 to 7 points. About **22 points** remain to joint training.
* At this scale, transport is not the binding constraint. The representation and the class model are.

**LDC (ECCV'24).**
* Learns a global linear map p: f_{t−1} → f_t on current data (both backbones frozen; `nn.Linear(512, 512, bias=False)`,
  MSE) and applies it to each prototype.
* Projector ablation (A_last): linear 45.4, linear + bias 45.2, MLP 43.7, linear + ReLU 41.2. *Nonlinear transport
  fitted on current data generalises worse to old classes* (explained by RD-4d).
* Cold-start CIFAR-100: A_last 45.4 (SDC 40.6).

**ADC (CVPR'24).**
* Perturbs current samples adversarially toward each old prototype in the *old* model's space, then measures their
  drift. Prototype estimate vs true drift, cosine: ≈ 0.9 → 0.7, against SDC ≈ 0.15.
* Means only.
* Needs the old model at estimation time.

**FeTrIL (WACV'23).**
* Frozen encoder after task 1. Synthesises old-class features by translating new-class features:
  f̂ = f(c_n) + μ(C_p) − μ(C_n).
* **Q5: no.** Strong warm-start numbers (CIFAR-100 A_inc ≈ 65-66). Cold start 34.9.

**Shared answers for SDC, EFC, LDC, ADC and FeTrIL.**
* **Q4.** No task id.
* **Q6.** No backbone growth.
* **Q7.** Old-class top-1 under an NCM or Gaussian class model is the only protected quantity.
* **Q8.** Forward transfer is never measured.

### A4. Compatibility instead of transport (BCT CVPR'20, FCT CVPR'22, LCE ICCV'21, RACT ICLR'22)

**BCT.**
* Trains the new embedding through the *frozen old classifier* (influence loss).
* The new features are thereby forced to stay linearly compatible with the old coordinates. This makes RD-1 exact by
  construction.
* Cost:
  * needs training data for the old classes;
  * the standalone new model loses accuracy (85.4 vs 86.96 IJB-C TAR);
  * compatibility breaks with a ReLU on the embedding or with a loss change.

**FCT.**
* Transforms *each stored gallery item* with a nonlinear MLP h(φ_old, ψ_side) → φ_new.
* Trained on the new data, *which includes the old classes' images*.
* ψ_side is a self-supervised embedding stored per item.
* ImageNet 500 → 1k results:
  * old/old 46.5; BCT 46.9; FCT 65.0 with side information, 61.8 without; new/new 68.1.
  * Chained v1 → v2 → v3 compounds error: 57.4 vs 59.9 direct.
* In RD-3 terms, the side information is a **latent archive**.

**LCE / RACT.** Variants that align class centres both ways, or that use a contrastive old-new loss. No transport of
statistics.

### A5. Immutable growth fitted to residuals (Cascade-Correlation 1990, GrowNet 2020, PNN 2016)

**Cascor** (read from `cascor1.cl`).
* **Q5/Q6.** Each candidate unit sees inputs plus all earlier units, maximises S = Σ_o |cov(V, E_o)|, and is then
  frozen forever. Output weights are *refit on all data* every round.
* **Q7.** Structure is retained; the function is not, because the head is refit.
* **Q10.** Toys, e.g. two-spirals with 12-19 units.
* **Critique (Hwang et al. 1996).**
  * The max-|cov| criterion gives poorer hidden weights than MSE projection-pursuit and saturated units.
  * Cascades are deeper than needed (Baluja & Fahlman).

**GrowNet.**
* Each weak learner gets [x, the previous learner's penultimate features] and is fitted to functional-gradient
  residuals −g/h.
* A *corrective step* then retrains *all* learners jointly on all data.
* Ablation: without it, Higgs-1M AUC falls 0.8401 → 0.8093 and the model "hardly learned any information" after a few
  learners.
* So **frozen greedy residual stacking is shown to fail**. The version that works breaks immutability and needs all
  the data.

**PNN.**
* Frozen columns plus lateral adapters U σ(V α h^{(<k)}).
* **Q7.** Exact protection of every old column on all inputs.
* **Q8.** Forward transfer: Atari 132-141 %, positive on 8/12 targets.
* **Q4/Q11.** Needs the task id at inference. Quadratic parameters. No single cumulative head. No backward transfer.

### A6. Protected subspaces (GPM ICLR'21, Adam-NSCL CVPR'21)

* **Mechanism.** Per-layer bases M^l of old-task layer inputs, chosen by an energy threshold (0.97 + 0.003·task on
  CIFAR). Gradients are projected orthogonal to span M^l.
* **Q7.** Protection on inputs whose activations lie in span M. Approximate, because 1 − ε of the energy is discarded.
* **Q4.** The CIFAR / miniImageNet results are multi-head, with the task id at test time.
* **Code notes.** BN uses batch statistics at test time; BN parameters are frozen from task 2.
* **Q11.**
  * Capacity fills monotonically: about 78 % of the gradient space after 5 dissimilar tasks.
  * Old tasks never benefit from new features.
  * Class-incremental digits: GPM 70.67 vs replay (DGDMN) 81.80.
* The lab's own ICL-MATH E2 found the same pattern: exact on stored probes, drift off-probe.

### A7. Where drift happens, and what probes show (Ramasesh ICLR'21, Davari CVPR'22, CaSSLe CVPR'22, Chen ICLR'23)

**Ramasesh.**
* Lower layers are stable (CKA); upper layers drift.
* Freezing lower blocks barely costs task-2 accuracy.
* Resetting the top block restores task-1 accuracy.
* Forgetting is worst at *intermediate* task similarity.

**Davari.**
* After 10-task fine-tuning on Split CIFAR-100, task-1 *observed* accuracy is 20.8 %, but a linear probe refit on task-1
  data gets **64.8 %**.
* Most "forgetting" is head misalignment, *recoverable only with old labelled data*. This is the oracle head in our E2.

**CaSSLe.**
* Defines forward transfer as the linear accuracy on a *not-yet-seen* task minus that of a random network:
  FT = (1/(T−1)) Σ (A_{i−1,i} − R_i).
* Supervised fine-tuning on CIFAR-100 (5 tasks) has FT 36.5.
* This is the template for our held-out-class probe.

**Chen et al.** Forward transfer of representations correlates with *low* forgetting (Spearman 0.88-0.92 on Split
CIFAR-100).

### A8. Latent archives (REMIND ECCV'20, Latent Replay 2020)

* **REMIND.**
  * The lower ResNet-18 (6.46 M parameters, through layer4.0) is frozen after 100 base classes.
  * Mid-level features are product-quantised at ≈ 1.6 kB per image.
  * The upper layers are trained by replaying decoded latents.
  * ImageNet top-5 Ω_all 0.855 (offline 0.929).
  * Raw features instead of quantised ones: 0.868, but 24 GB.
* **Latent Replay.** Lower-layer learning rates are 0 after the first batch, but batch-renormalisation moments keep
  adapting, so stored latents "suffer from an aging effect".
* **Q11.** They are data archives. The lower level never improves.

---------------------------------------------------------------------------------------------------------------------

## Part B. Synthesis: what the mechanisms imply together

**B1. Every exact method in the literature buys exactness by freezing θ. Every method that moves θ is inexact and moves
first moments only.**
* Analytic CL (ACIL, GKEAL, RanPAC, REAL, DS-AL) is exact because φ is frozen.
* The drift-compensation line (SDC, EFC, LDC, ADC) and DPCR let θ move and then patch the old state.
  * SDC, EFC, LDC and ADC patch means.
  * DPCR alone also patches Grams.
  * All fit the patch on current data with the old model.
* THEORY RD-1 explains why there is no third option.
  * An exact statistic update exists only for changes that are linear in tracked coordinates on the data support.
  * Invertibility of a nonlinear change does not help (RD-1.1).
  * Every one of these methods therefore operates in RD-4's approximate regime.
  * LDC's finding that nonlinear transport maps do *worse* than linear ones is RD-4d's extrapolation term, measured.

**B2. Transport quality is not the binding constraint; the backward-transfer term is unreachable anyway.**
* EFC++'s oracle table is the most important single number in this literature for us: perfect old-class statistics
  under the new backbone are worth +3 to +7 points, yet 22 points remain to joint training.
* Davari's probes show the same split from the other side.
  * The representation after fine-tuning still linearly encodes old tasks well (64.8 % probe vs 20.8 % observed).
  * Recovering it needs old labelled data, which is the oracle.
* RD-4b names the missing quantity: Σ_old e yᵀ, the covariance between the new representation's *unexplained* part and
  the old labels.
  * It is exactly what an oracle head exploits and a transported head cannot.
* Combining the three:
  * a transported head (DPCR, or our linN) can at best keep old classes at their old-representation level;
  * it cannot convert representation improvement into old-class improvement;
  * the archive-free route therefore yields *forward* transfer at most.

**B3. Compatibility constraints are RD-1 made into a training loss.**
* BCT forces the new embedding into the old classifier's linear coordinates. This is the only way to make transport
  exact without data, and it costs accuracy.
* FCT shows the alternative: a nonlinear transform that works because it is trained on old-class images and uses
  per-item side information. That is a latent archive (RD-3).
* Their chained-transport losses (57.4 vs 59.9) are the compounding of RD-4 errors across versions.

**B4. Immutable growth is exact for the old computation, not for the head.**
* PNN and Cascor freeze old units, so old *features* are protected on every input. PNN gets forward transfer.
* But:
  * PNN needs a task id;
  * Cascor refits its head on all data;
  * GrowNet shows greedy frozen residual stacking stalls without a joint corrective step.
* Combined with an exact cumulative head (H-B1), the head needs the new family's statistics on old data. By RD-4 these
  are either zero-padded (Thm 7.1: damage), linearly transported (no backward transfer), or backfilled (archive).
* So immutable families plus an exact head is: exact on the old features, approximate on the joint head, and
  forward-transfer-only without an archive.

**B5. Hierarchical stability is what makes latent archives valid.**
* Ramasesh: lower layers barely drift and freezing them is cheap.
* REMIND / Latent Replay exploit that by storing compressed mid-level latents.
* RD-3 makes it exact: with a frozen lower level h, the multiset {h(x_i)} suffices for exact backfill of *any* new
  upper feature. Without a frozen level, nothing short of raw data does.
* Pellegrini's "aging" is the failure of the frozen-h condition when normalisation moments drift.
* Consequence for design: normalisation statistics below the archive layer must be frozen with the weights. This is the
  lab's dependency-closure rule.

**B6. Contradicting evidence: freezing is a very strong baseline.**
* SDC's E-Fix, FeTrIL, RanPAC and ACIL all show that a representation frozen early (or pretrained) plus a good head
  matches or beats exemplar-free continual representation learning.
* In the regime these papers test (ResNet-18 from scratch, cold start), continual representation learning has *not*
  demonstrated a net benefit without an archive.
* This is the hypothesis our E1 must try to falsify. The cleanest measurement is CaSSLe's forward-transfer probe on
  held-out classes against equal-size frozen random features.

## Part C. Combinations worth building, and the prediction for each

| combination | mechanism chain | prediction (from THEORY) | tested |
|---|---|---|---|
| C1 transported analytic head on a fine-tuned encoder | DPCR's linear shift (global, with bias) + RD-5 prior transport + linN residual charge | recovers most of the stale → oracle gap on old classes; never exceeds oracle; no backward transfer | E2 (mono-ft heads: stale / lin / linN / oracle) |
| C2 immutable families + exact head + linN transport | PNN / Cascor families (no task id), RD-4 transport of birth blocks | old features exact; old-class accuracy between zero-pad and oracle; held-out probe rises only if trained families beat equal-size random ones | E1 iff-ce / iff-res / iff-lat vs iff-rand |
| C3 frozen lower level + quantised latent archive + expandable upper families with exact backfill | Ramasesh + REMIND + RD-3 | exact joint head with bounded bytes per sample; must beat raw replay at equal bytes to matter | proposed (PROPOSAL_RD1 §C3), not run |
| C4 fixed dictionary + prior learned from statistics | RanPAC Gram decorrelation / Mahalanobis NCM + RD-2 | exact and restart-safe; improves few-shot on new classes as more classes are seen; the full-data probe is M-invariant in the limit | E3 |
| C5 residual-driven families (Cascor / GrowNet targets) with an exact head | GrowNet residual targets, Cascor freezing | more reusable than random per unit (H-B3) *if* residuals carry transferable structure; GrowNet predicts stalling without a corrective step | E1 iff-res vs iff-ce vs iff-rand |
