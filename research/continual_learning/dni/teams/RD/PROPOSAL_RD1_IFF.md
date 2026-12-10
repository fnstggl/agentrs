# PROPOSAL RD1 — IFF-T: immutable feature families with transported exact heads

Status: prototype implemented (`rdlib.py`, `run_e1.py`, arms iff-ce / iff-res / iff-lat / iff-rand), discovery runs E1.
Hypotheses: H-B1 (families + exact heads keep improving representation), H-B3 (residual-driven vs random), H-B2
(transport).

## 1. Formulation

Representation at time t (task boundaries are used only to decide *when* to grow; no task id at inference):

  φ_t(x) = [φ_0(x), φ_1(x), …, φ_t(x)]

* φ_j is a 3-conv family born at task j and frozen at birth. Its weights and its fixed output scale s_j (RMS on its
  birth data) never change again.
* Variants:
  * **iff-ce**: φ_t is trained by cross-entropy on task t's data, through a throw-away readout.
  * **iff-res**: φ_t (with an MSE readout over all seen classes) is fitted to the residual R = Y − Ŷ of the current
    archive-free cumulative head. Ŷ is computed on task t's data using the *old* families. This is Cascor / GrowNet with
    an MSE criterion, per Hwang et al.'s critique of max-|cov|.
  * **iff-lat**: φ_t(x) = ψ_t(x; frozen layer-1/2 maps of φ_<t) through zero-initialised 1×1 lateral adapters. This is
    a task-agnostic progressive net with a single head.
  * **iff-rand**: φ_t at random init, never trained. Equal size; the H-B3 control.

Head: exact cumulative ridge over [1, φ_t]. When φ_t is born, the pre-birth blocks of the statistic (C = Σ_old φ_t τᵀ,
G = Σ_old φ_tφ_tᵀ, H = Σ_old φ_t yᵀ) are filled by one of:

* **zero**: zero-padding.
* **lin**: φ_t ≈ Tᵀτ fitted on task-t data; then C = TᵀS, G = TᵀST, H = TᵀB.
* **linN**: lin plus n_old·Σ̂_e on G. This is the deployed archive-free head.
* **oracle**: exact backfill from the raw archive. Reference only.

## 2. Protected unit and dependency closure

* **Protected unit.** The function x ↦ φ_j(x) for every family j, on *all* inputs (not just stored samples).
  * Its closure: conv weights and biases of φ_j, the frozen lateral adapters u2/u3 of φ_j, the frozen maps of φ_<j that
    φ_j reads (lateral variant), the scale s_j, and the input normalisation constants.
  * There is no batch-norm anywhere, so no running statistics can drift. Pooling is fixed.
* **What can change.** Only the head statistics (S, B, n) and newly born families.
* **What cannot change.** Every existing family. The old *head contribution* is not protected: the head is re-solved
  jointly every task.
* **Guarantee type.** Exact, bitwise, full-function protection of features. The joint head is exact (joint ridge on all
  data) only in the oracle variant. In archive-free variants it is exact for the counterfactual history defined by the
  transport (THEORY RD-4).

## 3. Implementation

* `rdlib.Family` / `Bank`: families and lateral adapters. `rdlib.Stats.grow`: the four block-fill rules.
  `rdlib.Stats.add` / `solve`: the exact head.
* Tier-0 checks in `test_rdlib.py`:
  * lin transport is exact when the new block is affine in the old features;
  * zero-padding is exact iff silent;
  * re-parametrisation transport is exact for affine changes;
  * nonlinear invertible maps are not transportable.

## 4. Anticipated failure modes

1. **Narrow-task features do not transfer.** Families trained on 10 classes may be no better than random for new classes
   (per-family probe ≤ random-family probe). Then "the probe rises" is just dimension growth. The decisive control is
   iff-rand.
2. **Head damage at birth.** Zero-padding damages old classes (Thm 7.1). Transport bounds the damage but cannot use new
   features for old classes (RD-4b).
3. **Memory.** The statistic grows as (Σ d_j)². At 8 × 256 features it costs 16.8 MB fp32, the size of ~5,500 raw
   CIFAR images. The fair replay comparison must use that memory.
4. **Greedy residual stalling** (GrowNet): residual families may fit task-specific noise.
5. **Width explosion.** Per-input compute grows linearly with the number of families; lateral parameters grow
   quadratically.

## 5. Decisive tests (what would kill it)

* **K1.** Held-out-class probe of iff-ce / iff-res / iff-lat ≤ iff-rand at equal dimension, at the end of the stream:
  the families learned nothing reusable → H-B1 / H-B3 false in this regime.
* **K2.** Old-task final accuracy of the archive-free head (linN) < mono-rep at equal persistent bytes: the exact head
  is not worth its memory.
* **K3.** Oracle − linN gap large (> 0.1) and growing with tasks: transport is the bottleneck, and the design needs an
  archive (→ RD2).

Results: see §6 (filled after E1).
