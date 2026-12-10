# PROPOSAL RD2 — FMH-LA: frozen-meaning hierarchy with a latent archive and exactly backfilled upper families

Status: proposal only. Not run in this session; it is the recommended next experiment if E1 kill-test K3 fires, i.e. the
transport gap is the bottleneck. It follows from THEORY RD-3 and SYNTHESIS B5.

## 1. Formulation

Three levels with different stability contracts:

1. **Frozen-meaning lower level** h: X → ℝ^{c×s×s}.
   * Trained early (first task or first N samples), or taken pretrained, then frozen *with* everything it depends on:
     weights, any normalisation statistics, input normalisation.
   * Ramasesh et al.: lower layers barely drift under continued training, and freezing them costs little plasticity.
2. **Latent archive** 𝓛 = {(q(h(x_i)), y_i)}.
   * q is a fixed quantiser (per-channel uniform b-bit, or product quantisation à la REMIND), fitted once on the
     lower level's birth data.
   * Byte budget m_B. Reservoir- or class-balanced eviction when full.
3. **Expandable upper families** ψ_j: ℝ^{c×s×s} → ℝ^{d_j}.
   * Born when the residual of the current head on new data is large (growth trigger). Trained on current latents plus
     optional latent replay from 𝓛, then frozen.
   * The upper families may read earlier upper families (lateral, as in RD1-lat).

**Head.** Exact cumulative ridge over [1, ψ_0, …, ψ_t].
* When ψ_t is born, its pre-birth blocks are backfilled on the archive:
  * **exactly**, if 𝓛 still holds every past sample (RD-3a, up to quantisation: RD-3c bound);
  * **by importance-weighted subsample estimates** once eviction has started (Prop 7.7a), combined with linN transport
    for the evicted mass.
* The evicted mass's contribution to the old-feature blocks is exact (it is in S). Only the new-block cross terms of
  evicted samples are estimated.

## 2. Protected unit and dependency closure

* **h and every ψ_j are immutable on all inputs.** The closure of ψ_j is (ψ_j weights, h, q's dequantiser, lateral
  sources, input normalisation).
* **The head is exactly joint-equivalent** over the archived history (at quantisation error). It is approximate (RD-4)
  only for evicted samples.
* **Backward transfer becomes possible.** Σ e yᵀ is computable on 𝓛, the quantity RD-4b proves unreachable without data.
* **What cannot change:** h. If the lower level must improve, the only exact path is a *new* lower level with its own
  archive, which is a new version.

## 3. Why it is not just REMIND

REMIND replays quantised latents through a *plastic* upper network. Its upper function drifts, and only the replayed
samples protect it. FMH-LA differs in three ways:
1. Upper computations are immutable families, so their protection is exact on all inputs.
2. Knowledge is added by growth, not by overwriting.
3. The head is exact over the archived history, not trained by SGD.

## 4. Implementation sketch (from existing RD code)

1. Stem = `Family` conv1 + conv2 (c = 16 → 32 channels at 8×8 = 2,048 values; 4-bit gives 1 kB per sample, a third of a
   raw CIFAR image).
2. Upper family = conv3 (32 → 64) + 2×2 average pool (256-d): about a third of a family's compute.
3. `Stats.set_oracle_block` on archive features gives the exact backfill.
4. `Stats.grow("linN")` handles the evicted mass.

## 5. Failure modes

* **Frozen lower level too weak.** On CIFAR from scratch, a stem trained on 10 classes may not carry what later classes
  need. Measure the held-out probe on h alone against a random stem.
* **Archive bytes ≈ raw replay bytes.** If q cannot compress below ~1/3 of raw, the comparison is raw replay with 3×
  fewer samples, which may win through its plastic lower layers.
* **The quantisation error bound (RD-3c) is loose** for Lipschitz-large upper families.
* **Upper-family count grows without bound.** It needs a growth trigger (residual-energy threshold), which is untested.

## 6. Decisive tests

* **D1. Equal persistent bytes, four arms:** FMH-LA vs raw replay (mono-rep) vs IFF-T (RD1, archive-free) vs joint.
  Measures: final old-task accuracy, worst-task forgetting, held-out-class probe.
  * FMH-LA must beat raw replay on old-task accuracy *and* match it on the held-out probe. Otherwise it is a worse
    replay.
* **D2. Backward transfer:** final − acquisition on old tasks must be > 0 for FMH-LA. RD-4b says the archive-free IFF-T
  cannot show it.
* **D3. Restart:** archive + statistics + families must reproduce predictions bitwise after restart, as every arm in
  the lab already does.
