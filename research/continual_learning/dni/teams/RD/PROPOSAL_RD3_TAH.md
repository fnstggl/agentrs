# PROPOSAL RD3 — TAH: transported analytic head over a plastic encoder

Status: prototype implemented inside `run_e1.py`, in the mono-* arms. The heads stale / lin / linN / oracle are computed
on the same fine-tuned encoder. Discovery runs E2. Hypothesis H-B2.

## 1. Formulation

* The encoder f_θ is trained by any rule: plain fine-tuning here; distillation, replay or the RD1 / RD2 constraints are
  possible.
* The head is ridge over z = f_θ(x), from cumulative statistics (S, B, n, Λ).
* After each update θ_{t−1} → θ_t, the statistics are transported **without data**:
  1. Fit the augmented affine map A on the current task's inputs: z_t,aug ≈ z_{t−1},aug A, with A = [[1, b], [0, T]].
     Ridge ε = 1e-3·n.
  2. Transport:
     * S ← AᵀSA + n_old·Σ̂_e (linN; the second term is the residual-noise charge of RD-4c);
     * B ← AᵀB;
     * Λ ← AᵀΛA (prior transport, RD-5; not yet in the prototype, where Λ = λI is re-imposed).
  3. Add the current task's exact statistics under θ_t.
  4. Solve.
* This is DPCR's task-wise shift projection, global rather than class-wise, plus a bias term, the residual charge and
  prior transport. DPCR's class projection and weight normalisation are compatible add-ons.

## 2. Protected unit and dependency closure

* **Nothing is protected exactly.** This is an approximate design.
* What is preserved is the *evidence* (S, B), mapped to new coordinates. RD-4 gives its error decomposition.
* The encoder's own function is unprotected unless combined with RD1 or RD2.
* The arm gives the archive-free upper bound on "how much of the old head can follow a drifting encoder". The oracle
  head on the same encoder, which needs the data, bounds it from above (Davari's linear-probe result, in head form).

## 3. Failure modes

1. **Compounding.** Errors accumulate multiplicatively over encoder updates (FCT's chained-transport loss; DPCR's
   per-class shrinkage).
2. **Unconstrained fine-tuning destroys old-class information in the features themselves.** Then even the oracle head
   falls, and transport cannot exceed it.
3. **Extrapolation.** The map fitted on current classes misfits old-class regions (RD-4d).

## 4. Decisive tests

* **T1.** (linN − stale) / (oracle − stale) on old-task accuracy: the fraction of the archive-free recoverable gap
  closed. Measured per task in E2.
* **T2.** Compounding: the trend of that fraction over 8 tasks, then over 20-50 tasks. A decline to near zero kills it
  for long streams.
* **T3.** At equal persistent bytes, TAH-on-fine-tuning vs replay: does a free encoder plus a transported head beat
  replay's own head? Replay itself plus TAH is the natural combination.
* **T4.** With feature distillation (LwF-style), does transport stay near-exact (residual fraction → 0) while the
  held-out probe still rises? That is the "plastic but transportable" regime the brief asks for.

Results: see §5 (filled after E2).
