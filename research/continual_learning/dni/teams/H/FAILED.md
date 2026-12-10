# Team H — failed or discarded attempts, and what each taught

- **H-F1. First rotation-pair TV witness, taken at face value.**
  - What happened: TV ≥ 0.95 even for 5°-apart rotations looked like "rotations never overlap".
  - The control showed it is mostly an artifact. 2×2 pooling leaves 0.79; an anti-aliased rotation gives 0.41
    (`rot_artifact.py`, `rot_smooth.py`).
  - Taught: a two-sample witness measures the *generator's* law, artifacts included. Always run a smoothed control
    before reading TV as "semantic overlap".
  - Consequence: the lab's NN-rotated tasks are separable regimes (proposed F-H-1).
- **H-F2. RD-2(c) check, first version.**
  - What happened: with a random (ill-conditioned) M the fixed-λ predictor difference did not decay up to n = 10⁵. The
    cause was conditioning: the effective penalty λ/σ_min² is comparable to n.
  - Fix: a well-conditioned M. With it, the decay under fixed λ and the plateau under λ ∝ n are both clear.
  - Taught: "λ/n → 0" must be read as λ/(n·σ_min(M)²) → 0.
- **H-F3. CRL commitment cross-tab as a test of H-T2(d).**
  - What happened: the "best library surrogate of each true parent" is confounded. Helper units can rebuild a poor or
    hidden parent, so 7/13 tasks with surrogate error > 0.1 still committed at K = 64.
  - Taught: test (d) by measuring the error of the hypothesis the gate actually scored. That needs CRL's internal
    search log, which was not done. Kept as "consistent, not a test".
- **H-F4. Discarded arms in the H-T3 check.**
  - G0 (zero-padding): 0.149.
  - GL (linN transport, random blocks): 0.624.
  - LL (linN transport, learned blocks): 0.593.
  - All are dominated by pre-declared random blocks (0.777) and by learned blocks + latent archive (0.781).
  - Taught: archive-free growth with a shared exact head pays the trilemma (H-T3(a)), and on a strong frozen
    representation feature learning does not recover it.
  - Runs: LOG 6491c3e75650, 1e17c3afa276, 4b6df4f7edca.

## Wave 2 (label-free selection for versioned growth)

- **H-F5. Own-space selectors** (calibrated energy, own-space Gaussian typicality).
  - What happened: these selectors compare the versions' readout or density scores, each calibrated on a held-out
    slice of that version's own task. Their final selection accuracy:
    - CLIP: 0.62-0.64 (class-IL accuracy 0.62-0.63, against 0.777 for the joint exact head);
    - from scratch: 0.20-0.33;
    - smooth rotations: 0.20-0.40.
  - What it taught: a block that never saw other tasks cannot tell "my task" from "a confusable other task". Its
    confidence is calibrated only on its own inputs, which is task-ID as one-class OOD detection, the weak form.
  - Runs: LOG 22fe7ffb2057, a0b7e0d255c2, bd32fd80b9d5.
- **H-F6. Exact selector head trained on synthetic samples from stored Gaussians** (CLIP).
  - What happened: 0.675, below the plain shared-space Gaussian selectors (0.72-0.75) and the joint head (0.777).
  - What it taught: Gaussian pseudo-samples of CLIP features are too crude to calibrate version-level scores across
    tasks.
- **H-F7. Soft product-of-experts** (joint class score + the class's version score; CLIP).
  - What happened: 0.759 against the joint head's 0.777. The uncalibrated version scores push their own classes.
- **H-F8. The representation-matched task-ID witness on scratch** (MLP on raw 2048-d random-family features).
  - What happened: error 0.68, worse than the ridge selector's 0.54.
  - Diagnosis: an optimisation failure on unstandardised features, not an information statement. It is not used as a
    bound.
