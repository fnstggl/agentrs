# Team B — failed ideas and discarded runs (what each taught)

- [F-B-1] ES meta-training of LCO with perturbation σ = 0.1 on every meta-parameter (es1: 6 antithetic pairs, outer
  Adam 0.03).
  - **What happened.** Meta-validation fell from 0.828 to 0.822 at iteration 10 and to 0.817 at iteration 20. The
    learning rate drifted down (2.0e-3 → 1.6e-3) and the pull weakened. I stopped it at iteration 20 (own PID).
  - **What it taught.** With σ = 0.1 the MLP residual's perturbations change the update direction by O(0.1-0.3) of
    Adam's unit step. ES then optimises the *smoothed* objective E J(φ + σε), whose optimum prefers a smaller,
    perturbation-robust step. This is the ES smoothing bias that Metz et al. 2019 warn about.
  - **Second problem.** With outer steps of 0.03 the scalar knobs (c0, a0) could move at most about 0.6 in 20
    iterations.
  - **Fix used in es2.** σ = 0.02 on the MLP; the 5 scalar knobs are searched in units 7.5× larger.
  - Evidence: `runs/meta_es1.json`, `runs/meta_es1.log`.
- [F-B-2] **LCO**: a 45-parameter per-parameter consolidation operator, meta-trained by ES on short permuted-MNIST
  streams (3-5 tasks), meant to transfer retention to other stream families. Pre-registered as H-LO1.
  - **In family it only rediscovered tuned EWC.**
    - Meta-validation: 0.839 vs 0.839.
    - perm5 at test width: 0.821 vs 0.824.
  - **Out of family it lost to the meta-train-tuned hand rules it had matched.**

    | family | LCO − best hand rule (final) | best hand rule | LOG id |
    |---|---|---|---|
    | rot10 | −0.053 | EWC | b28c2ed0535c |
    | clipdil5 | −0.020 | EWC | 937903a42cff |
    | mix20 | −0.051 | EWC | 61fe325e4a6f |
    | perm20 | −0.074 | SI | 7abc52c9d440 |

    At perm20 it was also −0.030 below plain fine-tune.
  - **Acquisition transferred:** plasticity stayed at 0.98-1.00 on rot10 and both CLIP families.
  - **Protection did not transfer.**
  - **At 4× length, plasticity also collapsed** (late 0.745). The learned base step (1.36× Adam where importance is
    low) was tuned to a 3-5 task horizon.
  - **What it taught.**
    1. A learned per-parameter rule transfers along the axes to which its inputs are invariant. A relative-importance
       feature is scale-free, yet its *meaning* is family-specific (see RESULTS §3).
    2. A short meta-horizon buys short-horizon bias, as for learned optimizers.
    3. Two tuned hand hyperparameters transfer better than 45 meta-learned ones.
    4. Every archive-free per-parameter operator here loses to equal-bytes replay, by 0.035-0.24 (H-LO2).
  - Evidence: `RESULTS.md` §2.
- [F-B-3] Meta-training the same operator on the target family (rotations) instead: an "oracle operator".
  - It ties EWC in its own family (0.576 vs 0.570), loses on permutations (−0.039), and collapses at 4× length
    (perm20 0.439, late plasticity 0.455; mix20 −0.092).
  - It learned a *pull* policy, where the permutation operator learned a *gating* policy, from the same statistics.
  - **What it taught:** a learned per-parameter operator is a family-specific fit, in both directions. Meta-training
    on more families, or longer horizons, would be needed even to tie EWC out of family. It would still lose to
    replay.
  - Evidence: LOG 625775e1d082, 2f6905cddecb, 7f12f7c5d7c8, 8d382deb74d0.
