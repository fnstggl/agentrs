# Team B — proposed registry edits (coordinator merges)

Team B = DIRECTIVE Part 7 §13 Family 4, "learned cumulative learning operators". Ids use the prefix `H-LO`
(learned operator) because `H-B*` is already taken by research question RQ-B (team RD).

## Hypothesis cards (written BEFORE any run; outcome branches fixed in advance)

### H-LO1 — a meta-learned consolidation operator transfers retention AND acquisition out of family

- **RQ:** E (structural retention) / Family 4.
- **Hypothesis (falsifiable).** A per-parameter update operator (LCO, `PROPOSAL_B1.md`) is meta-trained by evolution
  strategies on short permuted-MNIST streams (3-5 tasks) to maximise anytime average accuracy. It reads only scale-free
  per-parameter statistics: Adam moments, the deviation from the last task anchor, and the accumulated Fisher
  importance. On held-out stream families it beats fine-tune, EWC and SI, each with its hyperparameters tuned on the
  same meta-training family, in final average accuracy, while keeping acquisition at ≥ 0.95 of a fresh learner. The
  held-out families are:
  - permutations at 4× the meta-training length;
  - rotations;
  - CIFAR-100 superclass domain-incremental on frozen CLIP features, with a different input dimension, label space and
    data volume.
- **Killer baselines.**
  1. EWC / SI / L2-anchor tuned on the meta-training family: does a meta-learned rule add anything over a two-
     hyperparameter hand rule that is in its own function class?
  2. The same hand rules re-tuned on the test family (oracle tuning).
  3. Replay at equal persistent bytes (H-LO2).
- **Outcome branches.**
  - **A (supported, discovery):** LCO beats the best meta-train-tuned hand rule by ≥ 0.02 final average accuracy on
    ≥ 2 of the 3 held-out families, with plasticity ≥ 0.95. Next step: H-LO2 and H-LO3.
  - **B (meta-overfitting):** LCO wins in family (perm, 5 tasks) but not out of family → refuted for transfer.
  - **C (rediscovery):** LCO is within ±0.02 of the tuned hand rules everywhere → the learned rule found the hand rule.
    At this feature set Family 4 adds nothing; the information in the operator's state is the binding limit.
  - **D (negative transfer):** LCO falls below fine-tune on a held-out family.
- **Budget.** ES meta-training ≤ 45 CPU-min; meta-test ≤ 60 CPU-min; CPU 49 only.

### H-LO2 — at equal persistent bytes, data beats any archive-free per-parameter operator

- **Hypothesis.** Reservoir replay whose buffer has the same bytes as the operator's extra per-parameter state (anchor,
  importance, accumulator; 12 B/param ≈ 1,200 MNIST images for a 784-100-10 MLP) beats every archive-free per-
  parameter operator, learned or hand-designed, in final average accuracy on every held-out family.
- **Kill.** LCO ≥ equal-bytes replay on any held-out family. The partial version: LCO ≥ replay with a 10× smaller
  buffer.
- **Why it matters.** It tells us whether Family 4 should learn rules over data (a replay or consolidation policy)
  rather than rules over parameters.

### H-LO3 — mechanism attribution

- **Hypothesis.** If LCO beats the tuned hand rules, the gain comes from its use of the importance / anchor statistics,
  not from learned step sizes.
- **Test.** Two ablations:
  - LCO with the importance feature zeroed and the pull removed: the operator degenerates to a learned Adam variant;
  - Adam with LCO's learned step size alone.

## Results against the cards (discovery mode; filled after the runs; RESULTS.md has the tables)

### Proposed rows for `dni/HYPOTHESES.md`

| id | RQ | hypothesis | decisive discovery test | status | owner | evidence |
|---|---|---|---|---|---|---|
| H-LO1 | E / F4 | A per-parameter consolidation operator (LCO), meta-trained by ES on short permuted-MNIST streams, beats meta-train-tuned EWC / SI / L2 / ft out of family (perm ×4 length, rotations, CLIP superclass domain-IL) by ≥ 0.02 final average accuracy, with plasticity ≥ 0.95 | meta-test on 6 families, 3 dev seeds, hidden 2× | **refuted (discovery)**: in family it rediscovers tuned EWC (perm5 0.821 vs 0.824); out of family it is below the best hand rule (rot10 −0.053, clipdil5 −0.020, mix20 −0.051, perm20 −0.074 and −0.030 below ft). Acquisition transfers (plasticity 0.98-1.00); protection does not; plasticity collapses at 4× length. An operator meta-trained on ROTATIONS ties EWC on rotations (0.576 vs 0.570) and loses on permutations (−0.039), perm20 (−0.190) and mix20 (−0.092): a family-specific fit in both directions. A second φ (iteration 50) gives the same conclusions | B | LOG fefd1e391ceb, b28c2ed0535c, 937903a42cff, 7abc52c9d440, 61fe325e4a6f, deb2291d20e4; rot-trained 625775e1d082, 2f6905cddecb, 7f12f7c5d7c8, 8d382deb74d0; it50 aded6a091b40, 9c0607ef62ca |
| H-LO2 | E / F4 | At equal persistent bytes (12 B / param ≈ 1,215 MNIST images), reservoir replay beats every archive-free per-parameter operator, learned or hand-designed, on every held-out family | same runs | **supported (discovery)**: replay − LCO = +0.035 (perm5, clipdil5), +0.154 (mix20), +0.191 (clipcil10), +0.215 (perm20), +0.237 (rot10); replay also beats every hand rule; 100-item replay (8 % of the bytes) > LCO on 4 of 6 families (perm5, rot10, perm20, clipcil10) | B | LOG 3a83e4d5edc8, 62a365fa86b3, 435f3c818c2e, 45858393f770, 85d5199489d4, 770327e1b48f |
| H-LO3 | E / F4 | LCO's gain over its untrained φ₀ comes from its use of importance statistics, not from learned step sizes | ablation: importance feature zeroed + no pull (what remains is LCO's learned step: η, base gate, MLP residual — i.e. both planned ablations in one) | **supported in family / moot out of family**: the ablation falls to 0.612 on perm5 (ft 0.753); the learned rule is "1.36× Adam where unimportant, gated where important". Its value lies entirely in a statistic whose meaning does not transfer (RESULTS §3) | B | LOG c311832faeae, 1829fe34ca6b |
| H-LO4 (proposed next) | E / D / F4 | A meta-learned rule over a fixed-bytes **memory** (which examples to write / evict / replay, and how to weight the replay gradient, from scale-free per-example features: loss, margin, age, class frequency, gradient norm), meta-trained on a MIXTURE of stream families with log-uniform horizons, beats reservoir, class-balanced and loss-aware (MIR-style) replay at equal bytes on a held-out family | leave-one-family-out over {perm, rot, CLIP-DIL, CLIP-CIL}; 20-task streams | open | B | `SYNTHESIS.md` §3.3-3.4; `PROPOSAL_B1.md` Remark B1-1 |

### Proposed lines for `dni/FAILED_IDEAS.md`

- [F-B-1] ES with σ = 0.1 on every meta-parameter of a learned optimizer — meta-validation fell 0.828 → 0.817 as the
  learning rate drifted down — ES smoothing bias: with large σ it optimises a perturbation-robust, smaller step. Use
  σ ≈ 0.02 on the network part and search the scalar knobs in rescaled units — dni/teams/B/runs/meta_es1.json.
- [F-B-2] A learned per-parameter consolidation operator (LCO, 45 meta-parameters) meta-trained on short permutation
  streams, as a transferable retention rule.
  - What happened: it rediscovered tuned EWC in family. Out of family it lost to the meta-train-tuned EWC / SI it had
    matched (−0.02 to −0.07). At 4× length it fell below fine-tune (plasticity collapse from a learned base step tuned
    to 3-5 tasks). It lost to equal-bytes replay everywhere (by 0.035-0.24).
  - What it taught: a learned rule transfers acquisition, not protection. Two hand hyperparameters transfer better
    than 45 meta-learned ones: EWC's meta-train-tuned values are the oracle values on rot10. Archive-free per-parameter
    operators are information-bound (PROPOSAL_B1 Remark B1-1). Family 4 should learn rules over memory.
  - Evidence: LOG b28c2ed0535c, 7abc52c9d440, 61fe325e4a6f, 937903a42cff.

### Proposed claim for `kb/` (literature, from SYNTHESIS.md)

- No published learned optimizer or meta-learned continual learner has been shown to transfer *retention* to a
  different stream family beyond 5 tasks.
  - The strongest case is ACL (Irie et al., TMLR 2025): Omniglot / Mini-ImageNet → Split-MNIST, 2-5 tasks, 72.2
    domain-incremental out of the box, below a 1.1k-image replay at 95.2.
  - ANML's learned neuromodulation is not causal: removing it gives 67.6 vs 67.0 (Frati et al. 2023); the head reset
    is what matters.
  - Corrections to the beaulieu2020anml and javed2019oml rows in `kb/papers_D.jsonl`: SYNTHESIS.md §5.
