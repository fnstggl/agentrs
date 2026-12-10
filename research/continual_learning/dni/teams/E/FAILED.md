# Team E — failed / discarded ideas (discovery mode; never delete an entry)

Format: `- [FE-<n>] idea — what happened — what it taught — evidence`. LOG.jsonl run ids are listed in
`decisions/run_ids.jsonl`; numbers are in RESULTS.md.

- **[FE-1] "Beats kNN / NCM over the same store" as evidence of intelligence beyond retrieval.**
  - *What happened:* consolidated learners beat retrieval and GDumb by +0.10 to +0.26 at an equal number of stored
    items. The gain disappears in three ways:
    1. At matched persistent bytes it is negative at 0.5 % memory (CLIP −0.065 ± 0.005 over 3 seeds; CIFAR −0.028)
       and only +0.01-0.03 at 2-10 %.
    2. At generous memory it is negative (CLIP −0.012; GDumb = joint on everything).
    3. Exact all-data statistics in a fixed space beat every slow learner, with no exemplars:
       - CLIP SLDA 0.769 vs SA-CLS 0.631 / 0.722 / 0.755;
       - CIFAR random-2048 ridge 0.404 vs best 0.333.
  - *What it taught:* RQ-D comparisons need five comparators: retrieval, a store-only learner, a bytes-matched store,
    exact sufficient statistics of the whole stream, and a wide random dictionary with an exact head.
  - *Evidence:* the clip_*, cifar_* records; `res/exact/`.
- **[FE-2] Stream anchoring (PROPOSAL E1 / H-D3).**
  - *What happened:* the slow model's old-class logits distilled on incoming inputs add only a little over CLS-ER:
    - CLIP: +0.016 / +0.007 / +0.002 at 0.5 / 2 / 10 % (3/3, 3/3, 2/3 seeds positive);
    - CIFAR: +0.009 / +0.008 / −0.002 (seed 0).
    - It has no plasticity cost: task-IL acquisition 0.607 vs 0.612.
  - *What it taught:* protecting the old function on a dense, memory-free support works only marginally once a slow
    EMA exists. The EMA had already captured most of what the anchor protects.
  - *Decision:* real but too small to pursue. Discard as a research line; keep it as a free component.
- **[FE-3] Exact statistics over drifting features without transport.**
  - *What happened:* stale all-data LDA in the current features collapses: 0.13-0.37 in the CLIP tier vs head
    0.45-0.70. Stale NCM loses 0.03-0.46 against anchor-transported NCM.
  - *What it taught:* the frozen-feature exactness of the lab's cumulative learners does not survive feature
    learning. Statistics must be transported (E2), which ties RQ-D to Team RD's H-B2.
- **[FE-4] Transported LDA (E2b) at binding memory.**
  - *What happened:* with about 2 anchors per class (M = 180), LDA-transported (0.50-0.52) is worse than
    NCM-transported (0.59-0.61). The pooled covariance is stale and only the means are moved.
  - *What it taught:* second-moment transport needs either more anchors or a class-conditional generative
    transport (AdaGauss, which the critic cited to Team RD).
- **[FE-5] Slow representation learning on top of a strong frozen encoder (CLIP tier).**
  - *What happened:* novel-class NCM in SA-CLS features vs raw CLIP features, mean of 3 seeds (M = 720):
    - 5-shot: 0.728 vs 0.698 (+0.03);
    - 50-shot: 0.781 vs 0.806 (−0.025).
    - So there is no consistent transferable representation gain.
  - *What it taught:* in a strong fixed space the only gain left is the head. The head is best obtained from exact
    statistics.
