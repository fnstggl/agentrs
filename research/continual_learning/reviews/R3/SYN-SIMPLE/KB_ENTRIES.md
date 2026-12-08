# SYN-SIMPLE — proposed KB entries (format kb/SCHEMA.md; ids C-/Q-/D-SYNSIMPLE-n; the coordinator merges)

## claims (kb/claims.md)

- [C-SYNSIMPLE-1] On IMPL-N's class-incremental sanity stream (cls, 20 tasks, 40 classes), an exact float64 ridge
  readout over [x, frozen random-init MLP features, 1] lifts reservoir replay (M = 200) from 0.646 ± 0.065 to
  0.935 ± 0.018 final accuracy (min task 0.203 → 0.830). REX used 1.9× replay's bytes, so this is not a
  matched-memory result. Replay with every row stored reaches only 0.694 ± 0.150, so the failure is in the SGD head
  (recency), not in the buffer size — [EMP-ours] reviews/R3/SYN-SIMPLE/checks/out_a/SUMMARY.md (3 seeds, BOUNDARIES
  protocol of results/baselines_sanity).
- [C-SYNSIMPLE-2] On the same cls stream, replay-trained encoder features are worse for an exact readout than the
  encoder's own random initialisation. The exact leave-one-out commit gate rejected 20/20 candidates; without the gate
  REX falls to 0.632 ± 0.114. A versioned readout needs a held-out gate; "train the encoder, then refit the readout"
  is not safe by itself — [EMP-ours] checks/out_a (rex vs rex_nogate vs rex_frozen_v0).
- [C-SYNSIMPLE-3] On the compositional regression sanity stream (comp, 50 tasks), REX (gated) matches replay's final
  R² (0.763 ± 0.004 vs 0.760 ± 0.044) with about 6× lower mean forgetting (0.007 vs 0.041). Its just-trained score is
  lower (0.571 vs 0.752): the deployed function lags the working encoder until a commit. Bytes 442 KB vs 267 KB —
  [EMP-ours] checks/out_a.
- [C-SYNSIMPLE-4] An exact cumulative readout with forgetting factor 1 cannot revise under silent regime switches.
  On E-B6 calib at 1 MiB, REX-0 reaches a current-regime final of 0.240 ± 0.644. A readout library over the same
  features, with a prequential local-vs-cumulative CUSUM (REX-C), reaches 0.970 ± 0.023 with savings 0.740 ± 0.142.
  Byte-matched replay reaches 0.743 with savings 0.059. REX-C made 2 spawns and 3 re-activations per ABCAB run, and
  re-activated in 1 event at 6/6 recurrences. Exact accumulation and revision coexist only through versioning —
  [EMP-ours, dev seeds 0-2, in-process BENCH harness, post-registration] reviews/R3/SYN-SIMPLE/checks/out_b/SUMMARY.md;
  DESIGN.md §8.1.
- [C-SYNSIMPLE-5] At a fixed byte budget, REX's deployed snapshot, Adam moments and D² readout leave it an encoder
  2–4× narrower than byte-matched MLP+replay at every E-B12 budget (16 KiB–4 MiB on base E-B4) — [THM-ours]
  (arithmetic of DESIGN.md §3; checks/rex2.py budget_rule).
- [C-SYNSIMPLE-6] Fixed-reservoir archive bias is quantifiable: a capability learned from n_i rows keeps on average
  n_i·M/n archived rows, and none with probability ≈ exp(−n_i M/n). On E-B8 h10000 at 1 MiB (M ≈ 6,630 rows,
  n = 320,000, n_i = 32) about 52% of tasks keep no archived row — [THM-ours] DESIGN.md §2 ("what replay cannot do",
  item 1).
- [C-SYNSIMPLE-7] At 1 MiB the archive of a replay learner holds every row of most calib-preset E-B streams (E-B1,
  E-B3, E-B4, E-B6, E-B7), so those presets do not test fixed-reservoir bias. Only E-B8 h1000/h10000, E-B2 large and
  the E-B12 small budgets do — [THM-ours] DESIGN.md §3 (stream sizes from the generator DEFAULTS).
- [C-SYNSIMPLE-8] No single query model serves both static mixed-regime capability queries (E-B5) and current-regime
  queries (prequential E-B6, closed-loop control, CAM) without being told which applies. A temporal context belief is
  right for the second and harmful for the first (Thm R1 applied to the query's regime). The query model must be
  declared per evaluation protocol — [THM-ours] DESIGN.md §4; prediction P5d.

- [C-SYNSIMPLE-9] The local-vs-cumulative spawn test also fires on capacity-limited *compatible* novelty. On
  stationary E-B3 (new input blobs) REX-C made 3–4 spawns on 2/3 dev seeds and its final collapsed to −0.33 / 0.20.
  On stationary E-B8 h1000 it made 2–3 spawns on 3/3 seeds (final 0.837 vs 0.903 without contexts). E-B4 showed 0
  spawns. A conflict detector must condition on input overlap (same input, different outcome): without overlap,
  limited capacity and conflict look alike — [EMP-ours, dev] checks/out_b; DESIGN.md §8.1 R1.
- [C-SYNSIMPLE-10] At equal persistent bytes, an exact gated readout over a replay-trained encoder cut mean
  forgetting 3–10× relative to MLP+replay wherever both learned: comp 0.007 vs 0.041; E-B4 0.017 vs 0.077; E-B8 h1000
  0.014 vs 0.038; E-B12 at 4 MiB 0.008 vs 0.062. Just-trained acquisition was lower (deployment lag) —
  [EMP-ours, 3 seeds each; comp = sanity stream, others dev] checks/out_a, checks/out_b.
- [C-SYNSIMPLE-11] On base E-B4, REX's final score minus byte-matched replay's rises with the budget: −0.33 at
  64 KiB, −0.05 at 256 KiB, −0.02 at 1 MiB, +0.03 at 4 MiB. The deployed copy, the Adam moments and the D² readout
  are net overhead below about 1 MiB — [EMP-ours, dev] checks/out_b (E-B12 cells).
- [C-SYNSIMPLE-12] On E-B3 calib at 1 MiB, byte-matched RF ridge (0.831 ± 0.096) beats both REX (0.544 ± 0.062) and
  MLP+replay (0.332 ± 0.856). On short streams, spending every byte on random features beats spending half on an
  archive the stream cannot fill — [EMP-ours, dev] checks/out_b.
- [C-SYNSIMPLE-13] None of exact readout + replay (−0.762), replay (−0.826) and RF ridge (−0.352) retains E-B7
  phase-1 capabilities at 1 MiB (dev). Capacity interference within a fixed representation (RET-G Thm 3) is
  untouched by replay or exact accumulation — [EMP-ours, dev] checks/out_b.

## open questions (kb/open_questions.md)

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

## disagreements (kb/disagreements.md)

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
