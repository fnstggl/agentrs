# LIT-SYNTH: targeted gap investigation (session 2, 2026-12-08)

What was searched, how, and what was found for each priority gap of the LIT-SYNTH brief and the coordinator's
LIT-MATRIX thin-topic list. Every paper used was fetched (arXiv API/abs/HTML, PMLR, NeurIPS proceedings metadata,
Crossref, OpenAlex locations for venues) and recorded in `kb/papers_SYNTH.jsonl` (39 records, `notes_by: LIT-SYNTH`).
Tags as in README. Scratch downloads were kept in the session scratchpad and are not part of the repository.

## G1. Papers citing the Ideal Continual Learner since the graph was built

- Graph date: `lit/ICL_citations.md` was built on 2026-12-08 (S2 50 ∪ OpenAlex 47 = 59 rows, ~54 works).
- Re-check: OpenAlex `W4367694231` cited_by_count = 47, index updated 2026-12-06; `filter=cites:` sorted by date:
  newest citer 2026-10-18 (Schliserman et al., 2610.25469), all 12 newest are rows of the graph. arXiv API
  `all:"ideal continual learner"` sorted by date: only the ICL paper. Semantic Scholar: HTTP 429 (rate-limited).
- **Result: no new citers.** Nothing to add to [ICL §4]; C-LITE-8 stands.

## G2. Tiwary 2008 vs Knoblauch et al. 2020 (D-A-1 / D-ICLMATH-3)

Fetched and read: Knoblauch et al. (ar5iv 2006.05188: Lemma 2, Thm 1, Props 1-4, Example 1, Corollary 1, reference
list); Tiwary 2008 (author PDF `kam.mff.cuni.cz/~hansraj/publications/minkowski_dcg.pdf`, full body text extracted:
Thms 1-8); Theobald 2006 (arXiv math/0411012v2, theorem statements: Thm 3.1, 3.2, 3.3, Lemmas 4.2, 4.7); Peng et
al. 2023 §2.1 (arXiv HTML 2305.00316). Result: **settled** — see `lit/CONSOLIDATED_REVIEW.md` §4.2.

Key verbatim anchors:
- Knoblauch Prop 3 proof: "This is a simple application of the results in Theobald (2006) for the case where S is
  the set of tropical hypersurfaces. For the case where S is the set of polytopes, it is a simple application of the
  results in Tiwary (2008a) and Tiwary (2008b)."
- Tiwary 2008 intro: "the non-redundant H-representation of P1 ∩ P2 can be computed via linear programming if
  P1, P2 are H-polytopes." Thm 6: "Given an H-polytope P1, a V-polytope P2, and an H-polytope Q, it is NP-complete to
  decide whether P1 ∩ P2 ≠ Q."
- Theobald Thm 3.1: "The problem Tropical Intersection is NP-complete … the hardness persists if all polynomials are
  restricted to be of degree at most 2." Thm 3.2(i): "If the number m of tropical hypersurfaces is a fixed constant,
  then Tropical Intersection can be solved in polynomial time."
- Peng et al. 2023 §2.1: "verifying whether ∩G_t is empty or not is in general NP-hard even when every G_t is a
  'simple' polytope (Tiwary, 2008), which is the main reason that Knoblauch et al. (2020) asserts continual learning
  without forgetting is in general NP-hard."

Tiwary 2008b (PhD thesis) was not fetched; Knoblauch cites it jointly with 2008a for the same polytope claim. The
thesis would have to contain an emptiness-hardness result that contradicts LP feasibility, which is impossible unless
P = NP for H-representations; for V-representations emptiness is also an LP. So the conclusion does not depend on it.

## G3. Nested Learning / Titans / Hope follow-ups (D-LITD-1)

- OpenAlex citers of Nested Learning (W7118018418, 60 citers, newest 2026-12-03) and titles/abstracts of the CL-
  relevant ones (arXiv API): Sleep (2606.03979, authors' follow-up: distillation into a larger network + RL
  dreaming), Lifelong in-context learning requires parametric attention (2606.25342, position), Mela (2605.10537,
  test-time two-frequency memory, LM perplexity), ViT plasticity (2603.07787), growth stability (2605.15435),
  Mem-∞ (2612.05129, agent memory embedding model with an evolving episodic state).
- GitHub search "nested learning": no official repository; the largest is the unofficial `kmccleary3301/nested_learning`
  (712 stars); others are small re-implementations. Google Research blog (2025-11-07) links no code.
- **Result**: no cross-context, cross-document or restart evaluation of CMS/Hope exists among the citers; D-LITD-1
  stays open with LIT-SYNTH grade U.

## G4. AlphaEdit and sequential knowledge editing at scale

- OpenAlex citers of AlphaEdit (W4403882889, 364 citers) filtered by title words lifelong / sequential / null; 9 arXiv
  abstracts fetched; one paper read in HTML.
- Main findings: independent reproduction of AlphaEdit (2606.26783) — 2,000-edit metrics reproduced (fluency and
  consistency lower than reported), CounterFact efficacy ≈ 48-49 % at 5,000 edits on Llama3-8B, GPT2-XL, GPT-J and
  Llama3.2-3B; non-monotone at 10,000 (Llama3-8B 69.35, GPT-J 97.83); fails on Phi3 (fused qkv/gate_up) and Gemma2
  (post-FFN RMSNorm). Long-horizon editors: UltraEdit (TMLR 2026, up to 2M edits, lifelong normalisation), StableEdit
  (ICML 2026, LN + ridge ⇒ asymptotically orthogonal, norm-bounded updates), PRUNE (ICLR 2025, condition-number
  restraint), RLEdit (ICML 2025), MEMOIR (NeurIPS 2025, sparse-masked residual memory), HoReN (codebook, 50K edits),
  LOKI (null space of the weights, not of the keys). Gupta et al. 2025 is published in Findings of EMNLP 2025
  (Crossref).
- **Result**: protected-key projection is bounded at scale; the long horizons are reached by normalisation/whitening
  (bounded) or isolation (codebooks, masks). No paper measures null-space saturation against protected rank.

## G5. Memory layers, product keys, sparse memory fine-tuning (D-LITE-2; LIT-MATRIX thin topics)

- Memory Layers at Scale venue verified on PMLR (ICML 2025, PMLR 267:3831-3842) — resolves the LIT-MATRIX conflict.
- OpenAlex citers of Memory Layers at Scale (65) and of sparse memory fine-tuning (41) filtered for continual /
  forgetting / lifelong. New relevant items fetched: "Can a Language Model Learn Facts Continually in Its Weights?"
  (2607.11020: 1 % vs 46 % recall after 20 writes), MemSFT (2607.25614: frozen backbone + routed parametric domain
  memory up to Qwen3-235B), Nestor (2610.31818: nested sparsity, less forgetting in continual pre-training). Already in
  the KB: Delta N-gram, N-gram drift, Improving SMF, SMF on MedMCQA, FwPKM, Doc-to-LoRA, CL-Bench.
- **Result**: no exactly protected memory layer at LLM scale; D-LITE-2 reconciled (sparse access reduces interference;
  exactness needs frozen addressing/readout + ownership, shown bitwise only in the lab's H2 at toy scale).

## G6. Online Bayesian change-point detection and nonparametric Bayesian mixtures in CL (thinnest topic: 1 record)

Fetched: MOCA (NeurIPS 2020; BOCPD run-length posterior around a meta-learner), Forget-me-not process (NeurIPS 2016;
regret bound, recurring segments, model pool), Jerfel et al. (NeurIPS 2019; DP mixture of hierarchical Bayes), LLIRL
(TNNLS 2021; CRP mixture of environment models, online EM), H-IBP (UAI 2021), IBP weight-factor dictionary (AISTATS
2021), FOO-VB (Neural Computation 2021; task-agnostic online VB), OSAKA (NeurIPS 2020; online cumulative metric with
recurrence), OWL (AAAI 2022; bandit routing on reward), LILAC (ICML 2021; latent environment inference). Already in the
KB: Adams & MacKay BOCPD, Gershman latent cause, CN-DPM, CURL, Nagabandi CRP, Titsias Kalman, Aljundi task-free.

**Result**: change-point/nonparametric methods give label-free routing and growth per discovered regime; only the
Forget-me-not process carries a guarantee (log-loss regret, abstract level). None protects a shared learned
representation; retention = one stored model per regime (isolation). BOCPD alone has no recurrence memory.

## G7. Compositional lifelong learning and MDL-based consolidation

- Mendez & Eaton line already covered by LIT-C (4 records). Added: Wiedemer et al. (NeurIPS 2023, first-principles
  compositional generalisation), VASE (NeurIPS 2018, MDL-driven shift detection and latent allocation), and the
  counter-evidence cluster Mittal et al. (NeurIPS 2022), Csordás et al. (ICLR 2021), Rosenbaum et al. (2019 preprint),
  Lake & Baroni (ICML 2018), Kirsch et al. (NeurIPS 2018).
- **Result**: Q3/Q7 answers in the review; no MDL-based consolidation method for shared neural weights with a
  retention property was found (DreamCoder-style library growth is symbolic; VASE allocates latents).

## G8. Learned routing and context inference without task labels

Covered by G6 + LIT-C (Kim 2022, Li 2025, SupSup, LMC, Expert Gate, CoPE, iyer2022). Added OWL and LILAC (above),
MEMOIR's activation-pattern routing and MemSFT's learned router (G4/G5).

## G9. Plasticity with protection (Q6)

Added: AdNS (ECCV 2022, approximate null space), API (CVPR 2023, abstract only; mechanism could not be verified —
CVF HTML 403, PDF text not extractable; official repo README read, `kb/repos_SYNTH.jsonl`), growth stability
(2605.15435), ViT plasticity (2603.07787).

## Not done

- RanPAC follow-ups (LIT-MATRIX: 3 records) were not searched beyond the existing LoRanPAC and Guided-RP records;
  RanPAC's role in the review is as a frozen-feature analytic baseline, which the existing records support.
- No paper in this file was read in full except the AlphaEdit reproduction (HTML), Knoblauch (ar5iv), Tiwary
  (author PDF) and Theobald (theorem statements); all others are abstract-level and graded S at most.
