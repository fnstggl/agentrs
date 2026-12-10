# Team E — proposed registry edits (the coordinator merges them)

## HYPOTHESES.md: new rows (RQ-D, owner Team E)

| id | RQ | hypothesis (falsifiable) | decisive discovery test | proposed status |
|---|---|---|---|---|
| H-D3 | D | Stream anchoring: the slow EMA model's old-class logits distilled on incoming stream inputs (SA-CLS, PROPOSAL_E1) add to CLS-ER at binding memory, without a plasticity cost | SA-CLS vs CLS-ER at M = 0.5-2 % of the stream, ≥ 3 seeds, CIFAR + CLIP tiers; acquisition and task-IL forward transfer | see below |
| H-D4 | D | Of the CLS mechanisms (stable EMA, consistency to the more confident EMA, function replay), the slow EMA carries most of the beyond-store gain | ER → ER+EMA → CLS-ER → SA-CLS ladder, the same store | see below |
| H-D5 | D | Fast exact statistics + slow features: all-data class statistics (means; LDA scatter) computed at acquisition and transported by the drift of stored anchors (PROPOSAL_E2) beat store-only NCM in the same features and stale statistics | transported vs stale vs store-NCM read-outs inside the same runs | see below |
| H-D6 | D | The beyond-store advantage of a consolidated learner shrinks with the store size and vanishes at matched persistent bytes, unless the fixed feature space cannot represent the task (exact statistics fail) | beyond_store item-matched vs bytes-matched over M; slow learner vs exact all-data SLDA in raw / random / CLIP spaces | see below |

## FAILED_IDEAS.md: proposed entries

Confirmed by the final numbers (details in FAILED.md FE-1 … FE-5):
- [F-E-1] Treating "beats kNN over the same store" as evidence of intelligence beyond retrieval.
  - Item-matched gains of +0.10 to +0.45 shrink to about 0 (or below) at matched persistent bytes.
  - Exemplar-free exact learners in a fixed space beat every consolidated learner:
    - CLIP SLDA 0.769;
    - CIFAR random-2048 ridge 0.404 vs ≤ 0.353.
  - Lesson: RQ-D comparators must include a store-only learner, a bytes-matched store, exact all-data statistics and
    a wide random dictionary with an exact head.
- [F-E-2] Stream anchoring (SA-CLS) on top of CLS-ER: +0.002 to +0.016. Real but too small. Once a slow EMA exists,
  a dense memory-free anchor adds almost nothing.

## Proposed status updates (evidence: RESULTS.md; run ids in decisions/run_ids.jsonl)

- **H-D1:**
  - *Supported (discovery)* against retrieval and store-only learners when memory binds. CLIP 0.5 %: +0.236 ± 0.016,
    3 seeds (clip_sacls_M180_s0 6548c5b73b03).
  - *Refuted (discovery)* against exemplar-free exact learners in a fixed space:
    - CIFAR random-2048 ridge 0.404 (control 73bc5894b9b0) > CLS-ER 0.333 (def8d857eda6);
    - CLIP SLDA 0.769 ≥ every slow learner.
  - *Supported (discovery), modest*, on MNIST rotations against every comparator, 2 seeds:
    - DER++ M=400 0.906 / 0.898 (a8cbfdddc5c7 / 461cf0469f5e) vs random-2048 0.867 / 0.877;
    - far unseen rotations +0.08 to +0.11.
- **H-D3: dropped.** +0.002 to +0.016 over CLS-ER (FE-2).
- **H-D4: supported (discovery).** ER → ER+EMA +0.139 / +0.077 / +0.056 (CLIP, 3/3 seeds; e.g. 165aac9a1964 vs
  0c3b29a6c183); CIFAR +0.066; MNIST +0.021.
- **H-D5: supported (discovery) as a component.** Transported ≥ store-NCM everywhere (+0.00 to +0.10) and > stale
  everywhere (+0.03 to +0.46). It stays below exact fixed-space statistics.
- **H-D6: supported (discovery).**
  - The item-matched advantage falls monotonically with M (CLIP +0.24 → +0.13 → +0.03 → −0.01).
  - Bytes-matched it is ≈ 0 or negative except on MNIST rotations (DER++ +0.05).

## FRONTIER.md: proposed additions

- §1, Established (discovery):
  - Consolidated learners hold knowledge beyond their store; the slow EMA is the active ingredient.
  - Wide random features + an exact head, or exact statistics on a frozen encoder, match or beat them in
    fixed-feature-friendly regimes.
- §3, Unknown: whether a slow learner trained to a realistic budget can **add** to the random-2048 / frozen exact
  head when it uses that head as its base, rather than competing with it (the next experiment in the Team E report).

## E3 (2026-12-10 07:45-10:15): proposed additions

**HYPOTHESES.md, new row**

| id | RQ | hypothesis | decisive test | status |
|---|---|---|---|---|
| H-D7 | B (via D) | Slow-EMA-learned residual features ψ, added to a frozen random-2048 dictionary with an exact cumulative head whose ψ-statistics are transported by stored anchors, beat a wider random dictionary at matched persistent bytes | CAT-T vs RF-wide (byte-matched), 3 seeds, CIFAR + MNIST-rot (nearest and smooth) | **split** |

H-D7 status by tier:
- **CIFAR: refuted (discovery).** CAT-T −0.045 (0/3 seeds; run 35285f781c9e). The charge variant reaches +0.013 but
  equals RF-4096 at 1.9× bytes.
- **MNIST rotations: supported (discovery)** in both rotation modes: +0.041 / +0.034, 3/3 each (25b9e1ef40ce,
  4a6e2a4726ee).

**FAILED_IDEAS.md**

- [F-E-3] Continually learned features on top of random-2048 with an exact transported head on Split CIFAR-100 from
  pixels.
  - *What happened:* at matched bytes they do not beat a wider random dictionary: CAT-T 0.372 vs RF-3072 0.417. The
    best variant (with charge) is worth < 2× its bytes in random features.
  - *What it taught:*
    - Representation forgetting costs ≈ 0.09. Archive oracle 0.452 vs joint features 0.541.
    - Linear anchor transport costs 0.02-0.08 (R² ≈ 0.83).
    - Fixing transport alone cannot win. This is the decisive Tier-1 negative for RQ-B at this scale.

**FRONTIER.md**

- §1 (discovery): learned features beat byte-matched (and up to 6× larger) random dictionaries only on
  transform-multimodal streams (MNIST rotations, artifact-controlled). On natural-image class-incremental streams,
  random width + an exact head is the better use of bytes.
- §3: can representation forgetting be removed? For example, exact statistics at intermediate layers, or freezing
  consolidated ψ blocks with growth.
