# PROPOSAL E1 — Stream-anchored complementary learning system (SA-CLS)

Family 2 (hierarchical complementary neural intelligence), RQ-D, hypothesis **H-D1**, plus the sub-hypothesis
**H-D3** (proposed in PROPOSED_REGISTRY_EDITS.md). Code: `dni/teams/E/cls_lab.py` (method `sacls`; `clser` is the ablation without the stream
anchor).

## 1. Idea in one paragraph

A slow learner can hold more than its store only if two things happen:
- it absorbed information from experiences that were later discarded;
- later learning does not erase that information.

Replay methods protect the old function only at the M stored points. The lab already showed that protecting points
does not protect a function (F-R-1). SA-CLS protects the old function on a **dense support that costs no memory**:
every incoming input of the stream is also a probe of the old function. The slow (stable) model's outputs for
previously learned classes on these inputs are distilled back into the working network. The slow model is an EMA of
the working model, McClelland's "small learning rate ⇒ running average over more examples", and it is the model used
at inference.

## 2. Formulation

State (persistent, all restart-safe tensors):
- Fast store S: M items (x_i, y_i, z_i), kept by reservoir sampling. z_i are the logits at insertion time (DER-style).
  The store is **hippocampal** in the CLS sense: fast, one-shot, exact.
- Working network f_W(·; θ_W): the plastic learner.
- Plastic EMA θ_P with time constant τ_P (≈ 0.25 task) and stable EMA θ_S with τ_S (≈ 0.6 task). θ_S is the **slow
  learner**.
- C_seen: the classes seen so far. O_b ⊂ C_seen: the "old" classes for the current batch.
  - Discovery implementation: classes seen before the current task.
  - Task-free definition: classes seen but absent from the last W batches.

Each step takes a stream batch (x_b, y_b) and a store batch (x_m, y_m), both augmented. The working network minimises:

    L = CE( f_W([x_b; x_m]) |C_seen , [y_b; y_m] )                       acquisition + replay
      + λ_c · || f_W(x_m) − T(x_m) ||²                                   CLS-ER consistency on the store
      + λ_a · || f_W(x_b)[O_b] − f_S(x_b)[O_b] ||²                       STREAM ANCHOR (new)
      [ + λ_x · || f_W(x̃) − f_S(x̃) ||²_{C_seen},  x̃ = u·x_b + (1−u)·x_m, u ~ U(0,1) ]   optional interpolation probes

    T(x_m) = f_P(x_m) if p_P(y_m | x_m) > p_S(y_m | x_m) else f_S(x_m)
    θ_P ← α_P θ_P + (1−α_P) θ_W ;  θ_S ← α_S θ_S + (1−α_S) θ_W,  with α = 1 − 1/τ
    Inference: retrieval-disabled  ŷ = argmax_{c ∈ C_seen} f_S(x)_c
               retrieval-enabled   ŷ = NCM or kNN over S in the penultimate features of f_S (reported separately)

Discovery defaults: λ_c = λ_a = 0.15; λ_x = 0 (one change at a time).

Cost: active parameters per input = one network (inference uses f_S only). Total parameters = 3 networks, because the
two EMAs are copies. Training FLOPs ≈ 1.6× ER: one teacher forward pass on the stream and store batches, and one
plastic forward pass on the store batch.

## 3. Why it should generalise rather than memorise

To first order, a parameter update Δθ changes the old function at an input x by J(x)Δθ, where J is the Jacobian of
the old-class logits.
- Replay constrains J(x_i)Δθ ≈ target for the M stored x_i.
- The anchor adds the same constraint at every stream input x_b. Over a task that is N_t ≫ M fresh inputs drawn from
  natural-image statistics.
- The drift at an unseen old-class input x is bounded by the part of J(x) not spanned by the anchored rows, times
  ‖Δθ‖. More, and more diverse, anchors shrink that residual.
- This is the remedy F-R-1 called for: protecting samples fails off-probe. Here the probe set is dense and renewed
  without storing anything.
- The anchor also carries *relational* information, i.e. how much a new image resembles each old class. That
  information is a property of the learned representation, not of stored items (Hinton's dark knowledge).
- The EMA averages ~τ iterates. This reduces the variance of the function estimate and acts as a weight-space
  ensemble, which is known to improve generalisation (SWA / mean-teacher).

None of these terms is retrieval. At inference, retrieval-disabled mode uses only θ_S.

## 4. Protected unit, dependency closure, exactness

- **Protected unit:** the slow model's old-class logit function, on the support of the stream ∪ the store.
- **Dependency closure:** all parameters of f_S, since the representation is shared. Nothing is frozen.
- **What can change:**
  - everything, at a rate limited by the EMA;
  - the working model, freely.
- **What cannot change:** nothing exactly.
- **Guarantee:** none. The protection is approximate, first-order and empirical, and it covers neither samples nor
  regions exactly. This is a learning-first design: the representation must keep learning. If it works, exactness
  would have to come from a separate mechanism (Team A / RD invariants), for example by freezing a consolidated copy
  as a protected computation.
- **Growth:** none in E1. The natural extension adds width when the anchor and CE losses conflict persistently.

## 5. Anticipated failure modes

1. **Plasticity cost.** Holding old-class logits at their teacher values on new-class images competes with the new
   cross-entropy (the LwF bias in class-IL). Watch acquisition and forward transfer (task-IL acquisition vs a fresh
   learner).
2. **Anchoring errors.** The teacher's old-class logits on new images may be wrong. Preserving them preserves the
   geometry, not correctness.
3. **Head recency bias** is untouched. NCM in learned features (retrieval-enabled) may beat the head at small M.
4. **Domain-incremental streams** (MNIST rotations) have no old-only outputs, so the anchor is vacuous. A feature
   anchor would fight adaptation. E1 is a class-incremental mechanism.
5. **Short acquisition.** If each task is learned weakly (few epochs), little unstored information enters the
   weights. The consolidation gain is bounded by acquisition (the GDumb-beats-ER-online lesson).

## 6. Decisive tests (each can kill it)

On `split_cifar100(seed, 10)`, train tasks 0-7 (80 classes). Tasks 8-9 (20 classes) are never trained. Store sizes:
M = 180 / 720 / 3,600 (0.5 / 2 / 10 % of the 36,000-image stream) and M = 36,000 (generous). Validation images are
never stored.

| id | test | kill if |
|---|---|---|
| K1 | beyond_store = Acc(f_S, retrieval disabled) − max(best kNN/NCM over the store in raw or random-net space, GDumb best checkpoint on the store) | ≤ 0 at every binding M for all CLS variants → H-D1 refuted in this regime |
| K2 | SA-CLS vs CLS-ER (the anchor is the one change) | final-accuracy gain ≤ seed noise at M ∈ {180, 720} → discard the anchor |
| K3 | plasticity: acquisition and task-IL forward transfer vs a fresh learner | acquisition falls > 0.05 below CLS-ER → the anchor costs too much |
| K4 | novel-class 5- / 50-shot NCM in f_S features vs raw, random-net and GDumb features | not above GDumb features → no representation generalisation beyond the store |
| K5 | generous memory, M = N | any slow learner clearly above joint / GDumb-on-everything → suspect a bug |

Secondary tier: frozen CLIP features (R8 is computing them) with an MLP slow learner. A strong fixed space is where
retrieval was hardest to beat (Janson NMC ≈ DER++).

## 7. Relation to prior work (what is and is not new)

- CLS-ER: EMA pair + store consistency.
- iCaRL / LwF / PODNet: distillation on new-task inputs, from a *frozen* previous-task model.
- DER++: stored logits.

SA-CLS combines them so that the slow EMA is the continuously-updated teacher on stream inputs, with no task-boundary
snapshot. The contribution claimed here is the **measurement** (beyond_store against a store-only learner and
retrieval, with retrieval-enabled and retrieval-disabled inference reported separately) and the **mechanism
attribution** (EMA vs function replay vs stream anchoring). It is not the loss.

## 8. Status after the discovery runs (2026-12-10; RESULTS.md, FAILED.md FE-2)

| test | result |
|---|---|
| K1 | **Passed against retrieval and store-only learners at an equal number of items. Failed against stronger comparators.** Bytes-matched: −0.065 at 0.5 % (CLIP, 3 seeds), +0.01-0.03 at 2-10 %. Exact all-data SLDA on CLIP is higher. On CIFAR the random-2048 exact head (0.404) is higher than SA-CLS (0.242 / 0.331). |
| K2 | Positive but tiny: +0.016 / +0.007 / +0.002 (CLIP, 3 seeds); +0.009 / +0.008 / −0.002 (CIFAR, 1 seed). |
| K3 | Passed: no plasticity cost (task-IL acquisition 0.607 vs 0.612). |
| K4 | Weak. On CIFAR, SA-CLS features beat GDumb and random features on novel classes (5-shot 0.343 vs 0.310 / 0.211). On CLIP there is no consistent gain over raw CLIP. |
| K5 | Passed: at M = N, no slow learner beats GDumb / joint on everything. |

**Decision: discard the anchor as a research line** (keep it as a free component). The working ingredient of
CLS-type consolidation is the slow EMA (H-D4).
