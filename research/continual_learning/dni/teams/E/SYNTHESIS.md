# Team E — synthesis: complementary learning systems as computational mechanisms (RQ-D, Family 2)

Scope: what fast-store + slow-learner systems actually compute, what evidence says they generalise *beyond* what
the store holds, and what happens when their mechanisms are combined. Biology is used only where it yields an
implementable rule. Numbers carry their setting; "[src]" facts were read from the primary source (URLs in §6),
"[prior]" facts come from the lab's earlier review `lit/B_preservation_replay_biology.md`.

## 1. The question, stated computationally

Let the stream deliver N labelled experiences; a fast store keeps M ≪ N of them (or a compressed code of them); a
slow learner f_θ is updated from the stream and from the store. "Intelligence beyond retrieval" has a precise,
testable meaning:

    beyond_store = Acc(f_θ on inputs NOT in the store) − max( retrieval over the store , best learner trained ONLY on the store )

The second term matters. kNN in pixel space is a straw man for images: a CNN trained only on the store (GDumb) has
the same inductive bias as the slow learner. Only a positive gap over **both** says that the slow learner's weights
hold information that the store no longer holds. That information was absorbed from the N − M experiences that were
seen once and then discarded.

Two corollaries frame the whole literature:
- **Generous memory (M = N).** A store-only learner *is* joint training. A slow learner cannot beat it except through
  curriculum effects. "Beyond retrieval" then reduces to "parametric inductive bias beats non-parametric lookup in a
  fixed space". That is representation learning, not consolidation.
- **Binding memory (M ≪ N).** Consolidation can add information only if (a) acquisition extracted it from unstored
  data, and (b) later updates did not erase it. Every method below is a different bet on (b).

## 2. The eleven questions for the papers that bear on this

Answers are compressed: Solves / Retains / Assumes / Inference info / Representation learns? / Grows? / Protected? /
Forward transfer / Restart / Scale / Why it cannot already meet our objective.

**McClelland, McNaughton & O'Reilly 1995 (CLS)** [src]
- *Solves:* explains why fast hippocampal storage plus slow interleaved neocortical learning avoids catastrophic
  interference while still extracting structure.
- *Retains:* hippocampal traces that decay at rate D_h and are reinstated offline with p(t) = r_h·S_h(t). Cortical
  strength follows dS_c/dt = C·S_h(1 − S_c) − D_c·S_c.
- *Assumes:* gradual, interleaved exposure and a small learning rate. The slow rate is the key derivation: "smaller
  learning rates increase the effective sample size by … taking a running average over a larger number of recent
  examples".
- *Inference info:* the cortex alone for consolidated knowledge.
- *Representation learns?* Yes, in toy networks.
- *Grows?* No.
- *Protected?* Only by interleaving. Focused learning of "penguin" made the network treat "all animals … as having
  these same characteristics".
- *Forward transfer:* yes, in the toy model. "Sparrow", taught only "isa bird", inherits the other bird relations.
- *Restart / scale:* none / toy.
- *Why not enough:* it assumes that what is replayed covers the old distribution. It gives no rule for a bounded
  store.

**Kumaran, Hassabis & McClelland 2016** [src]
- *Solves:* adds (i) fast neocortical learning of **schema-consistent** items and (ii) **prioritised** replay
  (reweighting experience by surprise, reward or information).
- *Retains:* the same as CLS, plus REMERGE-style recurrent similarity over traces ("generalisation at retrieval").
- *Key computational content:* with the same small learning rate, schema-consistent items produce large weight
  changes. Learning speed depends on the network's state (Saxe et al. 2013).
- *Why not enough:* it is a theory. It says neither when an item is schema-consistent in a deep net nor how to
  measure it.

**Shin et al. 2017, DGR** [src]
- *Solves:* exemplar-free replay. The solver is trained with r·CE(real) + (1 − r)·loss(S(x'), S_old(x')), with
  x' ~ G_old.
- *Retains:* a generator.
- *Assumes:* the generator reproduces the input distribution ("performance heavily depend[s] on the quality of the
  generator").
- *Representation learns?* Yes.
- *Protected?* Only as well as the generator.
- *Scale:* MNIST / SVHN. Pixel DGR collapses on CIFAR-100 class-IL (9.67 vs 7.71 without replay) [prior].
- *Why not enough:* generator quality is the whole problem. The generator itself forgets.

**van de Ven et al. 2020, BI-R** [src]
- *Solves:* generative replay that scales to CIFAR-100. It uses replay through feedback (a classifier-VAE),
  class-conditional GMM latents, context gating of the decoder, internal (hidden-layer) replay, and distillation at
  T = 2.
- *Assumes:* conv layers **pre-trained on CIFAR-10 and frozen**. The authors: "the rigid, pre-trained convolutional
  layers likely restrict the ability of the model to learn out-of-distribution inputs".
- *Result:* Split CIFAR-100 class-IL 34.4 % (BI-R+SI). Exemplar ER with 100 per class reaches 37.57 vs BI-R 25.81
  [prior].
- *Why not enough:* the representation below the replay layer does not learn. It still trails stored exemplars.

**Pellegrini et al. 2020, latent replay** [src]
- *Solves:* cheap rehearsal by storing activations at an intermediate layer and freezing the layers below it.
- *Result:* CORe50 NICv2-391, 1,500 stored patterns:
  - native image rehearsal 77.3 %;
  - latent at conv5_4/dw 72.2 %;
  - latent at pool6 59.8 %;
  - DSLDA 48.0 %.
- *Assumes:* an ImageNet-pretrained MobileNet. Stored activations "age", leaving a 4-5-point gap to native
  rehearsal.
- *Why not enough:* the representation is frozen where memory is cheap. Where the representation learns, memory is
  expensive.

**Hayes et al. 2020, REMIND** [src]
- *Solves:* streaming class-IL on ImageNet. It stores product-quantised mid-level tensors (32 codebooks × 256 codes,
  1 byte each), so 959,665 compressed samples fit in the memory of 10,000 images.
  - Replay: 50 reconstructed samples per new sample, with random resized crops and manifold mixup in latent space.
  - The lower network G is trained on 100 base classes and then frozen.
- *Result:* Ω_all 0.855 vs SLDA (a streaming class-mean + shared covariance on the same features) 0.752, iCaRL 0.306,
  offline 0.929.
- *Why not enough:* its stated assumption is that "low-level visual representations must be highly transferable".
  The quantiser is fit on base data only.

**Arani et al. 2022, CLS-ER** [src]
- *Solves:* task-free class-IL with a working model plus two EMA models, θ_i ← α_i·θ_i + (1 − α_i)·θ_W, applied with
  probability r_i (r_P > r_S).
  - The working model gets a consistency MSE on buffer logits toward whichever EMA model gives the true class the
    higher probability.
  - Inference uses the stable EMA.
- *Result:* S-TinyImageNet, buffer 500: ER 9.99, DER++ 19.38, CLS-ER 31.03. S-CIFAR-10, buffer 200: 44.79 / 64.88 /
  66.19.
- *Assumes:* per-setting tuning. With 50-100 epochs per task, the stable time constant is ≈ 0.6 of a task.
- *Comparators:* no buffer-only or kNN comparator.
- *Why not enough:* the protected function is anchored only at buffer points. EMA slows drift but does not bound it.

**Pham et al. 2021, DualNet** [src]
- *Solves:* a slow learner trained by self-supervision (Barlow Twins) on the buffer, and a fast supervised learner
  that modulates slow features with input-conditioned masks.
- *Result:* online, task-free Split miniImageNet: ER 22.6, DER++ 23.2, DualNet 37.6.
- *Why not enough:* SSL on a small buffer cannot learn more than the buffer contains. Its slow learner sees only
  the store.

**Kemker & Kanan 2018, FearNet** [src]
- *Solves:* class-IL on fixed ResNet-50 features.
  - HC is a nearest-exemplar store of recent classes.
  - mPFC is an autoencoder + classifier, consolidated every K = 10 sessions on HC data plus pseudo-examples decoded
    from per-class Gaussians in its own code space.
  - A BLA gate chooses HC or mPFC at inference.
- *Result:* Ω_all 0.947 on CIFAR-100 vs iCaRL 0.749. **A 1-NN over all stored features, 4.1 GB: 0.729 vs FearNet
  0.923.** This is the one clean case in the literature where a consolidated model beats store-everything retrieval,
  in a fixed pretrained space.
- *Why not enough:* features never learn. The Gaussian class model and full covariances dominate memory. Gate errors
  are large (an oracle gate gives 1.002).

**Tadros et al. 2022, SRC** [src]
- *Solves:* exemplar-free "sleep" consolidation.
  - The trained ReLU net is converted to a spiking net.
  - Input is Poisson noise at the stored *mean* input.
  - Hebbian rule: +inc when pre and post spike, −dec when post spikes without pre.
- *Result:* class-IL MNIST 48.5 vs fine-tune 19.5, rehearsal 79.9, rehearsal+SRC 86.5. iCaRL K = 100: 65.5 → 78.1;
  K = 1,000: 90.6 → 91.1.
- *Why not enough:* gains shrink as the buffer grows. Conv layers are frozen and parameters come from a genetic
  search.

**Memory reconsolidation in ML** [src]
- No credible method implements retrieval-triggered lability.
- The nearest are periodic *rewriting* of stored items or targets: X-DER's logit revision; Khan et al. 2024's
  re-distilled "re-consolidated" samples.
- Computationally, reconsolidation = **refreshing a stored trace through the current model when it is replayed**.

**Dohare et al. 2024, continual backprop** [src]
- *Solves:* loss of plasticity, not forgetting.
  - Utility u ← η·u + (1 − η)·|h|·Σ|w_out| (η = 0.99).
  - Each step, a fraction ρ of mature (age > m) lowest-utility units is reinitialised: incoming weights random,
    outgoing weights zero.
- *Result:* class-incremental CIFAR-100 with all data retained: 76.1 %, plasticity loss "eliminated".
- *Why not enough:* it says nothing about retention under a bounded store. Resetting units destroys whatever they
  stored.

**GDumb (Prabhu et al. 2020) and buffer-only / NCM comparators** [src]
- GDumb retrains from scratch on a class-balanced buffer:
  - Online Split CIFAR-10, k = 500: 45.8 vs ER 33.1.
  - Multi-epoch S-CIFAR-100, 10 tasks, ResNet-18 (X-DER tables; column mapping moderate confidence):
    | Buffer | GDumb | ER | DER++ | X-DER | joint |
    |---|---|---|---|---|---|
    | M = 500 | 9.98 | 22.10 | 38.25 | 49.93 | 70.4 |
    | M = 2,000 | 20.66 | 38.58 | 53.63 | 59.14 | 70.4 |
- Mai et al. 2021: swapping the softmax for NCM over buffer features helps every online replay method (ER 14.6 →
  20.9 at M = 2k, CIFAR-100).
- Janson et al. 2022: a frozen ViT plus NMC with **no buffer** gives 83.7 on Split CIFAR-100, matching DER++ (83.9).
  It loses badly off the pretraining distribution (ImageNet-R: NMC 55.6 vs ER 65.2).

## 3. What the evidence says about "beyond retrieval"

1. **Multi-epoch class-IL with a bound memory: yes, by a large margin.** DER++ and X-DER beat GDumb by 18-40 points
   at M = 500-2,000 on S-CIFAR-100. Their weights keep information that the buffer does not. The mechanism common to
   all the winners is that **function values (logits) are replayed, not only labels**, and in X-DER and CLS-ER those
   targets are revised or averaged over time.
2. **Online single-pass: often no.** GDumb beats ER and MIR online. When acquisition is weak (one pass), little
   unstored information enters the weights in the first place, so there is nothing to consolidate. *Acquisition
   strength bounds consolidation gain.*
3. **Strong fixed features: retrieval / statistics are as good as learning.** Janson's NMC ≈ DER++, and SLDA is
   within 10 Ω points of REMIND. FearNet beats 1-NN only by **compressing** (a class-Gaussian generative model)
   *and* consolidating into a classifier. That is still a fixed-feature win.
4. **Out of the pretrained distribution, learning the representation wins** (Janson, ImageNet-R). This is where
   "beyond retrieval" has room: retrieval quality is capped by the feature space, and only a learner can move it.
5. **No paper reports, in one setting, all four of: slow learner, retrieval-only over the same store, a learner
   trained only on the store, and retrieval-enabled inference in the learned space.** CLS-ER, DualNet, BI-R and SRC
   report none of the store-only comparators. That gap is exactly the lab's decisive measurement (§5), so we have to
   produce it ourselves.

## 4. Mechanisms, decomposed, and what happens when they are combined

Every method answers five independent questions. Writing them as axes shows which combinations are coherent.

| axis | options seen | consequence |
|---|---|---|
| A. what the fast store holds | raw exemplars (ER, GDumb); exemplar + logits (DER++); compressed latents (REMIND, latent replay); a generator (DGR, BI-R); class statistics (FearNet, SLDA); the mean input only (SRC) | the information bound of replay; compression multiplies coverage only if the code space is stable |
| B. what the slow learner is trained on | stored labels; stored function values; an EMA teacher's function (CLS-ER); SSL on the store (DualNet); generated / pseudo samples; noise-driven Hebbian (SRC) | function targets transfer "dark knowledge" about class geometry; labels do not |
| C. where the old function is anchored | store points only (all replay); store + **incoming stream inputs** (LwF / iCaRL-style distillation, the old model's outputs on new data); generated points; latent mixup (REMIND) | anchoring only at stored points is the sample-not-function failure the lab already found (F-R-1, 192/200 runs) |
| D. which parameters are slow | EMA of everything (CLS-ER); frozen lower layers (REMIND, BI-R, FearNet, latent replay); small learning rate (CLS 1995) | freezing gives exact stability and kills representation learning below the cut |
| E. inference | slow model only (CLS-ER); fast/slow gate (FearNet); fast modulates slow (DualNet); NCM over the store in slow features (iCaRL, SCR) | retrieval-enabled inference in a learned space combines both systems; it must be reported separately |

### Combinations and their predicted interactions

- **EMA slow model (D) + function-valued replay (B) + stream anchoring (C).**
  - The EMA is the ML version of McClelland's small learning rate. A stable model with time constant τ is a
    Polyak average of ~τ working-model iterates. It integrates the stream at an effective sample size larger than
    the store, which is exactly the "running average over more examples" argument.
  - It does not prevent the *working* model from drifting off-store; it only delays that drift reaching the stable
    model.
  - Adding the stable model's old-class outputs on the **incoming** inputs as a target constrains the old function on
    a support that is dense, fresh every step and costs no memory.
  - Prediction: forgetting off-store falls. The new task's acquisition may fall too, because the LwF bias
    (old-class logits held up on new-class images) competes with the new-class cross-entropy.
  - This is our Proposal E1. Its decisive risk is plasticity, which must be measured.
- **Compressed latent store (A) + representation learning (D unfrozen).**
  - Incoherent without one of two things:
    - (i) **transport** of stored codes when the encoder changes (Team RD, H-B2);
    - (ii) **reconsolidation**: re-encoding the raw trace through the current encoder when it is replayed. This needs
      the raw input, which undoes the compression.
  - REMIND, latent replay and BI-R all chose a frozen encoder for this reason.
  - Prediction: under representation learning, stored latents age (Pellegrini measured a 4-5-point cost even with
    the encoder frozen after one batch).
- **Generative replay (A) + slow consolidation.**
  - Generative and pseudo-sample replay works in a fixed feature space (FearNet, BI-R internal replay) and fails in
    pixels on natural images (DGR on CIFAR-100).
  - The generator is itself a continual learner, so combining it with a slow learner only moves the problem.
- **Continual backprop (plasticity) + consolidation.**
  - CBP resets low-utility units. In a CLS system the reset must happen in the *working* model only, so the stable
    EMA blends the reset in slowly.
  - Utility must then be measured on store + stream, or units that serve old classes (low utility on current data)
    are reset first.
  - This is a real conflict: CBP's utility is computed on current data. *Prediction:* naive CBP + replay raises
    forgetting. A utility computed on the store fixes that.
- **Schema-consistent fast learning (Kumaran 2016) + NCM over learned features.**
  - The deep-learning version of "schema" is a representation in which new classes are already linearly or
    centroid-separable.
  - Then a new class can be written *immediately* as a class mean, which is the fast system, with no gradient step.
    The slow system improves the features over time.
  - This predicts that the retrieval-enabled NCM-in-learned-features mode should beat both raw retrieval and the
    parametric head when the store is small. It also predicts that novel-class few-shot NCM accuracy measures how
    much "schema" the slow learner has built.

## 5. What our decisive test must contain (and why the lab's 0/30 is not yet contradicted)

The CAM result (0/30) compared parametric learning with retrieval of the same verified experience when *memory never
bound* and the comparator could hold everything. §1 predicts that outcome. So the discriminating experiment varies M
from binding (0.5-10 % of the stream) to generous (100 %) and reports, on validation inputs the store does not
contain:
- (a) the parametric slow learner (retrieval disabled);
- (b) kNN / NCM over the store in raw and in random-network space (retrieval only);
- (c) a learner trained only on the store (GDumb), best checkpoint;
- (d) kNN / NCM over the store in the slow learner's features (retrieval enabled);
- (e) novel-class few-shot NCM (representation generalisation to classes never trained);
- (f) unseen transforms (rotation angles absent from the stream).

Predictions:
- beyond_store > 0 at binding memory for function-replay learners (DER++, CLS-ER) and ≈ 0 or < 0 for ER with short
  acquisition.
- beyond_store ≤ 0 against GDumb at M = N.
- Retrieval-enabled NCM in learned features ≥ the parametric head at small M (head bias).

## 6. Sources (primary, read for this synthesis)

- McClelland et al. 1995: stanford.edu/~jlmcc/papers/McCMcNaughtonOReilly95.pdf
- Kumaran et al. 2016: web.stanford.edu/~jlmcc/papers/KumaranHassabisMcClelland16FinalMS.pdf
- DGR: arxiv.org/abs/1705.08690
- BI-R: PMC7426273
- Latent replay: arxiv.org/abs/1912.01100
- REMIND: arxiv.org/abs/1910.02509
- CLS-ER: arxiv.org/abs/2201.12604
- DualNet: arxiv.org/abs/2110.00175
- FearNet: arxiv.org/abs/1711.10563
- SRC: PMC9755223
- Khan et al. 2024: arxiv.org/abs/2404.14588
- Dohare et al. 2024: PMC11338828 and arxiv.org/abs/2306.13812
- GDumb: robots.ox.ac.uk/~tvg/publications/2020/gdumb.pdf
- X-DER: arxiv.org/abs/2201.00766
- SCR: arxiv.org/abs/2103.13885
- Janson et al.: arxiv.org/abs/2210.04428

Corrections to the earlier lab review (`lit/B_preservation_replay_biology.md` §7, CLS row):
- "the consolidation into weights step is an assumption" is too strong for multi-epoch class-IL. X-DER's GDumb vs
  DER++ gap (≥ 18 points) is direct evidence that replay-trained weights hold more than the buffer.
- It remains unestablished for online / single-pass streams and on strong fixed features.

## 7. What our discovery runs add (2026-12-10; details in RESULTS.md)

1. **The four-comparator measurement that the literature lacks (§3.5) now exists for three tiers.** It compares the
   slow learner with retrieval-only, store-only (GDumb), bytes-matched and exact all-data statistics.
2. **CLS theory's central computational claim holds in ML form, and its active ingredient is the slow average.**
   - Going from ER to ER plus a stable EMA used at inference gives +0.14 / +0.08 / +0.06 at 0.5 / 2 / 10 % memory
     (CLIP tier, 3 / 3 seeds).
   - Consistency to the EMA (CLS-ER) adds +0.01-0.03. The stream anchor of PROPOSAL E1 adds +0.002-0.016.
   - McClelland's "small learning rate = running average over more examples" is the mechanism that keeps unstored
     information. The replay loss variants are second order.
3. **Beyond-store knowledge is real but not unique to networks.**
   - At an equal number of stored items, consolidated learners beat retrieval and store-only learners whenever
     memory binds.
   - In a strong fixed feature space (frozen CLIP), exact all-data sufficient statistics beat every consolidated
     learner (SLDA 0.769 vs SA-CLS ≤ 0.769, and far below it at binding memory). At matched persistent bytes the
     network's advantage over storage is ≈ 0.
   - The literature rarely runs this comparison. Where it does, FearNet vs 1-NN and REMIND vs SLDA are both
     fixed-feature results.
4. **Where consolidation is still necessary, after the critic's control** (a wide random dictionary + an exact
   ridge head):
   - On CIFAR from pixels, the 2,048-d random head (0.404) beats every consolidated learner (≤ 0.353). Only
     equal-width (256-d) random statistics are beaten (0.23).
   - Only on MNIST rotations does consolidation beat every comparator:
     - DER++ at 2 % memory 0.906 / 0.898 vs random-2048 ridge 0.867 / 0.877 (2 seeds), with ~8× fewer bytes;
     - unseen far rotations 0.76 / 0.67 vs 0.65 / 0.59.
   - This is the regime where classes are multimodal across transforms and a linear statistic over fixed features
     cannot interpolate.
5. **Statistics and networks combine (PROPOSAL E2).**
   - All-data class prototypes computed at acquisition go stale as features drift.
   - Moving them by the drift of a few stored anchors (reconsolidation as first-order transport) beats both stale
     prototypes and store-only NCM at binding memory.
   - With enough anchors, a transported all-data LDA reaches the frozen-encoder SLDA level.
   - This is the CLS combination that §4 predicted to be coherent only with transport. It connects RQ-D to Team RD's
     H-B2.
