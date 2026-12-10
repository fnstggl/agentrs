# DNI frontier (keep this short; the coordinator updates it at every milestone)

Last update: 2026-12-10 ~06:30 UTC, mid wave 1 (A, RD, I1, J, KS landed; critics K-A, K-I1 done). Section 7 lists the wave-1 findings.

## 1. Established (with where the evidence lives)

- **Exact cumulative learning, restricted class.** A linear readout over fixed or versioned features, trained from
  cumulative sufficient statistics:
  - it is exactly joint-equivalent, restart-safe and bitwise reproducible (THM; E-A1; REPRO-1);
  - it beats the best matched baseline only where its model class is right (E-B1: 1.000 vs 0.856, R5);
  - it is known prior art (RLS, ACIL, RanPAC).
- **Retention without feature learning is solved; with feature learning it is not.** Literature (lit/CONSOLIDATED_REVIEW.md
  Q2): no archive-free method keeps a learned encoder's function on unseen old inputs, and replay is the empirical frontier
  at every scale tested. Theorem: exact protection in fixed capacity consumes plasticity (protected-rank counting; Shan et
  al. anterograde interference).
- **Memory beats our candidates at equal memory and information.** Replay / kNN / exact ridge tie or beat every
  candidate on E-B3 … E-B12 (R5, R6). On those streams the budgets never bound (C-R6-7).
- **Structure must be given for mechanism wins.**
  - With the public layout, E-B4 mech-layout scores 0.928; without it, −0.321.
  - With a clean cue, its margin is matched by a longer-trained replay and beaten by a cue-routed exact ridge.
  - Only under a noisy cue does it beat every layout-given baseline (+0.031 to +0.096, R7).
- **Recurrence.** Versioned learners re-use recurring regimes (E-B6 savings 0.83-0.88 vs −0.47) when regimes are
  identifiable.
- **CAM.** Neural parametric learning beats CAM's initial weights on informative tasks but never beats retrieval of the
  same verified experience (0/30 Holm-corrected Level-6 passes). The rehabilitated copy is not better than existing CAM.
- **Persistence.** Every arm restarts bitwise (1,000/1,000 sealed cells).

## 2. Failed (details in FAILED_IDEAS.md)

- Projection / null-space protection: exact on stored probes, but held-out old-task error rises (ICL-MATH E2: 192/200
  runs; off-probe drift 0.15-0.84).
- CRISP box certificates protect boxes, not capabilities.
- VCEN V1 grows state (3.5-29 MiB) without accuracy gains; its E-B3 "wins" reversed at matched bytes (R6).
- REX: the commit gate is near a coin flip, and it crashes on E-B9.
- Exact backfill on E-B7 equals joint retraining and still forgets 0.46-1.74 (capacity interference).
- The E-B4 confirmation line: 3 rounds spent on a +0.025 effect on a 4-d synthetic cue.

## 3. Unknown — the questions that matter now

1. Can any architecture keep learning **new nonlinear features** and retain old capabilities on **unseen** inputs, under
   growth, with or without a buffer? (Never seriously tested by us: R1-R7 used fixed features or small MLPs on streams
   where memory never bound.)
2. Does function-preserving growth (f_new = f_old at expansion) plus a training invariant stronger than
   initialisation (protected regions, immutable dependencies, certified activation) retain **and** acquire?
3. Can old features be kept immutable while new features build on them (phi_new = [phi_old, psi(phi_old, x)]), and can
   historical statistics be **transported** exactly when the representation changes?
4. Does a slow consolidated learner (CLS) generalise beyond its fast memory, i.e. intelligence beyond retrieval?
5. Can learners discover reusable mechanisms and compose them **without** a given layout?
6. Can a small pretrained LM gain capabilities in its weights, beyond retrieval, keep its original capabilities and keep
   the gain across a restart?

## 4. Strongest architecture right now

**Leading candidate (discovery, critic pending): Team D's EGL v1 with perception learned from task feedback.** It is a
neuro-symbolic library learner:
- a neural perception module trained only from task feedback (no labels): 0.940 vs 0.945 supervised;
- frozen counting-table / program modules grown by MDL with a noise model;
- composition by discrete search.

On MNIST-rendered compositional tapes it solves held-out depth-3 compositions at 0.630 (0.848 with a frozen-CLIP
perception head). Every retrieval / fixed-feature / perfect-memory baseline scores ≈ 0 there, and it has zero
forgetting by construction. It is the first system in the lab whose learned component is load-bearing AND which does
something memory cannot.

Caveats:
- the primitive class matches the generator;
- the benchmark was designed by the same team;
- it is curriculum-dependent (`newfirst` needs inversion, which fails under perceptual noise);
- critic K-D2 is testing label leakage through feedback, the equal-width random-feature perception control, and a
  second benchmark.

**Elsewhere:**
- On class-incremental image streams no learned method beats fixed (random or pretrained) features + an exact head
  (0.35-0.40 from scratch; 0.77 on CLIP). Versioning ties the joint exact head.
- On LMs, the only beyond-retrieval signal is Team F's (in progress).

## 5. Its most important limitation

The bar every feature-learning claim must now clear: **learned features must beat equal-width random features with an
exact cumulative head**, not just fine-tuning or small-buffer replay.

It does not learn features and does not compound. It stores data instead of developing intelligence, and that is
exactly the objective it cannot meet.

## 6. Next experiments and why

1. **Tier-1 calibration (R8-ENG).** Make Split CIFAR-100 and 1,000-task MNIST bind (joint ≫ replay ≫ fine-tune) so
   that feature-learning claims can be tested at all.
2. **Wave-1 discovery prototypes (dev data only):**
   - developmental growth with a protected-region invariant (Team A);
   - immutable feature families plus representation transport (Team RD);
   - fast / slow consolidation that must generalise beyond its memory (Team E);
   - continual knowledge and skill injection into SmolLM2-135M (Team F);
   - mechanism discovery and composition without a layout (Team D).

   Why: each is the first direct test of a question in §3, and their outcomes decide which families get more
   resources.

## 7. Wave-1 findings (discovery mode; see HYPOTHESES.md for evidence)

- **Label-free certified isolation does not beat simple alternatives.**
  - Team A's CRG-D gives near-zero forgetting where tasks are separable.
  - But critic K-A showed that a trivial nearest-mean router with fresh columns does as well there and better where
    tasks overlap (0.759 vs 0.675, reproduced), and dense + replay is better still (0.866).
  - Theory note kept: any label-free certified region pays ≥ 1 − α − TV.
- **Fixed feature families are mostly dimension growth.** Equal-size random families recover ~78 % of the held-out probe
  rise (RD).
- **Statistics can follow a drifting encoder approximately; exactly only if the change is linear** (RD-1).
  - Transport error compounds (93 % → 60 % of the gap closed over 7 tasks).
  - Without data, new features cannot give old tasks backward transfer (RD-4).
  - Critic review pending.
- **LIBRA's "compounding" is mostly skill caching** (critic K-I1): a cache-only ablation keeps ~89 % of the gain. The
  compute-matched evaluation framing is kept for the PolicyDesk demo.
- **Benchmarks.** Published agent-learning benchmarks mostly cannot separate contextual from parametric learning. Team J's
  PolicyDesk-1k is designed to, and Team G is running its feasibility gates.
- **Retention theory (Team H).**
  - The impossibilities that bind EXPANDABLE designs are about selection (information), backward transfer without an
    archive (statistical completeness: at most two of {exact head over all past data, grown features, old heads using
    them}) and depth in immutable libraries (error budget). None is about capacity.
  - Versioned growth with exact per-version statistics retains every version bitwise and acquires at a fresh
    learner's level. Its label-free loss is exactly the selection error: 0.176 on CLIP Split CIFAR (oracle 0.956 vs
    0.780). The open problem for this family is task / version selection, not forgetting.
- **Lab data artifact.** mnist_shift rotations were separable from a resampling fingerprint. Overlap conclusions from
  them are re-labelled, and `rot_mode="smooth"` now exists.
- **Growth triggers for isolation all lose on mixed streams** (A: ITG 0.746, separability trigger 0.816 vs dense +
  replay 0.856). On separable streams, isolated experts with a trivial router win (0.865).
- **Versioned growth adds nothing on class-incremental streams** (Team H wave 2). Its best label-free selector only ties
  the single joint exact head (CLIP 0.777 vs 0.774; from scratch 0.391 vs 0.393). It keeps zero version forgetting
  and fresh-level plasticity, which pay only with legitimate task context or separable tasks.
- **Compositional discovery is real but symbolic** (critic K-D). EGL's Tier-2 result reproduces, but a no-gradient
  lookup-table version matches it. Gradient learners (including an in-context transformer) score ≈ 0, because
  balanced permutive rules give zero first-order gradient. This is a property of the benchmark's rules as much as of
  the learners.
- **The first LM signal beyond retrieval** (Team F, in progress, n = 32). Rule ∘ learned fact from weights 0.66 vs a
  self-decomposing retriever 0.34; write-time closure gives latent two-hop 0.46 vs plain LoRA 0.23. Iterative
  retrieval still wins (0.88-1.00).
- **Decisive Tier-1 negative for RQ-B on CIFAR from scratch** (Team E, E3, 3 seeds, pre-registered card). Learned
  residual features on a random-2048 base lose to a byte-matched wider random dictionary (0.372 vs 0.417, 0/3). The
  best variant ties a random dictionary at 1.9x the bytes. The cause is representation forgetting: a full-archive
  recompute gives 0.452 vs 0.541 with jointly trained features. **On MNIST rotations, learned features win in both
  rotation modes** (+0.041 / +0.034 vs byte-matched RF-wide, 3/3 each; better on far unseen angles). Where task
  structure is shared and low-dimensional, learning helps; on diverse class-incremental images it does not yet.
