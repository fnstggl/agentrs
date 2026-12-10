# Round 8 (R8-HARD) — the regime where forgetting binds: DRAFT PLAN (not yet registered)

Written 2026-12-10 (session 3) after the operator's review question "have you found any decent ways to actually stop
catastrophic forgetting? and have you been searching broad enough?" and the reply "Yes, plan it". Status: **DRAFT for
the operator**. Nothing here is pre-registered. Predictions are frozen only after the benchmarks and learners exist
and dev tuning is done (§8), as in R5-R7.

## 0. Why this round (the self-review in one paragraph)

Rounds 1-7 searched the literature widely: 499 deduplicated papers in 11 mechanism classes (`lit/CONSOLIDATED_REVIEW.md`).
They also implemented the standard baselines (`src/clr/neural_*.py`: EWC, SI, GEM, A-GEM, OGD, GPM, PNN, experts,
continual backprop, ReDo, shrink-and-perturb, ER, MIR, DER++, CLEAR). The experiments were narrow in three ways:
- **Regime.** CPU-only synthetic streams of 2k-30k low-dimensional rows, networks at most 128 wide. At ≥ 1 MiB the
  replay buffer held the whole stream (C-R6-7), so forgetting barely occurred and replay ≈ retraining.
- **Candidates.** Every design came from one family: exact statistics, versioning, routing and protection.
  Representation learning was conceded early (REPORT.md Q6: "not demonstrated").
- **Follow-ups.** R6-R7 drilled into a +0.025 margin on one toy benchmark (E-B4).

What did work is known: freeze the features and learn the readout from cumulative statistics (exact,
joint-equivalent; ACIL / RanPAC / RLS); keep the data (replay, kNN); version per regime when the regime is
identifiable. The open problem is learning **features** continually under a **memory budget much smaller than the
stream**. No experiment so far has posed it. This round does.

## 1. Questions

- **Q1 (the core).** With features that must be learned and must change across tasks, and a memory budget of 0.04-10 %
  of the stream, which architecture gives the best retention × acquisition at each budget? Does any candidate beat
  the best matched replay baseline (ER / DER++ / GDumb) at ≥ 2 budgets on ≥ 2 families?
- **Q2 (the "freeze" answer, priced).** How close does a frozen pretrained encoder with an exact head get to joint
  training on the same streams, and what does it lose on data far from its pretraining (the from-scratch families)?
- **Q3 (memory efficiency).** At matched bytes, do compressed / latent buffers (more examples per byte) beat raw
  replay? Literature: REMIND, latent replay (lit M4). Untested by us because our budgets never bound.
- **Q4 (long horizon).** Over 1,000 task shifts, does replay keep its plasticity? Does adding plasticity maintenance
  (continual backprop, shrink-and-perturb, L2-init) to replay help retention and late acquisition, or only one of them?
- **Q5 (archive-free).** Does any method without a data buffer (regularisers, projection, sparse memory layers,
  distillation from a snapshot) retain a learned encoder's function on unseen old inputs? (Lit review Q2: no one has
  shown this. Expected answer: no. It is measured, not assumed.)

## 2. Families (new; E-B ladder numbering continues)

All are classification. Seeds decide the class / task order, sub-sampling, permutations or rotations, and model init.
The official test sets are touched only by sealed cells; dev tuning uses a validation split carved from the training
data. That is the "sealed" analogue for fixed public datasets: the test images are public, but which classes form
which task, in what order, is sealed.

| id | stream | why it binds | size | CPU cost / run (1 thread) |
|---|---|---|---|---|
| E-B13 | Split CIFAR-100, 20 tasks × 5 classes, class-incremental (single head, no task id at test); task-incremental read-out as a diagnostic | features learned from scratch; old classes need features new tasks overwrite; buffer 0.5-10 % of 50k | 50k train, 10k test | 0.15M-param CNN, 246 img/s → ~8 min / epoch-pass incl. replay; 1 epoch per task (online) ≈ 10-15 min with evaluation |
| E-B14 | Rotated + permuted MNIST, 1,000 tasks × 1,000 examples (domain-incremental), recurring tasks every ~100 | long horizon (DIRECTIVE E-B8: 1,000 shifts), plasticity loss (Dohare et al.), recurrence; buffer ≤ 1 % of the stream | 1M examples streamed | MLP 784-100-100-10 (89k params) at > 50k samples/s → 1-3 min |
| E-B15 | E-B13's split on frozen CLIP ViT-B/32 image features (512-d, precomputed once from the shared HF cache, read-only) | prices the "freeze" answer; same tasks, so E-B15 vs E-B13 isolates what representation learning costs | as E-B13 | feature extraction once (~10 min on the lane); runs seconds |
| E-B16 (pilot, optional) | sequential fact injection into SmolLM2-135M (shared HF cache): 200 synthetic facts, one at a time; retention of earlier facts + held-out perplexity | LLM-scale interference (lit Q2 / D §3.3) | small | CPU pilot only (≈ 4 sequences/s on 16 threads); full version needs a GPU |

Budgets: total persistent state measured by the evaluator (model, optimiser, buffer, statistics; R5 byte rule;
DIRECTIVE E-B12 counts optimiser state).
- E-B13, 0.15M-param CNN with SGD momentum (≈ 1.2 MB): {2, 4, 16} MiB, which leaves room for ≈ 290 / 1,000 / 5,000
  raw uint8 images (3 KB each) = 0.6 % / 2 % / 10 % of the stream.
- E-B14, MLP with momentum (≈ 0.7 MB): {1, 2, 8} MiB ≈ 400 / 1,750 / 9,800 raw images (784 B each) = 0.04 % / 0.2 % /
  1 % of the 1M-example stream.
- E-B15: matched to its head size, plus kNN at the same bytes.
- Calibration (§6.4) may change the backbone width; the budgets then move so that the buffer fractions stay the same.

## 3. Arms

Baselines are the literature's must-beat list (lit review §8.5), sized by the byte rule. One width per family, the
same backbone for every arm on a family.
- **References (not competitors):** joint (offline, all data), fine-tune (no protection), fresh per task.
- **Replay family:** ER (reservoir), DER++, GDumb (retrain on the buffer only), MIR. All existing except GDumb.
- **No-buffer family:** EWC, SI, LwF (new), GPM / A-GEM (A-GEM keeps a small episodic memory, counted in bytes).
- **Plasticity family:** continual backprop, shrink-and-perturb, ReDo (existing), L2-init (new). Each alone and each
  combined with ER (Q4).
- **Frozen-pretrained (E-B15):** RanPAC-style random projection + exact ridge / LDA head on cumulative statistics
  (`clr.analytic`), NCM, kNN, and the in-house exact learners (REX-0, VCEN V0+), which are exact heads on fixed
  features.

Candidates (new; built by a non-designing implementation team, as in R5):
- **C-LATENT (Q3):** latent replay. Lower layers learn on the first tasks then slow down (lr × 0.01); the buffer
  stores int8-quantised activations at the cut layer. Same bytes, 4-20× more examples than raw replay.
- **C-CLS (Q1, Q5):** complementary learning systems. A fast store (class-balanced compressed buffer + NCM head on
  current features) answers immediately. A slow network is consolidated at each task boundary by replay plus
  distillation from its own pre-task snapshot (logits on buffer and current data). Archive-free ablation:
  distillation only, no buffer.
- **C-REPLAST (Q4):** ER + continual backprop (utility-based reinitialisation of low-utility units), tuned jointly.
- **C-MEMLAYER (Q5):** a sparse key-value memory layer (product keys, top-k) between a slowly trained encoder and the
  head; only the top-k slots touched by a batch update. This is the literature's convergent "stable encoder → sparse
  keys → local writes" design (lit M6), with and without a buffer.

In-house R5-R7 candidates (VCEN, REX, CRISP, mech) enter only as E-B15 heads, where their model class applies.
They are not re-litigated on from-scratch families: they do not learn features.

## 4. Measurements

Per cell: final average accuracy over all classes seen (primary), average forgetting (max − final, per task), worst
forgetting, learning accuracy (just-after-task accuracy, i.e. plasticity), accuracy curve per task, bytes (measured),
CPU s. On E-B14 also late-stream acquisition vs a fresh learner (DIRECTIVE Level 3: ≥ 95 %) and recurrence savings.
Kill-and-restart (E-B11) at 2 points per cell. Level-3 checks as R5, reported, not expected to pass.

## 5. Decision rules (fixed now, so the round cannot drift into another E-B4)

- **Verdicts:** as R5-R7, paired over seeds. Advantage if lo > 0; reversed if hi < 0; equivalence margin ±0.01 on
  accuracy-scale metrics (0.02 was too coarse for E-B4-sized effects).
- **What counts:** a candidate "beats replay" only if it is ahead of the best replay-family arm at the same bytes
  at ≥ 2 of 3 budgets on ≥ 2 of E-B13 / E-B14.
- **Stopping rule:** an effect < 0.02 at 10 sealed seeds is reported and NOT followed up by a further confirmation
  round. Follow-ups go only to effects ≥ 0.02 or to a failure that blocks a question.
- **Scaling gate:** a candidate goes to the GPU tier (§7) only if it passes "beats replay" on CPU.

## 6. Engineering before any run (owner: coordinator + one BENCH / one IMPL agent)

1. **evalx v1.5:**
   - uint8 / float32 event payloads, since float64 CIFAR episodes are 1.2 GB each (16 workers ≈ 20 GB of 124 GB
     available);
   - dataset-backed families with a fixed public dataset plus seeded task order;
   - evaluation on the full test set after each task;
   - CHANGELOG, negative controls and tests rerun.
2. **Data:** CIFAR-100 and MNIST downloaded once into a gitignored local data directory, with sha256 recorded in the
   family manifest. CLIP ViT-B/32 features computed once from the shared HF cache (read-only, never modified), with
   sha256 recorded.
3. **Learners:**
   - a CNN backbone option for `NeuralLearner` (today MLP only);
   - new arms: GDumb, LwF, L2-init, C-LATENT, C-CLS, C-REPLAST, C-MEMLAYER;
   - a RanPAC head over `clr.analytic`;
   - byte accounting for uint8 / int8 buffers.
   - Tests: bitwise restart, byte constancy, one-task sanity vs joint.
4. **Calibration (dev seeds only):** joint, fine-tune and ER at the middle budget must separate clearly, else the
   family is re-sized before anything is registered:
   - E-B13: joint ≫ ER ≫ fine-tune, i.e. forgetting binds;
   - E-B14: fine-tune's late acquisition drops below a fresh learner's, i.e. plasticity loss is visible.

## 7. Compute

CPU tier (no GPU), CLR lane CPUs 48-55, 96-103, one numerical thread per process:
- **E-B13:** ~25 arm-budget configurations × 10 sealed seeds = 250 runs at ~15 min, about 4 h wall on 16 workers.
  Dev tuning is 8 settings × 1-2 dev seeds, about 5 h wall.
- **E-B14, E-B15:** about 1-2 h each.
- **E-B16 pilot:** a few hours.
- **Total:** about 1.5 days wall for engineering plus runs.

GPU tier, only with the operator's say-so:
- GPUs 2-3 are the CAM Reuse pool, lent on request; GPUs 0-1 are live CAM and never used.
- Runs: ResNet-18 on Split CIFAR-100 and Split TinyImageNet; continual fine-tuning / fact streams on SmolLM2-360M
  or Qwen3-0.6B.
- These run only for candidates that pass the CPU scaling gate.

## 8. Order of work

1. Engineering §6, with tests.
2. Calibration on dev seeds.
3. Dev tuning.
4. Freeze `reviews/R8/PREDICTIONS.json`: about 15 predictions, primary ones Holm-corrected.
5. Register the manifests; commit the pre-registration.
6. Sealed runs.
7. Report generated from raw files.
8. KB, REPORT.md, STATUS.md.

The E-B16 pilot runs in parallel after step 1 and is reported as exploratory.

## 9. Expected outcome, written before any of this exists ([HYP])

- From scratch, at the smallest budget, every method forgets heavily on class-incremental CIFAR. Replay-family arms
  lead the no-buffer arms by a wide margin (literature, van de Ven et al. 2022).
- E-B15's frozen CLIP + exact head beats every from-scratch arm on Split CIFAR-100 at a fraction of the bytes, with
  forgetting ≈ 0 by construction.
- Latent / compressed replay beats raw replay at the 1 MiB budget, and the gap closes by 16 MiB.
- Replay + continual backprop keeps late acquisition on E-B14 where ER alone declines; retention is unchanged.
- No archive-free arm retains a learned encoder's function (Q5: no).

If these hold, the practical answer for CAM is:
1. a good frozen encoder with exact heads;
2. a compressed buffer;
3. plasticity maintenance on whatever is trained;
4. retrieval for everything else.

Any of them failing would be the more informative result.

## 10. What this plan does not cover

- CAM integration. Part 6 stays as it is; nothing is deployed.
- Crucible 6 as a benchmark (DIRECTIVE §26: only after core mechanism tests succeed).
- Re-running the E-B4 line: Q-R7-1 is parked. It refines a < 0.06 effect on a 4-d synthetic cue.

## 11. Addendum 2026-12-10 — DIRECTIVE Part 7 §16 (operator)

Round 8 continues as the **Tier-1 diagnostic workstream** of the DNI programme (`dni/CHARTER.md`). It no longer
defines the mission. Changes:
- **Expandable architectures are added as arms:** progressive columns, a dynamically widened network with replay,
  and DNI candidates that reach promotion (`dni/CHARTER.md` "Confirmation mode").
- **Realistic budgets** (1-4M-parameter models, 10-20 % buffers) run next to the tight-memory budgets.
- **Replay and frozen-feature methods are baselines, not limits.**
- **Not the sole gate:** image-classification results alone do not decide whether a language-model architecture is
  worth pursuing. Tier 3 (team F) is a parallel workstream.
- **Rules:** CPU only. The §5 stopping rule stands.

Engineering and calibration are delegated to team R8 (`dni/teams/R8/`). Registration of R8 manifests and predictions
waits for calibration and for the wave-1 candidates.

## 12. Calibration notes from team R8 (2026-12-10; dni/teams/R8/CALIBRATION.md)

- E-B13 replay arms need the replay batch / iterations as a tuned knob: at replay batch 10 ER is flat between 4 and
  16 MiB (0.129 / 0.128); at 50 it is budget-sensitive (0.144 / 0.269).
- E-B15 (frozen CLIP ViT-B/32 + exact head) 0.765 vs from-scratch joint 0.446: the "freeze" answer dominates Split
  CIFAR-100; a linear head fine-tuned on the same frozen features forgets to 0.048 (task-IL 0.926).
