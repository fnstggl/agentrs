# R8 calibration (reviews/R8/PLAN.md §6.4) — dev seeds only, UNREGISTERED

Written by team R8 (Round 8 engineering, Tier 1), 2026-12-10. Everything here is dev-seed evidence (seeds 0 / 1;
the validation split is the scored "sealed" split; the official test sets were never loaded by any calibration
cell). Nothing is registered, no prediction is frozen, no sealed cell ran. Numbers come from the evalx cell files
under `dni/teams/R8/runs/calib/<cell>__s<seed>/` (all through `clr.evalx.runner.run_cell`: separate learner process
as uid nobody, canaries, purity probes, kill-and-restart at the middle and final rows, evaluator-measured bytes and
CPU); the generated table is `runs/calib_table.md` (`python dni/teams/R8/calib.py report`, metrics recomputed with
the current evalx v1.5 code); every cell is also a line of `dni/lab/LOG.jsonl` (team R8, hypothesis R8-CALIB).

## Setup that was calibrated

| family | stream | learner backbone (same for every arm of a family) | eval config |
|---|---|---|---|
| E-B13 | Split CIFAR-100, 20 tasks x 5 classes (seeded class order), 450 train images / class, 1 pass, batch 10; class-incremental single 100-way head | ConvNet (40, 80, 160) GroupNorm, 0.162M params, 15.9M MACs; SGD lr 0.03 momentum 0.9 (lr probe on preset `small`) | row after every task; sealed = 40 val images / class, dev_anchor 10; curve_points 4; single_per_cap 4; fresh reference on |
| E-B14 | permuted MNIST, 1,000 tasks x 1,000 images, batch 10; domain-incremental 10-way head | ImageMLP 784-100-100-10 (89.6k params); SGD lr 0.01 momentum 0.9 | row every 50 tasks; sealed 100 val digits / task, dev_anchor 20; curve_points 2; single_per_cap 1; fresh reference on |
| E-B15 | E-B13's exact stream on frozen CLIP ViT-B/32 image_embeds (512-d float32) | exact heads (RanPAC-style 2048 ReLU projection + ridge, NCM, kNN) and a linear head | as E-B13 |

Budgets (evaluator-measured serialised state incl. SGD momentum; `clr.baselines.sizing.size_vision_for_budget`):
E-B13 ER buffer 256 / 934 / 5,001 images at 2 / 4 / 16 MiB (0.57 / 2.1 / 11.1 % of the 45k stream; DER++ 227 / 827 /
4,427; GDumb 257 / 936 / 5,014). E-B14 ER 405 / 1,713 / 9,561 at 1 / 2 / 8 MiB (0.04 / 0.17 / 0.96 % of 1M).
Realistic conditions (DIRECTIVE Part 7 §16.2): ConvNet (96, 192, 384) = 0.87M params with a 10 % buffer (4,500
images, ~21 MB); MLP 784-1000-1000-10 = 1.8M params. Expandable conditions (§16.1): progressive columns (16, 32, 64)
per task with laterals (grows to ~1.1M params at 20 tasks) with and without a 16 MiB-sized replay buffer, and a
ConvNet widened at every boundary from (16, 32, 64) by (8, 16, 32) with a 16 MiB-sized replay buffer.

## Verdicts (PLAN §6.4)

**E-B13 — forgetting binds: PASS (2 dev seeds for fine-tune / ER, 1 for joint).** Final class-incremental accuracy
over the 100 classes (validation, 3,997 images): joint 0.446 >> ER 4 MiB 0.129 / 0.131 (seeds 0 / 1) >> fine-tune
0.033 / 0.014. Task-incremental read-out (diagnostic, recomputed offline from the stored outputs): joint 0.866,
ER 0.642 / 0.643, fine-tune 0.226 / 0.202. The joint reference is trained offline at the end (10 epochs over all 45k,
batch 32, one end_task call of ~20 min); its intermediate rows are online fine-tuning and are not a reference.

**E-B14 — plasticity loss visible: PASS, strongly regime-dependent (2 dev seeds).** Acquisition at the END of each
task's own segment (evalx v1.5 `segment_end`) against a FRESH learner trained on the same 1,000 images:
- SGD momentum 0.9, lr 0.01 (configured): fine-tune 0.419 / 0.344 / 0.313 (early / middle / late thirds) vs fresh
  0.795 / 0.792 / 0.792, ratio 0.53 / 0.43 / 0.40 (seed 1: 0.53 / 0.38 / 0.39): a COLLAPSE within ~100 tasks
  (tasks 0-10 match the fresh learner, 0.79).
- plain SGD (momentum 0), lr 0.01: 0.763 / 0.728 / 0.695 vs fresh 0.751 / 0.745 / 0.746, ratio 1.02 / 0.98 / 0.93
  (seed 1: 1.01 / 0.96 / 0.93): forward transfer early, a gradual loss below the DIRECTIVE Level-3 line (0.95) late.
Recommendation: register plain SGD as the main E-B14 condition (gradual, informative, Dohare-like) and momentum 0.9 as
a "harsh" variant. The plasticity arms below ran in the harsh regime only.

**E-B15 — the "freeze" answer is priced: frozen CLIP + exact head dominates every from-scratch arm.** RanPAC-style
head 0.765 (task-IL 0.963), kNN over all 45k features 0.726 (at 4 MiB: 0.547), NCM 0.667, against joint-from-scratch 0.446 and the best
online from-scratch arm 0.276 (ER 16 MiB, replay batch 50). A linear head FINE-TUNED on the same frozen CLIP features
forgets catastrophically in class-IL (0.048) while its task-IL read-out is 0.926: frozen features are not enough, the
head must be exact (cumulative statistics) or retrieval.

## The coordinator's killer baseline (F-K-3): fixed random features + exact ridge head

`randconv_ridge` (clr.vision): 8 random conv families (RD's 3-conv family, c = 16, 2x2 pool: 2,048 features)
declared at t = 0 from the seed, per-family scale frozen on the first batch, exact cumulative ridge head (no feature
training, no stored samples, 0.39M fixed random parameters, regenerated from the seed and hash-checked).

| E-B13 arm | final class-IL (s0 / s1) | task-IL | max state bytes | params | learns features? | stores data? |
|---|---|---|---|---|---|---|
| joint (offline reference) | 0.446 | 0.866 | 140 MB (all data) | 0.16M | yes | all |
| **random conv 2,048-d + exact ridge, lam = n/1000** | **0.358** | 0.792 | 70 MB in this run; 33.6 MB after the fix* | 0.39M fixed | no | no |
| **random conv 2,048-d + exact ridge, auto lam** | **0.348 / 0.351** | 0.794 / 0.772 | 70 MB (fit + hold-out Gram) | 0.39M fixed | no | no |
| random conv 1 family c=45 (720-d) + exact ridge | 0.286 | 0.752 | 9.5 MB | 0.26M fixed | no | no |
| ER 16 MiB, replay batch 50 (best online feature learner) | 0.269 / 0.276 | 0.780 / 0.750 | 16 MiB | 0.16M | yes | 5,001 images |
| ER, realistic CNN 0.87M, 10 % buffer (4,500), replay batch 10 | 0.173 | 0.725 | 20.9 MB | 0.87M | yes | 4,500 images |
| ER 4 MiB, replay batch 50 / 10 | 0.144, 0.151 / 0.129, 0.131 | 0.673 / 0.642 | 4 MiB | 0.16M | yes | 934 images |
| widened CNN (16,32,64) -> (168,336,672) + ER 16 MiB-sized buffer, replay batch 10 | 0.133 | 0.692 | 37 MB | 2.6M | yes | 5,258 images |
| ER 16 MiB, replay batch 10 | 0.128 | 0.684 | 16 MiB | 0.16M | yes | 5,001 images |
| DER++ 4 MiB | 0.105 | 0.659 | 4 MiB | 0.16M | yes | 827 images |
| progressive columns (per-column heads) | 0.081 | 0.560 | 10 MB | 2.3M | yes (new column / task) | no |
| progressive columns + replay (16 MiB-sized buffer, newest column over all classes) | 0.050 | 0.393 | 26 MB | 2.3M | yes | 5,279 images |
| GDumb 4 MiB (10 epochs) | 0.062 | 0.438 | 4 MiB | 0.16M | yes | 936 images |
| LwF / EWC (lam 1; lam 100 diverged) | 0.035 / 0.035 | 0.417 / 0.402 | 1.9 / 2.6 MB | 0.16M | yes | no |
| fine-tune | 0.033 / 0.014 | 0.226 / 0.202 | 1.3 MB | 0.16M | yes | no |

\* fixed afterwards in `clr.analytic.RanPACLearner`: without `lam="auto"` the hold-out statistic is not allocated.

Reading:
- On the 20-task stream the random-feature exact head beats EVERY online feature-learning arm, buffered or not,
  including ER with an 11 % buffer and 6x replay compute (0.358 vs 0.276), the realistic 0.87M CNN with a 10 % buffer
  (0.173) and both expandable arms (0.133, 0.081). Only offline joint training is ahead (0.446). F-K-3 holds at 20
  tasks (the critic's 0.4035 was 8 tasks on a different split).
- Its price is state: 33.6 MB of float64 Gram statistics at 2,048-d (16.8 MB in float32; 70 MB with the auto-lam
  hold-out copy). At ~matched bytes the 720-d version (9.5 MB, 0.286) is still ahead of ER at 16 MiB (0.269-0.276
  with replay batch 50).
- Any Tier-1 "feature learning helps" claim must beat this arm at equal bytes and equal or lower compute.
- On E-B14 (permuted MNIST, `ranpac` on L2-normalised pixels, 1,000 random ReLU features, lam = n/1000, 8 MB): final
  0.211, the best retention of all E-B14 arms (fine-tune 0.156, ER 2 MiB 0.176), but one shared linear readout over
  fixed features cannot keep acquiring 1,000 permutations: segment-end acquisition 0.34 / 0.23 / 0.21 against its own
  fresh learner 0.855 (an exact ridge on one task beats the fresh 100-step MLP, 0.79). The random-feature head is
  not a killer baseline on E-B14's plasticity axis, only on its retention axis.

## E-B13 budget sensitivity (the replay ratio matters)

ER final accuracy at 2 / 4 / 16 MiB: replay batch 10 (one replayed sample per incoming sample): 0.084 / 0.129 /
0.128 — FLAT above 4 MiB; replay batch 50: 0.082 / 0.144 (0.151) / 0.269 (0.276) (seed 1 in brackets). With one
pass and batch 10, a large buffer is barely revisited at replay batch 10. Recommendation: make the replay batch (or
replay iterations) a dev-tuned knob of every replay-family arm, with its compute reported (replay batch 50 costs
2.3x the wall time); otherwise the budget axis of Q1 / Q3 is uninformative.

## E-B14 plasticity arms (harsh regime: SGD momentum 0.9; ratio = segment-end acquisition / fresh)

| arm | final (mean over 1,000 tasks) | ratio to fresh, early / middle / late | note |
|---|---|---|---|
| fine-tune | 0.156 / 0.154 (s1) | 0.53 / 0.43 / 0.40 | collapse |
| fine-tune, plain SGD (other regime) | 0.173 / 0.150 (s1) | 1.02 / 0.98 / 0.93 | gradual |
| L2-init (lam 1e-3) | 0.116 | 0.94 / 0.93 / 0.93 | plasticity restored, retention lowest |
| continual backprop (rr 1e-4) | 0.147 | 0.72 / 0.59 / 0.54 | partial |
| shrink & perturb (step, sigma 1e-3) | 0.118 | 0.50 / 0.39 / 0.36 | no help |
| ER 2 MiB (1,713 images, 0.17 %) | 0.176 | 0.70 / 0.45 / 0.40 | some retention, little plasticity |
| ER 8 MiB (9,561 images, 0.96 %) | 0.220 | 0.74 / 0.47 / 0.37 | more retention, no more plasticity |
| ER 2 MiB + continual backprop | 0.167 | 0.82 / 0.70 / 0.65 | the two combine on plasticity |
| random features + exact ridge (w 1,000) | 0.211 | 0.40 / 0.27 / 0.25 | best retention, no capacity |

This is Q4's trade-off in one table: L2-init restores late acquisition almost to the fresh learner and has the lowest
retention; replay + CBP combine; no arm gets both. One seed except where marked; dev only.

## Wall time per cell and the sealed-run budget

Single-thread wall time per cell measured here (one evaluator + its learner process pinned to one CPU of 100-102;
fresh-reference pass, 2 kill-and-restart points, per-row byte measurement included). "Sealed est." scales the
evaluator's query CPU (main + fresh passes) by 2.2 for E-B13 / E-B15 (100 official test images per class instead of
40 validation images, + 10 anchor) and keeps E-B14 unchanged (same n_eval per task). Full per-cell numbers (CPU split
train / query, aux CPU, bytes) in the table at the end.

| cell type | dev wall (s) | sealed est. (s) |
|---|---|---|
| E-B13 fine-tune / LwF / EWC (0.16M CNN) | 445 / 470 / 496 | ~650-700 |
| E-B13 ER / DER++, replay batch 10 | 650-660 / 900 | 860 / 1,110 |
| E-B13 ER, replay batch 50 | 1,480-1,640 | 1,690-1,870 |
| E-B13 GDumb 4 MiB, 10 epochs (16 MiB: ~5x its retraining part) | 1,107 | 1,320 |
| E-B13 progressive columns / + replay / widened CNN + ER | 1,063 / 1,385 / 1,716 | 1,950 / 2,290 / 2,500 |
| E-B13 random conv + exact ridge (2,048-d / 720-d) | 936-1,187 / 452 | 1,450-1,700 / 760 |
| E-B13 joint (end-only, 10 epochs) | 1,526 | 1,730 |
| E-B13 realistic ER (0.87M CNN, 10 %, replay batch 10) | 2,404 | 3,250 |
| E-B14 fine-tune / L2-init / CBP / S&P / ER / ER+CBP (89.6k MLP) | 280-520 | same |
| E-B14 random features + exact ridge (w 1,000) | 1,361 | same |
| E-B15 NCM / linear head / RanPAC (2,048) / kNN (all 45k / 4 MiB) | 15 / 27 / 561 / 546 / 56 | 17 / 28 / 630 / 1,130 / 96 |

Budget arithmetic for the PLAN §7 design: E-B13 ~25 arm-budget configurations x 10 sealed seeds at a mean of
~1,300 s = ~90 CPU-hours = ~5.6 h wall on 16 single-thread workers (the whole CLR lane), ~30 h on R8's 3 CPUs;
E-B14 ~12 arms x 10 seeds x ~450 s = ~15 CPU-h; E-B15 ~6 arms x 10 seeds x ~400 s = ~7 CPU-h. Total ~110 CPU-h,
~7 h on 16 CPUs. Realistic-size arms (0.87M CNN, 2.6M widened CNN, 1.8M MLP) cost 3-6x the small-CNN arm: budget
them separately. Not included: `CLR_LEARNER_PYCACHE_PREFIX` was not set (about 7 s CPU per learner process start,
4 per cell).

## Open problems (for dev tuning / registration)

1. Replay ratio: see budget sensitivity; tune per arm, report compute.
2. E-B14 regime choice (plain SGD vs momentum) changes the plasticity story qualitatively; pick before registering.
3. EWC: lam 100 diverged at the 20th boundary with SGD lr 0.03 (NaN logits); lam 1 = fine-tune (0.035). Needs a
   joint (lam, lr) dev sweep or Adam.
4. GDumb, Joint train inside end_task: their `segment_end` acquisition is pre-consolidation (0 for GDumb); use the
   row-based fields for them.
5. GPM / OGD / ContinualBackprop / ReDo are MLP-only (they reach into MLP layers): E-B14 only. A conv CBP (Dohare's
   ConvGnT) is not implemented.
6. Progressive columns' class-IL read-out is weak (0.081; task-IL 0.560) and the replay variant is worse (0.050,
   task-IL 0.393): with replay batch 10 the newest (small, 16/32/64) column cannot relearn every old class from
   laterals + a few replayed images per step. Cross-column calibration is the open part (e.g. an exact ridge head over
   the concatenated column features: the F-K-3 construction with learned instead of random families).
7. The random-feature exact head's bytes (33.6 MB at 2,048-d in float64) exceed the 16 MiB budget: either register
   it at its measured bytes on the Pareto frontier or add a float32 / low-rank statistic variant.
8. Pre-existing, unrelated test failure: tests/test_observatory.py::test_forgetting_matches_independent_evaluator
   (results/R5-SCREEN-EB6 regression cells vs the observatory's own metric code; the observatory imports nothing from
   clr and the cell predates no R8 change).

## Full table (generated: `python dni/teams/R8/calib.py report`; metrics recomputed with evalx v1.5)

Columns: final = mean over capabilities of the sealed (= validation) split at the last row; task-IL = argmax inside
each task's classes (E-B13 / E-B15 only); acq = R at the learned row; forgetting = evalx C.forgetting_mean;
segment-end = within-segment curve end (evalx v1.5); est. sealed wall as defined above; CPU in seconds (learner
process; main = learner under evaluation incl. restarts, aux = fresh-reference pass); bytes = max evaluator-measured
serialised state; budget ok = within EvalConfig.budget_bytes (None = no budget set); restart bitwise = both
kill-and-restart points reproduced every output bit-for-bit; canary = answer-leak canaries detected (never).
Failed / aborted cells (kept for the record): `runs/calib_failed_b13_joint__s0_timeout` (evaluator per-call timeout
900 s < the end-only joint retrain; rerun with timeout_s 7200), `runs/calib_failed_b13_ewc__s0_diverged`,
`runs/calib_aborted_b14_randfeat_ridge__s0_too_slow` (see FAILED.md).

| cell | seed | final acc (sealed=val) | task-IL acc | acq (just learned) | forgetting mean | acq early/mid/late | segment-end acq early/mid/late | fresh early/mid/late | wall s | CPU main train / query / total s | CPU aux s | max state bytes | budget ok | params | restart bitwise | canary |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b13_derpp_4m | 0 | 0.105 | 0.659 | 0.653 | 0.577 | 0.580/0.675/0.712 | 0.580/0.675/0.712 | 0.574/0.544/0.560 | 900 | 1106 | 345 / 145 / 513 | 379 | 4184121 | True | 161740 | True | False |
| b13_er_16m | 0 | 0.128 | 0.684 | 0.610 | 0.508 | 0.534/0.640/0.665 | 0.534/0.640/0.665 | 0.561/0.574/0.569 | 655 | 860 | 220 / 144 / 388 | 259 | 16742599 | True | 161740 | True | False |
| b13_er_16m_rb50 | 0 | 0.269 | 0.780 | 0.538 | 0.284 | 0.538/0.506/0.575 | 0.538/0.506/0.575 | 0.671/0.629/0.664 | 1482 | 1687 | 651 / 145 / 814 | 660 | 16742600 | True | 161740 | True | False |
| b13_er_16m_rb50 | 1 | 0.276 | 0.750 | 0.527 | 0.266 | 0.558/0.504/0.518 | 0.558/0.504/0.518 | 0.643/0.612/0.693 | 1528 | 1736 | 648 / 147 / 809 | 712 | 16742601 | True | 161740 | True | False |
| b13_er_2m | 0 | 0.084 | 0.552 | 0.638 | 0.583 | 0.543/0.670/0.710 | 0.543/0.670/0.710 | 0.551/0.547/0.589 | 650 | 856 | 217 / 147 / 385 | 255 | 2090035 | True | 161740 | True | False |
| b13_er_2m_rb50 | 0 | 0.082 | 0.583 | 0.655 | 0.603 | 0.599/0.662/0.714 | 0.599/0.662/0.714 | 0.666/0.632/0.695 | 1642 | 1871 | 768 / 164 / 946 | 689 | 2090036 | True | 161740 | True | False |
| b13_er_4m | 0 | 0.129 | 0.642 | 0.622 | 0.519 | 0.579/0.639/0.652 | 0.579/0.639/0.652 | 0.596/0.538/0.604 | 659 | 869 | 222 / 148 / 392 | 259 | 4183699 | True | 161740 | True | False |
| b13_er_4m | 1 | 0.131 | 0.643 | 0.595 | 0.489 | 0.537/0.602/0.656 | 0.537/0.602/0.656 | 0.505/0.549/0.571 | 644 | 854 | 222 / 148 / 382 | 257 | 4183700 | True | 161740 | True | False |
| b13_er_4m_rb50 | 0 | 0.144 | 0.673 | 0.604 | 0.484 | 0.545/0.617/0.658 | 0.545/0.617/0.658 | 0.658/0.664/0.696 | 1509 | 1717 | 661 / 148 / 824 | 677 | 4183700 | True | 161740 | True | False |
| b13_er_4m_rb50 | 1 | 0.151 | 0.668 | 0.602 | 0.477 | 0.554/0.593/0.667 | 0.554/0.593/0.667 | 0.637/0.601/0.702 | 1537 | 1748 | 684 / 149 / 846 | 686 | 4183701 | True | 161740 | True | False |
| b13_er_L_10pct | 0 | 0.173 | 0.725 | 0.648 | 0.500 | 0.534/0.702/0.717 | 0.534/0.702/0.717 | 0.540/0.545/0.557 | 2404 | 3252 | 833 / 604 / 1452 | 946 | 20876600 | None | 871876 | True | False |
| b13_ewc_l1 | 0 | 0.035 | 0.402 | 0.512 | 0.502 | 0.436/0.540/0.566 | 0.436/0.540/0.566 | 0.441/0.522/0.507 | 494 | 703 | 150 / 148 / 309 | 177 | 2593475 | None | 161740 | True | False |
| b13_finetune | 0 | 0.033 | 0.226 | 0.407 | 0.394 | 0.425/0.462/0.323 | 0.425/0.462/0.323 | 0.441/0.522/0.507 | 445 | 653 | 117 / 147 / 286 | 153 | 1299459 | None | 161740 | True | False |
| b13_finetune | 1 | 0.014 | 0.202 | 0.467 | 0.477 | 0.420/0.471/0.518 | 0.420/0.471/0.518 | 0.419/0.459/0.568 | 441 | 652 | 121 / 148 / 281 | 154 | 1299461 | None | 161740 | True | False |
| b13_gdumb_4m | 0 | 0.062 | 0.438 | 0.198 | 0.158 | 0.353/0.129/0.098 | 0.000/0.000/0.000 | 0.653/0.645/0.672 | 1107 | 1323 | 447 / 154 / 623 | 478 | 4183198 | True | 161740 | True | False |
| b13_joint | 0 | 0.446 | 0.866 | 0.399 | 0.021 | 0.425/0.462/0.295 | 0.425/0.462/0.323 | 0.441/0.522/0.507 | 1526 | 1730 | 1177 / 145 / 1362 | 149 | 139887169 | None | 161740 | True | False |
| b13_lwf | 0 | 0.035 | 0.417 | 0.551 | 0.543 | 0.510/0.569/0.578 | 0.510/0.569/0.578 | 0.491/0.540/0.538 | 470 | 676 | 161 / 146 / 319 | 144 | 1946658 | None | 161740 | True | False |
| b13_prog | 0 | 0.081 | 0.560 | 0.209 | 0.135 | 0.312/0.149/0.158 | 0.312/0.149/0.158 | 0.474/0.540/0.517 | 1063 | 1952 | 261 / 730 / 1003 | 53 | 10033443 | None | 2306320 | True | False |
| b13_prog_er_16m | 0 | 0.050 | 0.393 | 0.566 | 0.543 | 0.526/0.588/0.588 | 0.526/0.588/0.588 | 0.588/0.605/0.593 | 1385 | 2289 | 539 / 743 / 1297 | 81 | 26335009 | None | 2306320 | True | False |
| b13_randconv_mono | 0 | 0.286 | 0.752 | 0.449 | 0.173 | 0.593/0.341/0.407 | 0.590/0.341/0.407 | 0.796/0.790/0.797 | 452 | 756 | 105 / 226 / 342 | 104 | 9471849 | None | 255880 | True | False |
| b13_randconv_ridge | 0 | 0.348 | 0.794 | 0.495 | 0.158 | 0.622/0.414/0.441 | 0.620/0.414/0.441 | 0.826/0.820/0.832 | 1187 | 1694 | 348 / 341 / 706 | 471 | 70453666 | None | 393572 | True | False |
| b13_randconv_ridge | 1 | 0.351 | 0.772 | 0.471 | 0.129 | 0.604/0.406/0.393 | 0.610/0.406/0.393 | 0.792/0.775/0.809 | 1162 | 1673 | 358 / 350 / 726 | 431 | 70453666 | None | 393572 | True | False |
| b13_randconv_ridge_n1000 | 0 | 0.358 | 0.792 | 0.503 | 0.154 | 0.626/0.420/0.454 | 0.626/0.420/0.454 | 0.801/0.805/0.810 | 936 | 1446 | 219 / 342 / 579 | 346 | 70453230 | None | 393572 | True | False |
| b13_widen_er_16m | 0 | 0.133 | 0.692 | 0.619 | 0.511 | 0.522/0.668/0.675 | 0.522/0.668/0.675 | 0.549/0.573/0.539 | 1716 | 2503 | 966 / 647 / 1629 | 80 | 37157121 | None | 2614348 | True | False |
| b14_cbp | 0 | 0.147 |  | 0.198 | 0.090 | 0.203/0.197/0.195 | 0.571/0.464/0.426 | 0.795/0.792/0.792 | 403 | 403 | 156 / 35 / 202 | 154 | 728921 | None | 89610 | True | False |
| b14_er_2m | 0 | 0.176 |  | 0.330 | 0.175 | 0.460/0.289/0.241 | 0.586/0.380/0.334 | 0.839/0.836/0.838 | 454 | 454 | 159 / 36 / 218 | 188 | 2092854 | True | 89610 | True | False |
| b14_er_8m | 0 | 0.220 |  | 0.366 | 0.166 | 0.510/0.324/0.264 | 0.623/0.397/0.311 | 0.839/0.836/0.838 | 423 | 423 | 150 / 22 / 185 | 190 | 8371255 | True | 89610 | True | False |
| b14_er_cbp_2m | 0 | 0.167 |  | 0.343 | 0.195 | 0.445/0.317/0.268 | 0.692/0.584/0.542 | 0.839/0.836/0.838 | 518 | 518 | 197 / 35 / 243 | 224 | 2092974 | True | 89610 | True | False |
| b14_finetune | 0 | 0.156 |  | 0.207 | 0.085 | 0.211/0.207/0.204 | 0.419/0.344/0.313 | 0.795/0.792/0.792 | 334 | 334 | 109 / 33 / 164 | 112 | 722401 | None | 89610 | True | False |
| b14_finetune | 1 | 0.154 |  | 0.200 | 0.076 | 0.207/0.185/0.208 | 0.416/0.302/0.312 | 0.793/0.794/0.794 | 324 | 324 | 115 / 36 / 163 | 113 | 722403 | None | 89610 | True | False |
| b14_finetune_m0 | 0 | 0.173 |  | 0.476 | 0.319 | 0.504/0.478/0.445 | 0.763/0.728/0.695 | 0.751/0.745/0.746 | 282 | 282 | 88 / 35 / 134 | 98 | 363937 | None | 89610 | True | False |
| b14_finetune_m0 | 1 | 0.150 |  | 0.470 | 0.339 | 0.502/0.471/0.438 | 0.759/0.725/0.702 | 0.754/0.754/0.752 | 286 | 286 | 90 / 37 / 139 | 99 | 363939 | None | 89610 | True | False |
| b14_l2init | 0 | 0.116 |  | 0.242 | 0.161 | 0.231/0.245/0.252 | 0.745/0.739/0.740 | 0.794/0.792/0.794 | 334 | 334 | 114 / 35 / 161 | 125 | 722456 | None | 89610 | True | False |
| b14_randfeat_ridge_w1000 | 0 | 0.211 |  | 0.251 | 0.052 | 0.310/0.231/0.211 | 0.342/0.232/0.213 | 0.855/0.851/0.854 | 1361 | 1361 | 480 / 269 / 758 | 547 | 8096416 | None | 794010 | True | False |
| b14_snp | 0 | 0.118 |  | 0.188 | 0.100 | 0.195/0.188/0.183 | 0.399/0.308/0.286 | 0.792/0.791/0.791 | 475 | 475 | 181 / 35 / 228 | 199 | 722524 | None | 89610 | True | False |
| b15_finetune | 0 | 0.048 | 0.926 | 0.956 | 0.955 | 0.972/0.940/0.955 | 0.972/0.940/0.955 | 0.972/0.940/0.955 | 27 | 28 | 3 / 1 / 15 | 7 | 415856 | None | 51300 | True | False |
| b15_knn_4m | 0 | 0.547 | 0.831 | 0.702 | 0.166 | 0.831/0.621/0.646 | 0.831/0.621/0.646 | 0.965/0.942/0.954 | 56 | 96 | 1 / 32 / 45 | 7 | 4132330 | True | 51300 | True | False |
| b15_knn_all | 0 | 0.726 | 0.904 | 0.808 | 0.087 | 0.886/0.758/0.777 | 0.886/0.758/0.777 | 0.967/0.948/0.956 | 546 | 1131 | 0 / 485 / 523 | 10 | 92722466 | None | 51300 | True | False |
| b15_ncm | 0 | 0.667 | 0.939 | 0.765 | 0.103 | 0.852/0.706/0.731 | 0.852/0.706/0.731 | 0.951/0.926/0.941 | 15 | 17 | 1 / 2 / 8 | 3 | 410400 | None | 51200 | True | False |
| b15_ranpac | 0 | 0.765 | 0.963 | 0.862 | 0.102 | 0.931/0.820/0.830 | 0.929/0.820/0.830 | 0.986/0.969/0.978 | 561 | 628 | 240 / 30 / 289 | 267 | 70453575 | None | 1253476 | True | False |



## How to put these into registered manifests (for the coordinator; nothing registered here)

Cell template (learner child needs no extra PYTHONPATH: `clr.vision` lives in src/):

```json
{"config": "er-4m",
 "episode": {"factory": "clr.bench:make", "kwargs": {"family": "E-B13", "config": {}}},
 "learner": {"factory": "clr.vision:build",
             "kwargs": {"key": "replay", "x_shape": [3, 32, 32], "arch": "cnn", "widths": [40, 80, 160], "norm": "gn",
                        "optimizer": "sgd", "lr": 0.03, "momentum": 0.9, "budget": 934}},
 "eval": {"eval_batch": 128, "single_per_cap": 4, "curve_points": 4, "fresh_reference": true,
          "persistence": ["mid", "final"], "budget_bytes": 4194304}}
```

- Keys of `clr.vision.build`: finetune, joint (`retrain_every`, `joint_epochs`; the end-only joint needs
  `"timeout_s": 7200` in eval: its single end_task call trains ~20 min), replay, mir, derpp, clear_sup, ewc
  (`fisher_mode` "sampled" default), si, agem, gdumb, lwf, snp, l2init, replay_l2init, replay_snp, knn, prog
  (`col_widths`, `replay_budget`), widen_replay (`widen_add`, `widen_every`, `max_widths`); MLP-only (arch "mlp"):
  gpm_grad, ogd_grad, cbp, redo, replay_cbp, replay_redo; exact heads for E-B15: ranpac, ncm (plus
  `clr.evalx.learners:build` frozen_knn / finetune with `hidden: []` on the float features).
- Buffer sizes for a byte budget: `clr.baselines.sizing.size_vision_for_budget(public_spec, key, budget, base_kw)`
  (same byte rule as R5: measured serialised state incl. optimiser state, slack max(1 KiB, 0.2 %)).
- E-B14 needs `eval_every_segments` (50 here) and `single_per_cap` 1: 1,000 capabilities x 120 queries per row.
  Read plasticity from the evalx v1.5 `D.*segment_end*` fields, not from `D.acquisition_*` (row lag up to 49
  segments, see CHANGELOG v1.5 §3).
- Sealed seeds: E-B13 / E-B15 evaluate on the 100 official test images per class (2.2x the dev query volume);
  E-B14 draws its n_eval digits per task from the official test set (same volume as dev).
