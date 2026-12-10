# R8 — Round 8 engineering (Tier 1): progress log

Brief: evalx v1.5 + image families E-B13 / E-B14 / E-B15 + vision learners (incl. expandable arms, RanPAC head,
realistic budgets) + dev-seed calibration (reviews/R8/PLAN.md §2, §6; DIRECTIVE Part 7 §16). Stop after calibration:
no manifests registered, no predictions frozen, no sealed cells. CPUs 100-102 only. Never commit.

## Status (resume from here)

| step | state | where |
|---|---|---|
| CLIP ViT-B/32 features (train 50k + test 10k, 3 shards, 1 thread each, 32 min) | DONE, digests pinned | `src/clr/bench/clip_features.py` -> `data/clip_vitb32_cifar100.npz` |
| evalx v1.5: integer-safe canaries | DONE + tests | `src/clr/evalx/leakage.py`, `CHANGELOG.md` v1.5 |
| dataset access + integrity pins | DONE | `src/clr/bench/_imagedata.py` (per-split content sha256; train-only reads for dev seeds) |
| E-B13 Split CIFAR-100 | DONE | `src/clr/bench/eb13_split_cifar.py` |
| E-B14 permuted / rotated MNIST, 1,000 tasks | DONE | `src/clr/bench/eb14_long_mnist.py` |
| E-B15 CLIP features | DONE | `src/clr/bench/eb15_clip_cifar.py` |
| vision learners (ConvNet / ImageMLP, all clr.neural arms, GDumb, LwF, L2-init, replay+plasticity, prog columns, widen+replay) | DONE + tests | `src/clr/vision.py` |
| RanPAC head, NCM | DONE + tests | `src/clr/analytic.py` (end) |
| byte sizing for vision arms | DONE | `src/clr/baselines/sizing.py` (`size_vision_for_budget`); sizes in `runs/calib_sizes.json` |
| tests | DONE: tests/test_r8_vision.py 57 pass; full suite 515 pass, 1 pre-existing unrelated failure (observatory) | `tests/test_r8_vision.py` |
| evalx v1.5 §3: segment-end acquisition in metrics D | DONE + test | `src/clr/evalx/metrics.py`, CHANGELOG v1.5 §3 |
| F-K-3 killer baseline (random conv features + exact ridge) | DONE + test + calibrated | `clr.vision` key `randconv_ridge` |
| calibration (dev seeds) | DONE: 40 cells (runs/calib/, LOG.jsonl team R8), nothing running | `dni/teams/R8/CALIBRATION.md` |

## Log

- 04:25 read preamble, PLAN §2/§6, DIRECTIVE Part 7 §14-§17, evalx evaluator / runner / leakage, bench contract,
  neural_* learners, analytic, sizing.
- 04:31 launched CLIP feature shards on CPUs 100/101/102 (11.5 img/s per shard, ~30 min).
- Decisions:
  - GroupNorm (fixed group size 8) is the default normalisation of the ConvNet, not BatchNorm: per-sample
    functional calls (EWC Fisher via vmap, MIR's virtual step) need a per-sample-defined network, BN running statistics
    follow the latest task (a known class-IL confound), and widening adds whole groups without touching old ones.
    `norm="bn"` stays available.
  - EWC on 100 classes uses an unbiased Monte-Carlo expected-Fisher (one sampled label per input; `fisher_mode`),
    since the exact expected Fisher needs 100 backward passes per sample.
  - GPM / OGD / ContinualBackprop / ReDo are MLP-only (they reach into MLP layers); they run on E-B14 (ImageMLP).
  - The official test sets are read only inside family generators for sealed seeds; an ad-hoc duplicate scan of the
    test set was refused by the permission layer and is not needed: generators drop test rows duplicating
    train/val images at generation time.
  - CIFAR-100: 3 validation images duplicate training images (dropped); 11 duplicate pairs inside the training split
    (kept; irrelevant to disjointness).
- 05:05 CLIP merged: data/clip_vitb32_cifar100.npz (file sha256 2d1c06ca..., model.safetensors sha256 99d28a65...).
- 05:10 full suite: 512 passed, 2 skipped, 1 failed: tests/test_observatory.py::test_forgetting_matches_independent_evaluator
  on results/R5-SCREEN-EB6/calib-derpp__sealed0 (acc_final 0.837 vs evalx final_mean -0.185, a regression family).
  PRE-EXISTING and unrelated to R8: observatory/ imports nothing from clr, the failing cell was written Dec 9 02:23,
  after the observatory's last change (Dec 8 23:07). Reported to the coordinator, not fixed (not R8's files).
- Throughput, 1 thread (runs/bench_speed.json): CNN (40,80,160) GN 0.162M params 15.9M MACs: train 345 img/s at
  batch 10, eval 859 img/s; BN 352 / 858; no norm 419 / 989; CNN (16,32,64) 1176 / 2769; realistic CNN (96,192,384)
  0.87M params: 105 / 210; MLP 784-100-100-10: 6,157 img/s train at batch 10 (overhead-bound), 215k eval.
- Byte sizing (runs/calib_sizes.json; evaluator-measured state incl. SGD momentum): E-B13 ER buffer 256 / 934 /
  5,001 images at 2 / 4 / 16 MiB (0.57 / 2.1 / 11.1 % of the 45k stream); DER++ 227 / 827 / 4,427; GDumb 257 / 936 /
  5,014. E-B14 ER 405 / 1,713 / 9,561 at 1 / 2 / 8 MiB (0.04 / 0.17 / 0.96 % of 1M).
- lr probe (E-B13 preset small, 5 tasks x 1,000, ER M=500, SGD momentum 0.9): final mean 0.118 / 0.143 / 0.105 /
  0.071 at lr 0.01 / 0.03 / 0.1 / 0.3 -> lr 0.03 for the CNN.
- 05:20 calibration workers started on CPUs 100 / 101 / 102.
- 05:26 b13_joint s0 first attempt FAILED: the evaluator's per-call timeout (900 s) < the single end_task retrain
  (10 epochs x 45k); rerun with eval `timeout_s: 7200` (failed attempt kept in runs/calib_failed_b13_joint__s0_timeout).
- 05:30 evalx v1.5 §3: segment-end acquisition fields in metrics D (row-based acquisition lags up to 49 segments on
  E-B14). Workers restarted in rounds (STOP / STOP2 / STOP3 stop files; queue2.txt, queue3.txt).
- Interim (seed 0): E-B13 final class-IL acc: joint 0.446 >> ER 4 MiB 0.129 >> fine-tune 0.033 (ER 2 MiB 0.084,
  16 MiB 0.128, DER++ 4 MiB 0.105, GDumb 4 MiB ~0.06). E-B14 fine-tune segment-end acquisition 0.419 / 0.344 / 0.313
  (early / middle / late thirds) vs fresh 0.795 / 0.792 / 0.792. E-B15 RanPAC 0.765, kNN(all) 0.726, NCM 0.667.
- 05:50 added budget-sensitivity probe: ER replay batch 50 at 4 / 16 MiB (ER 4 MiB ~= 16 MiB at replay batch 10).
- 06:30 coordinator request (F-K-3): added the no-feature-learning killer baseline `randconv_ridge` (clr.vision:
  8 random conv families x 256 = 2,048 features fixed at t = 0 from the seed, per-family scale frozen on the first
  batch, exact cumulative ridge head of RanPACLearner; auto lam, or the critic's lam = n/1000 via `lam_per_sample`),
  a 1-family c=45 (720-d) variant, and `b14_randfeat_ridge` (RanPAC head on the L2-normalised raw pixels) for E-B14.
  Test: tests/test_r8_vision.py::test_randconv_ridge_exact_restart_and_no_state_change_on_query. Round-5 workers run
  them first (queue5.txt).
- Interim E-B13 budget sensitivity: replay batch 10: ER 2 / 4 / 16 MiB = 0.084 / 0.129 / 0.128; replay batch 50:
  4 / 16 MiB = 0.144 / 0.269 (joint 0.446). LwF 0.035 (= fine-tune). E-B14 plain SGD (momentum 0): fine-tune
  segment-end 0.763 / 0.728 / 0.695 vs fresh 0.751 / 0.745 / 0.746 (gradual loss, late ratio 0.93).
- 08:24 calibration finished: 40 cells (3 failed / aborted attempts kept separately, see FAILED.md). Full suite
  rerun: 515 passed, 1 failed (the same pre-existing observatory test). All R8 processes ended (runs/pids.log).
  Results and the sealed-run budget: CALIBRATION.md. STOP: no manifests registered, no predictions, no sealed cells.
