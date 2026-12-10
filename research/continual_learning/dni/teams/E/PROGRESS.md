# Team E — progress (resume from here)

CPUs 52-53 only. Python `/workspace/venvs/clr/bin/python`. Every run is pinned with `taskset` and single-threaded.
PIDs are recorded in `logs/pids.txt`.

## Files
- `SYNTHESIS.md`: literature synthesis (eleven questions, mechanism axes, combinations, the beyond_store definition).
- `PROPOSAL_E1.md`: stream-anchored CLS (SA-CLS), its kill tests K1-K5.
- `cls_lab.py`: learners, the item-identical reservoir store, retrieval-only / GDumb comparators, the novel-class
  probe and the MNIST angle grid.
- `aggregate.py`: scorecards, tables (`table cifar|mnist`) and LOG.jsonl records (`record <decisions.json>`).
- `queue.sh` + `logs/jobs_*.txt`: run queues. Results go to `res/*.json` (one per learner × M × seed); logs to
  `logs/`.

## Protocol (fixed)
- **CIFAR:**
  - `split_cifar100(seed, 10)`. Tasks 0-7 are trained class-incrementally (80 classes, 36,000 images, 3 epochs per
    task, batch 32 + 32 store). Tasks 8-9 are never trained.
  - Small CNN: 3 conv layers (32 / 64 / 128 channels) + 256-unit FC, 643k params. SGD lr 0.05, no momentum, crop and
    flip augmentation.
  - M = 180 / 720 / 3,600 / 36,000.
- **MNIST:** `mnist_shift(seed, 20, 'rot', 1000)`, domain-IL. CNN with 2 conv layers + 128-unit FC. M = 100 / 400 /
  2,000 / 20,000. The angle grid uses 500 validation images at 0-350°.
- **Store:** the stream order and reservoir decisions use dedicated generators, so every learner and the store-only
  comparators see an item-identical store (checked by `store_checksum`).

## Log
- 2026-12-10 04:30: read the preamble, charter, frontier and DIRECTIVE Part 7 §6 / §10 / §13. A literature
  extraction (primary sources) was done by a helper and checked against the earlier lab review.
- 04:45: lab code written and smoke-tested (2 tasks, 1 epoch). Store-only checksum equals the learner's.
- 04:49: queue A (CPU 52) = CIFAR M = 720, 3,600; queue B (CPU 53) = MNIST M = 400, fresh / joint, CIFAR
  fresh / joint / ft, CIFAR M = 180, MNIST M = 100 / 2,000 / 20,000.
- 05:12-05:30: added (i) `stale_proto` (class means of ALL task data in the slow features at acquisition, never
  refreshed) and (ii) `transported_proto` (PROPOSAL_E2: stale prototype + mean drift of the class's still-stored
  anchors) to CIFAR rows. They are present only in runs started after the edit: M=3600 s0 and every wave-2 run. ER
  M=180 s0 has stale_proto only.
- 05:35: CLIP tier added (`kind=clip`): frozen CLIP ViT-B/32 features of the same split_cifar100 stream (R8's
  cache, train rows only, labels cross-checked), MLP slow learner (512-512-256), store of feature vectors. Exact
  all-data statistics comparators: `stats_ncm` and `slda`. Queue `jobs_clip.txt` runs on CPU 53 (PID in pids.txt).
- First numbers (seed 0, CIFAR M=720 = 2 % of the stream, validation images never stored):
  - retrieval-only best 0.094; GDumb best 0.115;
  - ER 0.165, DER++ 0.174, CLS-ER 0.234, SA-CLS 0.242 (beyond_store +0.05 / +0.06 / +0.12 / +0.13);
  - joint 0.317.
  - MNIST rotations M=400: store-only best 0.641; DER++ 0.906; at far unseen angles (≥ 15° from any trained
    angle), DER++ 0.760 vs kNN-raw 0.410 and GDumb 0.468.
- 05:50: E2b added: exact all-data LDA (class means + pooled within-class scatter accumulated at acquisition, in that
  time's features) applied to the current features, with stale or anchor-transported means
  (`slda_stale`, `slda_transported`). It is in every run started after 05:50: CLIP seeds 1-2, queues C and D.
- Exact all-data statistics comparators, no exemplars (`exact_posthoc.py` → `res/exact/`):
  - CIFAR s0: raw SLDA 0.184, random-net SLDA 0.230. Random-net SLDA ≈ CLS-ER / SA-CLS at M=720 (0.234 / 0.242).
  - MNIST s0: sub-class (digit × task) SLDA 0.774. DER++ M=400 reaches 0.906.
  - CLIP s0: SLDA on frozen CLIP 0.769 ≈ joint MLP 0.778. It beats every slow learner, e.g. SA-CLS M=720 0.723.
- Mechanism attribution (CLIP s0, M=180 / 720), beyond_store:
  - ER +0.03 / +0.01;
  - ER+EMA (erema) +0.19 / +0.10;
  - CLS-ER +0.22 / +0.12;
  - SA-CLS +0.24 / +0.13.
  - So the slow EMA carries most of the gain.
- 06:25: **coordinator request (critic K-RD, F-K-3):** add an equal-width random-feature exact-head arm.
  `randfeat_baseline.py` → `res/exact/{cifar,mnist}_randfeat_s*.json`.
  - CIFAR s0:
    - 8 random conv families (2,048-d, declared on task-0 data) + exact ridge = **0.404** (reproduces the critic's
      0.4038);
    - equal-width 256-d random CNN: ridge 0.164, SLDA 0.230.
    - Every CIFAR slow learner (best 0.333) loses to the 2,048-d head. → H-D1 refuted on CIFAR-from-scratch at
      this budget.
  - MNIST rotations: random-2048 ridge 0.867 (s0) / 0.877 (s1). DER++ M=400 0.906 / CLS-ER 0.893 still beat it.
    Far unseen angles: 0.76 vs 0.65 (s0).
- 06:38: dropped the CIFAR e1 / mix runs and the CIFAR seed-1 replication (the RF result decides the CIFAR tier).
  Queue D = MNIST s1 M=400, MNIST generous (ins1), MNIST erema. A watcher kills the redundant non-ins1 MNIST M=20000
  part of queue B (PID in pids.txt).
- Written: RESULTS.md (§1 CLIP, §2 CIFAR, §4 E2), FAILED.md (FE-1 … FE-5), SYNTHESIS §7, status sections in both
  proposals, decide.py (auto decisions for recording).
- 07:05-07:38: queues finished or stopped.
  - Queue C was stopped after the CIFAR generous job, skipping the CIFAR seed-1 replication.
  - Queue D was stopped during a slow MNIST generous analysis (the angle grid recomputed store features per angle;
    now fixed in `cls_lab.angle_grid`). It was relaunched lean: MNIST generous DER++ + store, and MNIST erema.
  - All Team E processes have ended.
- Recorded in LOG.jsonl: 98 learner runs + 8 random-feature controls. Run ids are in `decisions/run_ids.jsonl`.
- **State at handback:** see RESULTS.md §0 for the answer, FAILED.md for the discards and PROPOSED_REGISTRY_EDITS.md
  for the registry / frontier edits.
- **Recommended next experiment:** "CLS on top of the strongest exemplar-free base."
  - Features φ = [random-2048 (frozen, declared at t = 0) ‖ ψ_slow(x) (learned residual features, stable EMA)].
  - Head = exact cumulative statistics, with the ψ-block statistics transported by stored anchors (E2b +
    class-conditional covariance).
  - Train ψ to a realistic budget (≥ 20 epochs per task, or the critic's mono-joint budget).
  - Compare with random-2048 ridge alone at matched bytes, on CIFAR and MNIST-rot, 3 seeds.
  - Kill criterion: no gain over random-2048 ridge on held-out validation and unseen rotations.
- **Not done:**
  - CIFAR / MNIST seeds 2+ (CIFAR has seed 0 only);
  - the CIFAR 1-epoch acquisition test (H-D6 corollary);
  - SA-CLS + mixup probes;
  - CLIP-tier random-feature control (not meaningful: CLIP features are already fixed).

## E3 (coordinator's follow-up, started 07:45): do learned features ADD to random-2048 + exact head?
- Hypothesis card written first: `HYPOTHESIS_CARD_E3.md` (H-D7; outcome branches; killer baseline = RF-wide at
  matched bytes; fixed hyperparameters).
- Code:
  - `e3_lab.py`: main = continual learner + all heads; joint; fresh.
  - `e3_aggregate.py`: tables + records.
  - `e3_queue.sh`, with job lists `logs/e3_jobs_5{2,3}.txt`. Results go to `res_e3/`.
- Smoke tests (1 epoch, 3 tasks) passed for MNIST and CIFAR:
  - transport fit R² ≈ 0.94;
  - bytes (CIFAR): learned system 35.5 MB vs RF-wide (12 families, 3,072-d) 39.0 MB, so the control gets more bytes.
- 07:53: real runs launched.
  - CPU 52: CIFAR main s0 / s1 / s2, then CIFAR joint s2.
  - CPU 53: CIFAR joint s0, MNIST main / joint / fresh s0-2, CIFAR joint s1, CIFAR fresh s0.
- 08:20 first E3 numbers, seed 0 (final average over trained tasks, retrieval-off):
  - **CIFAR:** RF-2048 0.404, RF-wide 0.427, CAT-T 0.369, CAT-T+charge 0.432, CAT-stale 0.302, ψ-ridge 0.316,
    slow-net head 0.346.
    - CAT-T+charge leads RF-wide through task 5, but the gap closes by task 7.
    - JOINT at the new budget: head 0.583 (budget fixed; wave 1 got 0.317), exact CAT ridge 0.542.
  - **MNIST:** RF-2048 0.867, RF-wide 0.876, CAT-T 0.919, net 0.908.
  - Added a diagnostic archive-oracle (final ψ, all data recomputed) and saved models, from CIFAR / MNIST s2 on.
- 08:24: **coordinator request (Team H artifact):** MNIST rotations are re-run with `rot_mode="smooth"` (kind
  `mnists`) in e3_lab and cls_lab: E3 main / joint / fresh s0-2, the wave-1 DER++ / store M=400 s0-1, and the
  random-width sweep. Queue on CPU 52 (PID in pids.txt). A card addendum records this before any smooth result.
- `e3_width_sweep.py`: exact ridge over 2,048 / 3,072 / 4,096 / 6,144 random dims. It answers how many random bytes
  buy what the learned features buy.
- 10:00 E3 results (3 seeds per tier; RESULTS_E3.md):
  - **CIFAR: decisive negative.**
    - CAT-T 0.372 vs byte-matched RF-wide 0.417 (−0.045, 0/3 seeds). It is below even its RF-2048 base (0.394).
    - The charge variant reaches 0.430 (+0.013, 3/3) but equals RF-4096 at 1.9× bytes.
    - Causes: representation forgetting (oracle 0.452 vs joint 0.540) and transport (R² 0.83).
    - Joint at the new budget: 0.580 (wave 1: 0.317).
  - **MNIST rotations: positive in both modes.** CAT-T 0.917 / 0.923 vs RF-wide 0.877 / 0.889 (3/3 each). It beats
    RF-6144 (6× bytes) and far unseen rotations (+0.12 / +0.08).
  - Wave-1 DER++ on the smooth stream: the gain shrinks (+0.027 / +0.006 vs RF-2048) but stays positive.
- 10:15 E3 done and recorded: 72 E3 records + 2 smooth DER++ records (ids in `decisions/run_ids_e3.jsonl`,
  `decisions/run_ids.jsonl`).
  - RESULTS_E3.md written. Registry and frontier proposals are appended to PROPOSED_REGISTRY_EDITS.md.
  - Smooth width sweep: RF-6144 0.912 < CAT-T 0.923; s1 ties.
  - Total E3 wall time ≈ 2 h 30 min. All Team E processes have ended.
