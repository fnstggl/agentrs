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
