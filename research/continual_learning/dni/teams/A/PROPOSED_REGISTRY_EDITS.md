# Team A — proposed edits to shared registries (the coordinator merges them)

## dni/HYPOTHESES.md

### H-A1 → split status

- **Supported (discovery)** on separable regimes.
- **Refuted (discovery)** on overlapping regimes and on class-incremental CIFAR.

Evidence for the supported half: CRG-D v2 (run df01f60ee9a3; 50-task mnist_shift mix):
- average forgetting on *unseen* old validation inputs 0.002, worst 0.025;
- bitwise integrity on protected inputs;
- permutation-task acquisition at 0.99 of a fresh learner.

Evidence for the refuted half:
- rotation acquisition is 0.486, i.e. 0.56 × fresh (same run);
- split CIFAR-100 acquisition 0.042 vs fresh task-IL 0.587 (run dcd38e9bdb02).

PROPOSAL_A1 Prop. 3 shows the overlap price holds for **any** label-free certified-region method:
P_new(old region) ≥ 1 − α − TV.

The CIFAR ceiling diagnostic (diag/cifar_gate_ceiling.py) shows that even with all 1,800 old training images:
- at α = 0.01, only 17-29 % of new-class images can be certified new;
- at α = 0.05, 48 %.

### H-A2 → refuted (discovery)

At 200 examples per task on 30 mnist_shift tasks:
- read-only first-layer laterals inside CRG give acquisition 0.553 with laterals vs 0.562 without (runs d5cb0a2e5608,
  e499ef604ae1);
- PNN with ORACLE routing gives only +0.010 over a fresh learner (run f2ddc8a1f652).

### H-F1 → split

**Refuted (discovery) on the mixed stream:**

| run | final |
|---|---|
| CRG-D v2 | 0.675 |
| dense MLP with equal total params (8.0M) + equal-byte replay | 0.866 (run 7633543ffa61) |

**Supported (discovery) on a capacity-binding separable stream at equal active parameters:**

| 100 permutation tasks | final | forgetting |
|---|---|---|
| CRG-D v2 (run 32c3f281a897) | 0.861 | 0.002 |
| dense MLP 1.8M + equal-byte replay | 0.809 | 0.084 |

- CRG-D's measured active size is 2.9M; a dense 3.3M arm + same replay reaches 0.811 (run 962755a222d2).
- Seed 1 replicates: 0.862 vs 0.807 (runs 7872de8de67d, 5534d5e35554).
- Equal *total* params (16.9M) was not run.

### New H-A3 (RQ-A / RQ-E)

> A function-preserving copy of an old column is fine-tuned on new data plus replay of its territory. It is promoted
> only under a held-out certificate with a stated error probability. This gives positive backward transfer on
> compatible regimes, keeps region-exact retention elsewhere, and beats replay at equal memory on a mixed
> separable + compatible stream.

- Decisive test: 50-task mnist_shift mix; final average vs ER (equal bytes) and ER-large (equal params); worst-task
  forgetting ≤ the certificate level.
- Status: open.
- First attempt (v3, run 0364e694484f): 0.771 vs 0.790, worst forgetting 0.175.

### New H-A4 (RQ-A / RQ-F)

> Isolation with certified gates beats an equally large dense network with replay only where regimes are separable
> (TV ≈ 1) and capacity binds. Where regimes are compatible, shared training with replay dominates. A plastic replay
> trunk underneath certified columns, **with growth triggered by measured interference on held-out buffer data**, gets
> both.

- First attempt (immediate-gain trigger, run a15f2b9f5e0e): it never grew (2 columns / 50 tasks) and was just replay
  (0.840 vs 0.866).
- Status: open. Recommended next experiment.

## dni/FAILED_IDEAS.md

- **[F-A-1] One-class protected regions for label-free growth** (density / PPCA / feature-Mahalanobis).
  - Exact and well covered, but they contain 64-98 % of an overlapping new regime's inputs (rotations).
  - Acquisition collapses: rotations 0.30 vs 0.87.
  - Lesson: protection must be fitted against the alternative, and that needs memory.
  - Run 90c335ec3345.
- **[F-A-2] A constant per-growth conformal level.**
  - Leakage adds up over growth events: forgetting 0.017 vs 0.002 with a summable schedule.
  - Run c2875b1b8c12.
- **[F-A-3] Read-only first-layer laterals as the reuse mechanism.**
  - No forward transfer at 200 or 1,000 examples per task (0.553 vs 0.562 without laterals).
  - Runs d5cb0a2e5608, e499ef604ae1.
- **[F-A-4] A certified gate on class-incremental CIFAR from scratch.**
  - The gate never opens: acquisition 0.042.
  - Even full old data certifies only 17-29 % of new-class images at α = 0.01.
  - Run dcd38e9bdb02.
- **[F-A-5] Immediate-gain growth trigger under a plastic replay trunk.**
  - The trunk always fits the current task, so the trigger never fires; forgetting comes later (0.055).
  - Lesson: trigger growth on measured interference, not on immediate gain.
  - Run a15f2b9f5e0e.

## Wave 1b (after commit 80fde32fd and the K/A critique)

### dni/HYPOTHESES.md

**H-A4 → refuted (discovery).** Pre-registered card: HYPOTHESIS_CARD_HA4.md. On the 100-task mix, seed 0:

| arm | final | run |
|---|---|---|
| ITG | 0.746 | fa5783412c41 |
| dense 1.8M + equal-byte replay | 0.856 | 8fc485452cd9 |
| NC-route | 0.773 | cfeeda65db5a |

The interference trigger isolates rotations (29 of 46), not permutations (10 of 54).

**New H-A5 (proposed id), refuted (discovery):**

> A separability trigger sends separable tasks to certified columns and the rest to the replay trunk; this beats both
> killers.

- Result: 0.816 (597d19959eec).
- The split is right (53/54 permutations, 45/46 rotations), but permutation columns capture 0.29 of the trunk-served
  inputs: trunk alone 0.879 vs model 0.758.
- Card: HYPOTHESIS_CARD_HA5.md.

**H-F1, equal-total control (perm-100, seed 0):**

| arm | final | forgetting | run |
|---|---|---|---|
| dense width 3730 (16.9M = CRG-D total) + equal-byte replay | 0.824 | 0.079 | f5160f9b9726 (114 CPU-min) |
| dense 1.8M / 3.3M + same replay | 0.809 / 0.811 | | |
| CRG-D | 0.861 | | |
| NC-route | 0.865 | | |

- Proposed status for H-F1: **supported (discovery) on a separable, capacity-binding stream, for isolated per-task
  experts with input routing.** The credit goes to isolation plus near-perfect routing (NC-route equals or beats
  CRG-D), not to the certificate.
- **Refuted** on the mixed streams.

**NC-route on perm-100** (harness runs, recorded):

| seed | final | forgetting | state | run |
|---|---|---|---|---|
| 0 | 0.865 | 0 | 0.31 MB | b2b9e20246d7 |
| 1 | 0.866 | 0 | 0.31 MB | 39899cfb5ad4 |

CRG-D scores 0.861 / 0.862. This confirms objection 1 of the critique end to end.

### dni/FAILED_IDEAS.md

- **[F-A-6]** Interference-triggered isolation (ITG). Interference marks overlap, which is exactly where isolation
  behind a certified gate fails. A per-update interference bound of 0.02 still accumulated to 0.109 forgetting.
  Run fa5783412c41.
- **[F-A-7]** A chain of past-certified one-sided gates (CRG / ITG / STG). Each gate is exactly 0 on *old* regions
  but arbitrary on *future* regimes. Later trunk-served inputs were captured 29 % of the time. Label-free routing
  needs a global comparison at test time, which gives up the exact-zero certificate. Run 597d19959eec.
