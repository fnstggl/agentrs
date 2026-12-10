# I2 toy results: Clonal Recombination Library (CRL) on a latent-concept stream

**Status: supported (discovery) for the core mechanism on a synthetic boolean world. Nothing here is confirmed.**

All runs used one thread on CPU 103, each run under 10 minutes. The whole sweep is about 1 CPU-hour.

## 1. Setup

**World** (`world.py`):
- Inputs x ∈ {0,1}^32, uniform.
- 46 latent concepts in 5 levels, with [10, 10, 10, 8, 8] per level.
- Each concept is a random non-degenerate, balanced boolean function of 2 parents (p = 0.7) or 3 parents (p = 0.3).
  Parents come from the previous one or two levels; level 0 is the raw bits.
- 20% of the concepts below the top level are **hidden**: never presented as tasks, but still used as parents.
  This gives 38 main tasks per world.
- A late block of 7 tasks follows the main stream:
  - 4 **novel** gates over raw bits, a plasticity probe;
  - 3 **dense** majority-of-7 concepts, a unit-class-bias probe.
- Each task is shown once, with K labelled examples and 5% label noise, in jittered level order.
- Accuracy is measured on 4000 fresh inputs against **noise-free** truth.

**Learner, CRL** (`crl.py`; Architecture A of PROPOSAL_I2):
- Exhaustive recombination search over the pool (raw bits plus library units), with classes f1, f2, f3 and d2
  (a new hidden helper plus a head).
- Deterministic-table + global-noise evidence; commit iff the evidence beats the reference by more than 8 bits.
- Committed units are frozen and appended, de-duplicated by fingerprint.
- A task closes (raw data dropped) iff the head's training error is ≤ 0.12. Otherwise it stays open and
  re-reacts when the library grows.
- Inference evaluates only the head's dependency closure.

**Same-hypothesis-class ablations.** These are the fair test of compounding.
- `crl_raw`: no library. Every task is searched from raw bits with the same classes, including d2.
- `crl_stopgrow`: the library is frozen after stage A (the first 9 tasks). Every later task keeps **perfect raw
  memory** (its open buffer) and its best hypothesis over the frozen library.
  This is the "frozen model + perfect memory" of the brief, built in CRL's own representation.

**Other baselines.** All get perfect memory of the raw stream.
- `knn_raw_k{1,5}`: Hamming k-NN.
- `rf_ridge`: a frozen random sign-feature model (4096 features) with kernel ridge; λ chosen by closed-form LOO.
- `frozen_mlp_{logreg,knn}`: an MLP (32-256-256) trained jointly on the stage-A tasks, then frozen. Later tasks get
  logistic regression or cosine k-NN on its features.
- Multi-head MLP (32-256-256, Adam lr 1e-3, 300 steps per task):
  - `mlp_ft`: sequential fine-tuning, no memory;
  - `mlp_replay`: each batch is half current task, half uniform over everything stored;
  - `mlp_fresh`: a new network per task;
  - `mlp_joint`: offline multi-task training on all data, as a reference.

**"learn" versus "final".**
- "learn" is accuracy right after the task's block.
- "final" is accuracy at the end of the stream.
- "main-all" averages the 38 main tasks.

## 2. Discovery iterations (K=64, seeds 0-2, final accuracy, `results/disc/`)

| iteration (one change each) | L3 | L4 | L5 | main-all | decision |
|---|---|---|---|---|---|
| v0: KT per-cell evidence, re-entry on | 0.899 | 0.817 | 0.664 | 0.866 | iterate |
| v1: deterministic-table + global-noise evidence | 0.904 | 0.826 | 0.708 | **0.880** | **keep** |
| v1 + strict admission (only err ≤ τ units reusable) | 0.910 | 0.825 | 0.703 | 0.880 | discard (neutral) |
| v1 + coalition (cooperative helper) commits | 0.911 | 0.826 | 0.715 | 0.884 | not default: +0.004 for 2.5× compute; 1 helper in 3 runs |
| v1 + two-compartment parent prior | 0.892 | 0.761 | 0.671 | 0.858 | discard |
| v1, 2 passes (stream condition, not a learner change) | 0.953 | 0.937 | 0.866 | 0.946 | re-entry pays once new data arrive |
| v1 + coalition, 2 passes | 0.953 | 0.942 | 0.866 | 0.947 | no measurable effect |

## 3. Main result (K=64, world seeds 0-4; `results/main/crl_K64_s*.json`, `mlp_K64_s*.json`)

Final accuracy: mean over the tasks of a level, then mean ± sd over 5 worlds.

| learner | L1 | L2 | L3 | L4 | L5 | novel | dense | main-all |
|---|---|---|---|---|---|---|---|---|
| **crl_full** | 0.993 | 0.933 | **0.884** | **0.809** | **0.703** | 0.988 | 0.642 | **0.869 ± 0.03** |
| crl_stopgrow (frozen library + perfect memory) | 0.993 | 0.915 | 0.806 | 0.660 | 0.643 | 0.994 | 0.655 | 0.814 ± 0.02 |
| crl_raw (no library) | 0.993 | 0.849 | 0.658 | 0.610 | 0.615 | 0.994 | 0.692 | 0.754 ± 0.02 |
| rf_ridge (frozen RF + memory) | 0.707 | 0.696 | 0.626 | 0.608 | 0.617 | 0.685 | **0.805** | 0.655 ± 0.01 |
| knn_raw_k5 | 0.685 | 0.662 | 0.613 | 0.592 | 0.594 | 0.666 | 0.678 | 0.633 ± 0.01 |
| frozen_mlp_logreg | 0.701 | 0.670 | 0.613 | 0.581 | 0.572 | 0.652 | 0.731 | 0.631 ± 0.01 |
| frozen_mlp_knn | 0.699 | 0.631 | 0.601 | 0.580 | 0.583 | 0.617 | 0.591 | 0.622 ± 0.01 |
| mlp_joint (offline reference) | 0.698 | 0.688 | 0.620 | 0.591 | 0.583 | 0.672 | 0.772 | 0.640 ± 0.02 |
| mlp_replay (perfect memory) | 0.681 | 0.672 | 0.617 | 0.588 | 0.587 | 0.665 | 0.743 | 0.633 ± 0.01 |
| mlp_fresh | 0.696 | 0.681 | 0.618 | 0.590 | 0.589 | 0.670 | 0.789 | 0.639 ± 0.01 |
| mlp_ft (no memory) | 0.591 | 0.612 | 0.580 | 0.546 | 0.565 | 0.656 | 0.733 | 0.583 ± 0.01 |

**CRL diagnostics** (crl_full, K=64, mean over 5 worlds):
- 33 library units, of which 5.8 are hidden helpers.
- 20.4 tasks still open at the end, holding 1306 raw examples, against 2880 examples kept by the perfect-memory
  baselines.
- 1.2 retroactive solutions per run.
- 5.2 "false commits" per run (frozen heads with test accuracy < 0.9).
- Mean inference closure 3.2 units (max 13.8). Library search took 6 s per run.

**Retention.**
- Tasks committed at learn time (132 across 5 worlds) changed by **exactly 0.0000** between learn and final.
- The only learn → final changes come from the 6 retroactively solved tasks: +0.24, +0.38, +0.38, +0.30, +0.09
  and **−0.068**. In that last case the late commit was worse on test than the provisional guess it replaced.

**Compounding signature** (committed heads, crl_full, K=64):

| level | fraction uncommitted | raw-circuit size of the head's closure | head size in library coordinates | heads using units ≥ 10 tasks old | mean age span of the closure (tasks) |
|---|---|---|---|---|---|
| L1 | 0.03 | 1.2 | 1 unit (fan-in ≤ 3) | 0.00 | 0.1 |
| L2 | 0.23 | 2.5 | 1 unit | 0.35 | 7.6 |
| L3 | 0.33 | 4.8 | 1 unit | 0.89 | 16.4 |
| L4 | 0.52 | 8.9 | 1 unit | 1.00 | 26.0 |
| L5 | 0.82 | 8.7 | 1 unit | 1.00 | 32.0 |

Committed deep heads cost one fan-in ≤ 3 unit in library coordinates, while their raw circuits grow about 2× per
level. Every committed L4/L5 head reuses abilities acquired ≥ 10 tasks earlier, unchanged. That is the
compounding mechanism working.

The *fraction uncommitted* column shows where it stops working: 82% of L5 tasks never reach evidence at K=64.

## 4. Stream conditions (K=64, seeds 0-4, final accuracy; `results/cond/`)

| condition | learner | L3 | L4 | L5 | main-all |
|---|---|---|---|---|---|
| **no hidden concepts** (complete curriculum) | crl_full | 0.933 | 0.909 | **0.831** | **0.932** |
| | crl_stopgrow | 0.801 | 0.678 | 0.632 | 0.826 |
| | crl_raw | 0.696 | 0.627 | 0.617 | 0.766 |
| | rf_ridge | 0.633 | 0.611 | 0.606 | 0.653 |
| **scrambled order** (jitter 10, near random) | crl_full | 0.832 | 0.780 | 0.651 | 0.841 |
| | crl_stopgrow | 0.737 | 0.660 | 0.619 | 0.786 |
| | crl_raw | 0.690 | 0.618 | 0.607 | 0.760 |
| **2 passes** (each task revisited with K fresh examples; baselines get all 2K examples at the first visit) | crl_full | 0.924 | 0.912 | 0.833 | 0.924 |
| | crl_stopgrow | 0.850 | 0.727 | 0.668 | 0.846 |
| | crl_raw | 0.743 | 0.664 | 0.623 | 0.790 |
| | rf_ridge | 0.644 | 0.618 | 0.621 | 0.676 |

## 5. Sample-size sweep (seeds 0-4, final accuracy; `results/main/crl_K{32,64,128}_s*.json`)

| K | learner | L3 | L4 | L5 | main-all | library units | open tasks at end |
|---|---|---|---|---|---|---|---|
| 32 | crl_full | 0.639 | 0.611 | 0.607 | 0.717 ± 0.02 | 5.0 | 40.0 |
| 32 | crl_stopgrow | 0.639 | 0.611 | 0.608 | 0.721 ± 0.02 | 2.2 | 42.8 |
| 32 | crl_raw | 0.617 | 0.611 | 0.599 | 0.712 ± 0.01 | 5.0 | 40.0 |
| 32 | rf_ridge | 0.601 | 0.594 | 0.599 | 0.628 ± 0.00 |  |  |
| 64 | crl_full | 0.884 | 0.809 | 0.703 | 0.869 ± 0.03 | 33.0 | 20.4 |
| 64 | crl_stopgrow | 0.806 | 0.660 | 0.643 | 0.814 ± 0.02 | 10.0 | 36.4 |
| 64 | crl_raw | 0.658 | 0.610 | 0.615 | 0.754 ± 0.02 | 19.0 | 30.0 |
| 64 | rf_ridge | 0.626 | 0.608 | 0.617 | 0.655 ± 0.01 |  |  |
| 128 | crl_full | 0.950 | 0.959 | 0.872 | 0.947 ± 0.03 | 57.8 | 11.4 |
| 128 | crl_stopgrow | 0.846 | 0.755 | 0.677 | 0.851 ± 0.02 | 10.2 | 36.2 |
| 128 | crl_raw | 0.739 | 0.672 | 0.637 | 0.794 ± 0.01 | 27.0 | 28.4 |
| 128 | rf_ridge | 0.651 | 0.629 | 0.623 | 0.684 ± 0.01 |  |  |

**Compounding gap, full − stopgrow** (library growth versus frozen library + perfect memory; L3 / L4 / L5):

- K=32: +0.000 / +0.000 / -0.001
- K=64: +0.078 / +0.149 / +0.060
- K=128: +0.104 / +0.204 / +0.196

The gap switches on above a per-task evidence threshold.

- **K=32.** The 8-bit margin plus the structure cost is almost never met: about 5 units committed, 40 tasks still open.
  With no growth there is no compounding, and CRL ≈ its frozen and raw ablations (0.717 / 0.721 / 0.712).
- **K=128.** Deep heads commit: 10% uncommitted at L5 versus 82% at K=64.
  - The L5 closures span 15.9 raw-circuit units while each head is a single fan-in ≤ 3 unit, and 100% of L4/L5
    heads reuse units at least 10 tasks old.
  - The L4/L5 gap over the frozen-library + perfect-memory control is about +0.20.

**This is a falsifiable regime boundary.** Compounding through evidence-gated freezing needs enough evidence per
acquisition step. Below that, the system silently degrades to a frozen learner with memory.

### MLP hyper-parameter check (seed 0, K=64, final main-all)

| config | mlp_joint | mlp_replay |
|---|---|---|
| default: lr 1e-3, wd 0, 300 steps per task, width 256 | 0.668 | 0.653 |
| A: lr 3e-3, wd 1e-3, 600 steps per task | 0.647 | 0.644 |
| B: width 1024, wd 1e-2 | not run | not run |

Config B was stopped (my own process) because it would have exceeded the 10-minute per-run budget. CPU 103 was
also shared with two foreign processes from `dni/teams/G` during this phase, which slowed my runs about 3×.

The default is not obviously under-tuned. MLPs do not reach CRL's accuracy on these sparse concepts with 64
examples per task, even with the whole stream in memory and offline joint training.

### MLP baselines with more data (K=128, seeds 0-1, final; `results/main/mlp_K128_s{0,1}.json`)

| learner | L1 | L3 | L4 | L5 | main-all |
|---|---|---|---|---|---|
| crl_full (same 2 worlds) | 1.000 | 0.985 | 0.979 | 0.933 | 0.977 |
| crl_stopgrow | 1.000 | 0.902 | 0.747 | 0.660 | 0.867 |
| mlp_joint (offline) | 0.772 | 0.658 | 0.604 | 0.593 | 0.681 |
| mlp_replay (perfect memory) | 0.759 | 0.666 | 0.606 | 0.597 | 0.678 |
| frozen_mlp_logreg | 0.775 | 0.647 | 0.601 | 0.584 | 0.675 |
| rf_ridge | 0.770 | 0.669 | 0.605 | 0.609 | 0.689 |

These cells also serve as the 2-pass MLP control. With 2 passes the baselines receive 2×64 = 128 examples per
task at the first visit, which is exactly this setting, so the planned `p2mlp` cells were not run. The K=32 MLP
cells were skipped for time.


## 6. Honest reading

**What is supported (discovery).**
1. **Compounding over a matched frozen-plus-memory control.** Inside one hypothesis class and one search
   procedure, letting the library grow beats freezing it after stage A while keeping perfect raw memory of every
   later task.
   - K=64: +0.08 at L3, +0.15 at L4, +0.06 at L5; main-all 0.869 vs 0.814 over 5 worlds.
   - Complete curriculum: +0.13 / +0.23 / +0.20.
   - The gain comes from the library: removing it (crl_raw) collapses deep levels to about 0.61-0.66.
2. **Zero destructive forgetting.** Retention is bitwise by construction, and verified. Backward transfer
   (retroactive solutions) is mostly positive.
3. **Bounded inference.** A decision costs |closure| ≤ about 23 unit evaluations whatever the library size.
4. **Kept plasticity.** Novel late tasks are learned at 0.988-0.994, as well as at the start of the stream.

**What failed or is weak.** These count as much as the successes.
1. **Error cascade.**
   - At K=64, the evidence rule freezes partly correct heads (about 5 per run with test accuracy < 0.9).
   - Their children inherit the error; 82% of L5 tasks never commit, and L5 reaches only 0.70.
   - Re-entry fixes part of this only when new data arrive (2 passes: L5 0.703 → 0.833; 15.6 retroactive solutions and 4.2 head supersessions per run).
2. **Hidden intermediates are mostly not rediscovered.**
   - About 12% of hidden concepts are recovered by any unit at ≥ 0.97 agreement.
   - Coalition funding found the right hidden concept in a diagnostic but could not pay for it, because its
     parent was imperfect.
   - This is the statistical-query (SQ) barrier: parity-like intermediates have no marginal signal.
3. **Unit-class bias.** On dense majority-of-7 concepts, a frozen random-feature model with ridge regression beats
   CRL clearly (0.805 vs 0.642). CRL's sparse lookup units are the wrong vocabulary, and nothing in CRL invents a
   new unit *class*.
4. **Order sensitivity.** A near-random order costs 0.03 main-all and 0.05 at L5. It is partly rescued by
   retroactive solutions (4.8 per run).
5. **The non-CRL baselines are weak on this world.** MLPs and k-NN sit at about 0.58-0.66 even on L1 at K=64.
   Sparse boolean concepts of 2-3 out of 32 bits are sample-hard for generic learners; see the hyper-parameter
   check above.
   - So the large gap to MLPs mostly reflects **CRL's inductive bias matching the world**. It is not evidence of
     compounding.
   - The evidence for compounding is the matched trio crl_full > crl_stopgrow > crl_raw.
6. **Exhaustive search only scales to pools of about 100.** Nothing here tests screened recombination at
   P ≈ 10³-10⁴, where XOR-type parents are invisible to marginal screening.
7. **Task identity is given.** Not tested without it.

## 7. Reproduce

```
cd dni/teams/I2
taskset -c 103 /workspace/venvs/clr/bin/python run_toy.py --seed 0 --K 64 --out results/x.json   # one cell
./sweep_discovery.sh      # section 2 (the coalition and compart rows were run as separate commands; see PROGRESS.md)
./sweep_main.sh           # sections 3-5
python summarize.py results/main/crl_K64_s*.json results/main/mlp_K64_s*.json
```
