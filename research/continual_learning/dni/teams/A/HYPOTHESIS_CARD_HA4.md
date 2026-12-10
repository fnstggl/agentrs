# Hypothesis card: H-A4, interference-triggered growth (ITG)

Written before any H-A4 run (2026-12-10, ~05:55 UTC). The registry row is dni/HYPOTHESES.md H-A4. This card fixes the
design, the decision rules and the budget. Changes after seeing results must be listed at the end, with reasons.

## Claim

There are two kinds of regime in the stream:
- **separable** (pixel permutations, TV ≈ 1), where capacity binds;
- **compatible** (rotations), where regimes share labels and features.

A plastic dense trunk trained with replay serves the compatible regimes. A new task is diverted to a certified isolated
column only when learning it *in the trunk* causes measured interference on held-out old data. Together they reach
or beat the strongest dense model with replay, at equal total and at equal active parameters, on a 100-task mixed
stream. They also keep certified retention on the column-served half.

## Design (one configuration, fixed in advance)

**Trunk.**
- A dense MLP 784-1000-1000-10 (1.8M params) gives the base distribution of the mixture, p_0 = softmax(trunk(x)).
- At each task the trunk trains on the new task's 950 non-held-out images plus replay of the buffer-train halves of **trunk-served** tasks only.
- Adam is continued across tasks; 10 epochs; 64 new + 64 replay per step.

**Interference trigger (the one change vs a15f2b9f5e0e).** At task t:
1. Snapshot the trunk (weights + optimiser state).
2. Train a candidate trunk on task t.
3. On the held-out buffer halves (`buf_cal`, 50 points per task, never trained on by the trunk or the
   discriminators), measure for every trunk-served old task j:
   I_t = mean_j [acc_j(trunk before) − acc_j(trunk after)].
4. If I_t > δ = 0.02:
   - revert the trunk;
   - learn task t in a certified CRG-D column. Its gate is the new-vs-old discriminator, trained against ALL old
     buffers, with a summable conformal α_k (Σ ≤ 0.01); band 0.5; disc wd 0.1, 10 epochs.
   - The column has no laterals (n_par = 0): laterals gave nothing in wave 1 (A-F5).
   - Task t becomes column-served: its buffer is no longer replayed by the trunk, and it is excluded from later I.
5. Otherwise accept the candidate trunk (task t is trunk-served).

There is no immediate-gain criterion. δ is fixed at 0.02 now. The binomial SE of a 50-point accuracy is ≤ 0.07; the
pooled mean over ≥ 5 tasks has SE ≤ 0.03.

**Memory.**
- 100 images per task: 50 for training / replay, 50 held out for interference and conformal calibration.
- That is 10,000 images for 100 tasks, the same bytes given to every replay baseline.
- First task: the trunk learns it; there is nothing to interfere with.

**Stream.** `mnist_shift(seed=0, n_tasks=100, kind="mix")`, 1,000 training images per task, validation inputs only.
Full accuracy rows every 20 tasks, acquisition every task.

## Baselines (all with an equal-byte replay buffer of 10,000 images, reservoir)

| id | model | why |
|---|---|---|
| **KILLER-T** | dense MLP with **equal total params** to ITG at the end of the stream | is the structure worth more than the same parameters used densely? |
| KILLER-A | dense MLP with **equal active params** to ITG (mean per input) | is it worth more at the same inference cost? |
| D-1000 | dense MLP 1000 (= the trunk alone) + replay | the trunk without columns |
| CRG-D v2 | certified columns only (wave 1) | isolation without a trunk |
| fresh | one column per task, ORACLE task id | plasticity reference only |

## Outcome branches (decided on final average accuracy over all 100 tasks, seed 0, then seed 1 only if B1)

- **B1, supported (discovery):** all of the following hold. Then run seed 1.
  - ITG ≥ max(KILLER-T, KILLER-A) + 0.02;
  - average forgetting on column-served tasks ≤ 0.01;
  - rotation-subset final ≥ D-1000's rotation subset − 0.02.
- **B2, tie:** |ITG − max(KILLER-T, KILLER-A)| < 0.02. Retention certificate on part of the stream, no accuracy
  merit. Iterate at most once (δ only, chosen on a seed-1 20-task prefix, never on seed 0), else drop.
- **B3, refuted (discovery):** ITG < max(KILLER-T, KILLER-A) − 0.02. Record in FAILED; Family 1 isolation has no
  accuracy win on mixed streams at this scale.
- **Degenerate diagnostics, reported whatever the branch:**
  - the trigger fires on < 5 or > 95 tasks (it collapses to the trunk or to CRG-D);
  - the fraction of permutation vs rotation tasks sent to columns (the hypothesis predicts mostly permutations).

## Budget

- CPU 48 only, about 3 h wall in total, including the H-F1 equal-total control (dense width 3730, about 65 CPU-min,
  declared over the usual 30).
- ITG run: ≤ 30 CPU-min.
- KILLER-T may exceed 30 CPU-min. It is declared here because it is the decisive baseline.

## Changes after the card was written

1. **Before the seed-0 run.** A seed-1, 8-task smoke run (trunk 300) showed that older columns' gates claimed new
   trunk-served permutations (acquisition 0.12).
   - Fix: every trunk-served task also gets a gated "trunk pointer". It has a new-vs-old discriminator whose gate is
     exactly 0 on the old conformal region, and it routes its own inputs back to the trunk.
   - The design is otherwise unchanged. δ, the trunk width and the column configuration were not tuned.
2. **After the critique (coordinator, ~06:12).** Three additions:
   - The NC-route baseline (nearest-centroid router + fresh columns) is a mandatory arm.
   - Any trigger must beat both NC-route and dense + replay on the mixed stream.
   - α accounting is fixed in the code: `alpha_eff` per gate. The seed-0 ITG run had already loaded the old code.
3. **Early stop (coordinator rule 4).**
   - The pre-registered run finished at 0.746 (run fa5783412c41). It cannot plausibly reach dense + replay (0.866 on
     mix-50).
   - KILLER-T (≈ 10.3M dense) and KILLER-A (≈ 5.3M dense) are therefore **not run**.
   - Instead, the cheaper D-1000 (1.8M total and active, i.e. smaller than ITG on both axes) and NC-route are run on
     the same stream.
   - If D-1000 ≥ ITG, ITG is dominated at strictly fewer parameters. This assumes dense + replay does not get worse
     with width: on perm-100, 1.8M → 3.3M gave 0.809 → 0.811; on mix-50, 0.09M → 8M gave 0.790 → 0.866.


## Outcome: branch B3, refuted (discovery), early stop by coordinator rule 4

| system (100-task mix, seed 0) | final | perm | rot | forgetting | total / active | run |
|---|---|---|---|---|---|---|
| ITG δ = 0.02 | 0.746 | 0.795 | 0.689 | 0.045 / 0.30 | 10.3M / 5.3M | fa5783412c41 |
| D-1000 dense + equal-byte replay | **0.856** | 0.821 | **0.897** | 0.051 / 0.18 | 1.8M / 1.8M | 8fc485452cd9 |
| NC-route | 0.773 | 0.868 | 0.662 | 0.013 / 0.29 | 9.0M / 0.17M | cfeeda65db5a |
| fresh, ORACLE | 0.873 | 0.874 | 0.870 | 0 | 9.0M / 0.09M | 387280650ae8 |

- ITG is below both mandatory arms.
- It is dominated by a dense model smaller on both the total and the active parameter axis.
- The trigger isolated 29 of 46 rotations and 10 of 54 permutations, the reverse of the prediction.
