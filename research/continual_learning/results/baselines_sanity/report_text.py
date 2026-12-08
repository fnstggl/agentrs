"""Static narrative for REPORT.md (assembled by `run_sanity.py report`: HEAD + generated tables + RESULTS)."""

HEAD = r"""# Neural baselines: implementation and first sanity comparison (IMPL-N)

2026-12-08, IMPL-N (baseline implementation team). Status: **sanity run, not a tuned benchmark.** All numbers here
are `[EMP-ours]`: 3 seeds, one separate dev seed for a small hyper-parameter sweep, CPU only. The team that built
these baselines reports them; an independent rerun is still pending (README rule 7).

## 1. Implemented learners

Code: `src/clr/neural.py` (registry `REGISTRY`, `make(key, stream, **kw)`, re-exports), `neural_base.py`,
`neural_basic.py`, `neural_replay.py`, `neural_constrained.py`, `neural_expand.py`, `neural_plastic.py`.

Every learner implements the `clr.core.Learner` protocol and shares one MLP backbone
(`MLP(in_dim, hidden, out_dim, activation)`). Regression uses MSE; classification uses cross-entropy over all
classes. There is one head and no task id unless stated.

- **Determinism.** Each learner is deterministic given its seed (torch.Generator plus numpy Generator).
- **`state_dict()`** contains only numpy arrays and Python scalars: weights, optimiser state, buffers, Fisher and
  bases, and RNG states.
- **`resources()`** reports `n_params_total`, `n_params_active`, `persistent_bytes` (= bytes of everything in the
  state dict) and `stored_samples`. It also reports `transient_samples`: the current-task sample that EWC, OGD and
  GPM use only at the boundary, then clear. Finally `train_flops`, an estimate: 3 × forward FLOPs per trained row,
  plus method extras such as memory gradients, Jacobians and projections. And `notes`.
- **`diagnostics(x)`** reports, per hidden layer:
  - ReDo-dormant fraction (τ = 0.1) and dead fraction;
  - effective rank (Roy & Vetterli, as in Dohare et al. 2024) and srank₀.₀₁;
  - feature norm, weight Frobenius norm and mean |w|;
  - the last gradient norm and loss.

  For GPM and OGD it also reports the protected-subspace component of the applied update and the saturation.

| learner (registry key) | follows | deviations / notes |
|---|---|---|
| FineTune (`finetune`) | sequential SGD or Adam | — |
| Frozen (`frozen`, `frozen_t0`) | random net with nothing trained / train on task 0, then freeze all | zero forgetting by construction, zero plasticity |
| FrozenRetrieval (`frozen_knn`) | frozen encoder (random, identity or task-0) + distance-weighted kNN over stored samples | non-parametric. Stores raw samples, each distinct sample once |
| Joint (`joint`) | at each boundary: re-initialise, then train `joint_epochs` passes over all distinct samples seen | **stores all data. Reference only, not a continual learner** |
| Replay (`replay`) | reservoir ER (Vitter's algorithm R); replay batch = incoming batch | with multi-epoch streams a sample can occupy two slots, as in mammoth. `dedupe=True` prevents this |
| MIR (`mir`) | ER-MIR as in the official `retrieve_replay_update` [CODE optimass/Maximally_Interfered_Retrieval mir.py]: virtual SGD step (lr 0.1), top-10 loss increase among 50 candidates, current task excluded | the real optimiser is Adam. The official code uses SGD with lr = virtual lr |
| DER++ (`derpp`) | mammoth `derpp.py` [CODE]: α·MSE to logits stored at insertion + β·CE; two independent buffer batches | α = β = 0.5, not tuned |
| CLEAR-sup (`clear_sup`) | supervised analogue of CLEAR. Behavioural cloning becomes KL(stored softmax ‖ current); value cloning becomes MSE to stored outputs; 50/50 mix | for regression it reduces to DER++, so it is reported for classification only |
| EWC (`ewc`) | online EWC (Kirkpatrick 2017; online form of Schwarz 2018) with the **exact** diagonal of the true Fisher: Σ_c p_c (∂ log p_c)² for classification, Σ_k (∂f_k)² for regression | mammoth `ewc_on` uses a p(y_true)-weighted empirical variant instead. Ours equals a brute-force loop to 1e-14 (test) |
| SI (`si`) | Zenke 2017. ω = −(gradient of the *unregularised* loss) × (realised Δθ), as in pathint / mammoth `si.py` [CODE] | no gradient clipping (mammoth clips at 1) |
| A-GEM (`agem`) | Chaudhry 2019. Reference gradient on ≤ 256 samples from past-task memory; project when g·g_ref < 0 | memory is a per-task ring buffer, as in GEM |
| GEM (`gem`) | official `project2cone2` dual QP with margin 0.5 and eps 1e-3 [CODE GradientEpisodicMemory gem.py@34c6b8e] | quadprog is replaced by an exact NNLS reformulation (u = v − margin, P = LLᵀ). Equals SLSQP on the primal (test) |
| OGD (`ogd_grad`, `ogd_disp`, `ogd_both`) | Farajtabar 2020. Gram–Schmidt basis of output gradients on 20 samples per task: GTL for classification, all outputs for regression | `grad` = the paper's method (which used SGD); `disp` projects the optimiser's actual displacement; `both` also feeds Adam the projected gradient (§7). Not checked against official code; kb OGD+ reproduction notes agree on GTL and plain SGD |
| GPM (`gpm_grad`, `gpm_disp`, `gpm_both`) | Saha 2021. Layer-wise input bases, energy threshold 0.97, ≤ 300 samples per task, official `update_GPM` [CODE sahagobinda/GPM main_pmnist.py] | biases are kept and treated as weights on a constant-1 input (the official nets are bias-free). First-task basis size follows the paper's minimal-k criterion; the code keeps one vector fewer (kb C-IMPLN-4). `grad` = official (plain SGD); `disp` = projected displacement; `both` = projected gradient + projected displacement |
| PNN (`pnn`) | Rusu 2016 Eq. 1. New column per task, linear laterals from all previous columns, old columns frozen and removed from the optimiser | **needs the task id at test, so it is valid only under ORACLE** (stated in `notes`). No Eq. 2 adapters; lateral initialisation is our own choice |
| Experts (`experts`) | fresh expert per task, older ones frozen. Task-agnostic router: one diagonal Gaussian per expert over raw inputs (Welford statistics, no stored samples), hard argmax | under ORACLE a known id overrides the router. `route(x)` exposes the routing decision |
| ContinualBackprop (`cbp`) | generate-and-test from the official `gnt.py`, with AdamGnT (per-element Adam step) [CODE loss-of-plasticity@3138c55]. Contribution utility, decay 0.99, maturity 100, replacement rate 1e-4, fractional accumulation | the next-layer bias "correction" in `gnt.py` is a no-op, because the mean is zeroed before use (kb C-IMPLN-3, D-IMPLN-1). We reproduce the code's behaviour; the intended correction is an option |
| ReDo (`redo`) | Sokar 2023 / official recycler. Score E\|h\| / mean. τ-dormant units get re-drawn incoming weights, zero outgoing weights and reset Adam moments, every 100 steps | re-initialisation uses the backbone's own distribution (official: xavier). The paper's τ could not be verified from the fetched config; τ = 0.1, configurable |
| Shrink & Perturb (`snp`) | `boundary`: θ ← 0.4θ + 0.1·θ_fresh at each boundary, then a new optimiser (official `shrink_perturb` defaults) [CODE JordanAsh/warm_start run.py]. `step`: L2 + Gaussian noise every step (Dohare 2024 variant) | — |

PackNet-lite (optional) was not implemented.

**Setting compatibility.**
- Task-free without help: finetune, frozen-random, frozen-knn, replay, mir, derpp, clear-sup, cbp, redo, snp-step.
- Boundary-based learners can consolidate every N samples on task-free streams (`pseudo_boundary_every=N`).
- PNN needs ORACLE.

## 2. Tests — `tests/test_neural.py` (61 tests)

`PYTHONPATH=src python -m pytest -q tests/test_neural.py`: 61 passed. One thread; 63 s wall and 18 s CPU on the
overloaded research lane (load average 90–140).

- **Every learner, every task type, round-trip.** Each registry learner, in both classification and regression, runs
  a 3-task stream through `run_stream`. Then: state dict → pickle → new instance → **bit-identical predictions**.
  They stay bit-identical after two more training steps, a boundary and one more step, so optimiser, buffer and RNG
  states are restored exactly.
- **Separate process.** Six learners are saved here and reloaded in a separate Python process with the same thread
  count: predictions are bit-identical.
- **Same seed, same result.** Identical R matrices for MIR, DER++, GEM, CBP and Experts.
- **Displacement projection on a linear model.** GPM and OGD with displacement projection (`disp` and `both`), Adam,
  float64. After 60
  Adam steps that actually learn a second task:
  - outputs on protected inputs change by < 1e-10, and the measured protected component of the applied displacement
    is < 1e-12;
  - with raw-gradient projection and Adam the outputs change by > 1e-4 and the component is > 1e-3;
  - with plain SGD, raw-gradient projection is also < 1e-10.
- **GPM-disp on a 64-unit ReLU MLP.** Exact (< 1e-9) on the protected samples. Per-layer saturation is logged; for
  example layer 0 uses 4/9 augmented dimensions with 3-d inputs plus bias.
- **PNN.** Column 0 is bit-identical after two further columns are trained, and so are its task-0 predictions.
- **Joint vs FineTune.** Joint ≥ FineTune on two conflict-free toys: class-incremental Gaussians (+0.2 margin) and a
  linear map on two input subspaces.
- **Other checks.** GEM QP = SLSQP projection. Exact Fisher = brute force. Joint and kNN store each distinct sample
  once. Diagnostics detect dead units and rank. AdamGnT = torch Adam when no units are reset.

## 3. Measured exactness of the projections (`projection_check.py` → `projection_check.json`, 3 seeds)

**Setup.**
- Task 0: linear targets on inputs from a random 3-d subspace of ℝ⁸.
- Task 1: full-dimensional inputs, a new target.
- 60 steps, lr 0.05, float64.
- GPM threshold 1; OGD uses all outputs of every task-0 sample.

*Drift* = max |Δ output| on task-0 inputs after task 1.
*Share* = ‖P_S Δ‖ / ‖Δ‖ for the applied step Δ, maximum over steps.

| model | method / optimiser | drift, protected samples | drift, held-out task-0 inputs | share in protected subspace |
|---|---|---|---|---|
| linear | GPM or OGD, displacement-projected (Adam or SGD+momentum) | ≤ 4.6e-14 | ≤ 4.4e-14 | ≤ 1.3e-14 |
| linear | GPM or OGD, raw gradient + Adam | 2.0–3.4 | 2.5–4.2 | 0.72–0.91 |
| linear | GPM or OGD, raw gradient + SGD momentum 0.9 | 2.3–7.1 | 2.3–7.0 | 0.41–0.91 |
| linear | GPM or OGD, raw gradient + plain SGD (published setting) | ≤ 6.9e-15 | ≤ 6.8e-15 | ≤ 2.4e-15 |
| MLP 64 ReLU | GPM, displacement-projected (Adam / SGD+momentum) | ≤ 2.8e-13 | **0.28–0.77** | ≤ 4.8e-15 |
| MLP 64 ReLU | GPM, raw gradient + plain SGD | ≤ 5.5e-14 | 0.23–0.43 | ≤ 6.7e-15 |
| MLP 64 ReLU | GPM, raw gradient + Adam | 3.7–7.6 | 3.2–7.7 | 0.58–0.74 |
| MLP 64 ReLU | OGD, displacement-projected (Adam / SGD+momentum) | **2.9–8.5** | 3.6–7.1 | ≤ 6.0e-16 |
| MLP 64 ReLU | OGD, raw gradient + plain SGD | 1.3–3.0 | 1.9–3.1 | ≤ 3.0e-15 |
| MLP 64 ReLU | GPM / OGD, raw gradient + SGD momentum | diverged (NaN) at lr 0.05 | | 0.29–0.88 |

What this shows `[EMP-ours]`:

1. **Raw-gradient projection fails with adaptive or momentum optimisers.** Projecting the raw gradient does not
   constrain an Adam or momentum step: up to 91% of the applied step lies inside the protected subspace. Projecting
   the realised displacement does constrain it. With plain SGD the two are identical, and that is the setting the
   published GEM, GPM and OGD code uses (kb repos_B notes agree).
2. **GPM is exact only on stored inputs.** Its guarantee holds layer by layer (ΔW_l x = 0), but only for inputs whose
   layer representations lie in the stored span. Other inputs of the same task drift, even with one hidden layer.
3. **OGD is only first-order.** On a nonlinear net the applied step is orthogonal to the stored output gradients to
   1e-16, yet protected outputs move by O(1) at this step size.

None of these methods is "zero forgetting" outside these exact conditions.

## 4. Environment notes (affect anyone running torch on the research lane)

- **Thread count.** With load average 90–140 on 16 logical CPUs, 2 OpenMP threads made small-MLP training about 5×
  *slower* than 1 thread: Joint on 6 tasks took 120–132 s with 2 threads vs 27 s with 1. Adam's `sqrt` cost 4 ms per
  call. All runs here use 1 thread.
- **Thread count changes bits.** kb C-RETG-9: reload under the same thread count when bit-identity matters.
- **Process start-up cost.** `PYTHONDONTWRITEBYTECODE=1` is set and the venv has no `__pycache__`, so every process
  recompiles torch. The first optimiser construction imports `torch.distributed.tensor` and `_dynamo` (~15–20 s cold).
  Fix: `export PYTHONPYCACHEPREFIX=/tmp/claude-0/clr-pycache-implN; unset PYTHONDONTWRITEBYTECODE`.
"""

PROTOCOL = r"""
## 5. Sanity comparison: protocol and exact commands

**Streams.**
- `cls` = `streams.gaussian_class_incremental(n_tasks=20, seed=s)`: 40 classes, 2 new per task, 60 train / 100 test
  per task. Single head over all 40 classes; accuracy.
- `comp` = `streams.split_heldout(streams.compositional_nonlinear(n_tasks=50, seed=s))`: 50 trained tasks, 64 train /
  128 test each; R² floored at −1. The 20 held-out tasks (unseen mechanism combinations) are scored once, after the
  stream, without training.

**Seeds.** s ∈ {0, 1, 2}; the stream seed equals the learner seed.

**Setting.** `BOUNDARIES`: task-agnostic test, boundaries known. PNN additionally runs under `ORACLE`, reported as its
own row and not comparable.

**Run configuration.** `RunConfig(batch_size=16, epochs=5, eval_every=1, curve_points=8)`, i.e. 20 steps per task.

**Backbone.** MLP (128, 128) ReLU, Adam.

**Hyper-parameters**, chosen on dev seed 100 only (`hp_choice.json`):
- Adam lr from {1e-3, 3e-3}, by FineTune's just-trained score. Chosen: 3e-3 on both streams.
- SGD lr from {0.01, 0.05}. Chosen: 0.05.
- At the chosen lr: EWC λ from {1, 10, 100, 1e3, 1e4} and SI c from {0.01, 0.1, 1, 10}, by final score.

On `cls` the shared lr 3e-3 hurt the regularisers: dev final accuracy was 0.20 (EWC) / 0.12 (SI) vs 0.33 / 0.34 at lr
1e-3. The `ewc[lr=1e-3]` and `si[lr=1e-3]` rows rerun them at lr 1e-3 with the strengths that were best there
(λ = 100, c = 1). The lr-1e-3 numbers come from a first dev sweep whose JSON files were overwritten when the sweep
was redone at the chosen lr. They are quoted from the run log; the `dev` phase now reproduces only the second
sweep.

**Fixed (untuned) settings.**
- Memory budgets: rehearsal M = 200 (cls) / 500 (comp) stored samples, about 17% / 16% of the stream. GEM and A-GEM
  use 10 per task, the same total.
- DER++ α = β = 0.5. MIR: 50 candidates, top 10.
- OGD: 20 samples per task. GPM: threshold 0.97.
- CBP: rr 1e-4, maturity 100. ReDo: τ 0.1, period 100. S&P: 0.4 / 0.1 at each boundary.
- PNN columns (64, 64) on cls and (32, 32) on comp, because lateral cost grows quadratically with the number of columns. Experts (128, 128).
- Analytic: `AnalyticLearner(FeatureMap("relu", in_dim, 1024, seed=s), lam=1)`, one-hot targets for cls.
- Joint: from scratch at each boundary, 5 epochs (matched), batch 16.

**Commands** (from `research/continual_learning`; each worker uses 1 thread):

```
export PYTHONPYCACHEPREFIX=/tmp/claude-0/clr-pycache-implN; unset PYTHONDONTWRITEBYTECODE
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 48-55,96-103 \
    /workspace/venvs/clr/bin/python results/baselines_sanity/run_sanity.py dev  --workers 4
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 48-55,96-103 \
    /workspace/venvs/clr/bin/python results/baselines_sanity/run_sanity.py main --workers 4
PYTHONPATH=src /workspace/venvs/clr/bin/python results/baselines_sanity/run_sanity.py report
PYTHONPATH=src /workspace/venvs/clr/bin/python results/baselines_sanity/projection_check.py
```

**Outputs.**
- Raw per-run JSON: `runs/<stream>/<learner>__s<seed>.json`. Each holds the full R matrix, within-task curves,
  resources after every row, end diagnostics, protected-component and saturation logs, routing accuracy and held-out
  scores.
- `summary.json`: per-run `clr.metrics.summarize` output.
- `TABLES.md`: the generated tables, reproduced below.

**Metric definitions.**
- Final = mean over all trained tasks after the last task. Min task = the worst of these.
- Learn = just-trained score (last curve point of a task's own training). Learn first/last 20% = the same,
  restricted to the first or last 20% of tasks.
- BWT = mean(final − just-trained). Forget = max-previous − final, mean and max over tasks 0..T−2.
- Gap = Joint final − final, per seed.
- Intervals are 95% t-intervals over 3 seeds (`clr.metrics.mean_ci`). With n = 3 they are wide.
"""

RESULTS = r"""
## 7. Observations (all `[EMP-ours]`; 3 seeds; ± = 95% t half-width; read with the caveats in §8)

**cls (class-incremental Gaussian clusters, 20 tasks, 40 classes, single head).**

- **Top of the table.** Ranked by final accuracy:

  | learner | final | notes |
  |---|---|---|
  | PNN[ORACLE] | 0.995 ± 0.003 | oracle task id, not comparable |
  | AnalyticLearner (ReLU random features 1024, ridge) | 0.990 ± 0.005 | 0 stored samples, 8.7 MB of statistics; worst task 0.967 |
  | frozen random-feature kNN | 0.976 ± 0.013 | all 1,200 samples stored |
  | Joint | 0.969 ± 0.012 | all data stored |

  This stream does **not** separate representation learning from memorisation: a frozen random network plus kNN is
  within noise of Joint. Use it only as a smoke test.
- **Shared-MLP methods.** Rehearsal (200 samples): replay 0.646 ± 0.065, GEM 0.632 ± 0.155, MIR 0.629 ± 0.186,
  CLEAR-sup 0.549 ± 0.241, DER++ 0.464 ± 0.286. Experts 0.714 ± 0.052, bounded by routing accuracy 0.715 (diagonal
  Gaussian router). Regularisers at lr 1e-3: SI 0.334 ± 0.136, EWC 0.284 ± 0.125; at the shared lr 3e-3: 0.132 /
  0.148. A-GEM 0.232. Fine-tuning: 0.105 (Adam) / 0.064 (SGD). Worst-task accuracy is 0.00–0.36 for every
  shared-MLP method.
- **Projection methods in a single head fail here, for two different reasons:**
  1. GPM: layer 0 (33 augmented input dims) fills up quickly (seed 0: saturation 0.67 after task 1, 1.00 after
     task 4; final per layer 1.00 / 0.84 / 0.65–0.75). The exact variant then cannot learn: just-trained accuracy is 0.051 for gpm-disp and
     0.166 for gpm-both. The leaky raw-gradient variant learns a little more (0.109) and ends higher (0.275 vs 0.218
     for gpm-both).
  2. OGD-GTL constrains only the ground-truth logit, so new-class logits rise on old inputs: ogd-both learns
     everything (0.921) and forgets everything (final 0.044). OGD-grad loses plasticity instead: just-trained 0.98 on
     the first 20% of tasks, 0.01 on the last 20%.

**comp (stationary compositional regression, 50 tasks + 20 held-out combinations).**

- **Analytic matches Joint.** AnalyticLearner reaches 0.772 ± 0.023 R², held-out 0.723 ± 0.045, with 0 stored
  samples. Joint reaches 0.782 ± 0.031 (held-out 0.711) while storing all 3,200 samples. The gap is 0.009 ± 0.053.
- **Rehearsal is close to Joint with 500 samples:** replay 0.760, GEM 0.745, MIR 0.742, DER++ 0.742; held-out
  0.66–0.71.
- **OGD-both comes close with no stored samples:** 0.732 ± 0.038, held-out 0.700. But it persists a
  2000 × 18,946 gradient basis (152 MB, ~560× replay's entire persistent state including weights) and costs 385 GFLOP (vs 3.6 for replay). Not a free
  lunch.
- **Regularisers and other projections fall behind:** OGD-disp 0.616, EWC 0.601, SI 0.570, A-GEM 0.501, OGD-grad
  0.482, GPM-both 0.407, GPM-grad 0.229, GPM-disp 0.029 (layer 0, 17 augmented dims, saturates). Fine-tuning: Adam 0.366,
  SGD 0.263.
- **Experts and PNN do not compose.**
  - Experts: zero forgetting (routing accuracy 1.00, because the task descriptor is in the input), final 0.686, but
    held-out only 0.052. An expert trained on 64 samples does not compose.
  - PNN[ORACLE] (32-unit columns): 0.388, held-out −0.73.

**Directive §8: what the published raw-gradient projection does with Adam.**
- In the real streams, the protected-subspace share of the *applied* step for raw-gradient projection with Adam was
  0.21 (OGD) / 0.41 (GPM) on cls and 0.31 / 0.24 on comp (mean over steps after task 0; max 0.34–0.93).
- The displacement-projected variants stay at ≤ 2.3e-6 relative share (float32 round-off).
- Projecting only the displacement while Adam's moments see raw gradients stalls learning: GPM-disp learns least of
  all trained learners in both tables. On cls its just-trained accuracy is 0.00 from task 2 on, although after task 1
  only 67% / 22% / 10% of the layer dimensions are protected. Projecting both the gradient and the displacement (`proj="both"`) is exact *and* trainable:
  GPM 0.029 → 0.407 and OGD 0.616 → 0.732 on comp. The `both` variant is a new recommendation from this run.
  The exactness of `both` is tested on the linear model; its performance advantage is measured on 3 seeds only.

**Directive §10: plasticity.**
- *Adam loses plasticity on cls; SGD does not.* Fine-tuning with Adam: just-trained accuracy 0.98 on the first 20%
  of tasks, 0.32 ± 0.30 on the last 20%. SGD: 1.00 / 1.00.
- *Resetting Adam's state at every boundary restores most of it* (0.99 / 0.80 ± 0.20), even though the dormant
  fraction rises (0.375 vs 0.277). The cause is consistent with optimiser state rather than dead units `[HYP]`; it
  answers Q-IMPLN-2 in part.
- S&P (0.97 / 0.91) recovers plasticity the same way, but forgets everything (final 0.039).
- CBP with its published defaults replaced only 3 units per layer on cls and 11 on comp (rr = 1e-4 over
  400–1,000 steps), so this run is effectively *not a test of CBP*.
- ReDo, with scores computed on 16-sample single-task batches, recycled 405–440 (cls) and 747–862 (comp) units of
  the 128-unit second layer. That is most of the layer at every recycling event. It destroyed old knowledge (comp
  final −0.457 ± 0.832). This is the failure directive §10 warns about: recycling units by their utility on the
  current task alone.

## 8. Caveats, deviations and what was NOT done

- **Statistics.** Sanity scale: 3 seeds, small streams, ~20 optimiser steps per task. Only the Adam lr and the
  EWC/SI strengths were tuned, on one dev seed. DER++, MIR, GEM margin, OGD/GPM settings, CBP, ReDo and S&P use
  published or default values. All rankings are provisional; several CIs overlap.
- **Shared learning rate.** All Adam methods share one lr (3e-3, picked by fine-tuning plasticity). This visibly
  hurts EWC and SI on cls (see the lr = 1e-3 rows).
- **Not comparable rows.** PNN rows use ORACLE task ids. Joint and frozen-kNN store all data. OGD stores a large
  gradient basis. Compare along the resources columns (stored samples, persistent MB, train GFLOP), not only by
  accuracy.
- **Single head.** Every method uses one head over all classes, so the class-incremental results are the hard,
  task-agnostic setting. Published GEM, GPM and OGD numbers are mostly task-incremental with multiple heads.
- **Not done.** No independent rerun yet. No task-free (blurred) streams. No held-out evaluation for cls. No PackNet.
  No fresh-learner baselines, so plasticity vs fresh is not reported. CBP was not tested at a replacement rate that
  matters at this run length.
- **Reproducibility.** Runs used 1 thread per process. Bit-identical reruns require the same thread count (kb
  C-RETG-9).
"""
