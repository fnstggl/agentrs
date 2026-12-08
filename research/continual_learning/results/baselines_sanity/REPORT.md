# Neural baselines: implementation and first sanity comparison (IMPL-N)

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

## 6. Results (generated tables)
<!-- generated by run_sanity.py report -->

### gaussian_class_incremental(n_tasks=20) — accuracy, single head over 40 classes

mean ± 95% CI half-width over seeds [0, 1, 2] (t-interval, clr.metrics.mean_ci). Final = mean over all 20 tasks after the last task; min = worst task; forgetting = max-previous − final (mean / max over tasks 0..T-2); learn = just-trained score (plasticity); gap = Joint − final (mean).

| learner | final | min task | learn (all) | learn first/last 20% | BWT | forget mean | forget max | gap to joint | stored samples | persist. MB | params total/active | train GFLOP | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| joint | 0.969 ± 0.012 | 0.913 ± 0.014 | 0.995 ± 0.006 | 0.99 ± 0.03 / 1.00 ± 0.01 | -0.026 ± 0.010 | 0.030 ± 0.013 | 0.080 ± 0.043 | 0.000 ± 0.000 | 1200 | 0.47 | 25896/25896 | 10.60 | 31 |
| analytic-rf1024 | 0.990 ± 0.005 | 0.967 ± 0.014 | 0.995 ± 0.005 | 1.00 ± 0.00 / 0.99 ± 0.02 | -0.005 ± 0.007 | 0.007 ± 0.005 | 0.033 ± 0.014 | -0.021 ± 0.009 | 0 | 8.73 | 73768/73768 | 13.49 | 38 |
| frozen-knn | 0.976 ± 0.013 | 0.910 ± 0.043 | 0.983 ± 0.018 | 1.00 ± 0.00 / 0.99 ± 0.03 | -0.008 ± 0.005 | 0.008 ± 0.004 | 0.030 ± 0.025 | -0.007 ± 0.025 | 1200 | 0.27 | 25896/25896 | 0.00 | 8 |
| replay | 0.646 ± 0.065 | 0.203 ± 0.323 | 0.829 ± 0.136 | 0.98 ± 0.02 / 0.59 ± 0.35 | -0.193 ± 0.081 | 0.216 ± 0.023 | 0.520 ± 0.114 | 0.323 ± 0.056 | 200 | 0.34 | 25896/25896 | 1.84 | 4 |
| mir | 0.629 ± 0.186 | 0.220 ± 0.460 | 0.858 ± 0.061 | 0.99 ± 0.01 / 0.64 ± 0.10 | -0.242 ± 0.229 | 0.280 ± 0.216 | 0.617 ± 0.117 | 0.340 ± 0.176 | 200 | 0.34 | 25896/25896 | 4.49 | 7 |
| derpp | 0.464 ± 0.286 | 0.127 ± 0.123 | 0.981 ± 0.019 | 1.00 ± 0.01 / 0.98 ± 0.05 | -0.544 ± 0.320 | 0.544 ± 0.320 | 0.860 ± 0.131 | 0.505 ± 0.293 | 200 | 0.37 | 25896/25896 | 2.76 | 6 |
| clear-sup | 0.549 ± 0.241 | 0.237 ± 0.208 | 0.948 ± 0.075 | 0.99 ± 0.00 / 0.87 ± 0.32 | -0.420 ± 0.324 | 0.421 ± 0.320 | 0.720 ± 0.286 | 0.420 ± 0.241 | 200 | 0.37 | 25896/25896 | 1.84 | 5 |
| gem | 0.632 ± 0.155 | 0.360 ± 0.151 | 0.881 ± 0.067 | 0.99 ± 0.01 / 0.70 ± 0.14 | -0.262 ± 0.103 | 0.302 ± 0.172 | 0.540 ± 0.114 | 0.337 ± 0.151 | 200 | 0.34 | 25896/25896 | 6.76 | 20 |
| agem | 0.232 ± 0.125 | 0.013 ± 0.057 | 0.792 ± 0.169 | 0.99 ± 0.02 / 0.56 ± 0.49 | -0.589 ± 0.293 | 0.618 ± 0.238 | 0.867 ± 0.231 | 0.737 ± 0.118 | 200 | 0.34 | 25896/25896 | 6.76 | 7 |
| ewc | 0.148 ± 0.051 | 0.000 ± 0.000 | 0.803 ± 0.198 | 0.98 ± 0.02 / 0.61 ± 0.51 | -0.690 ± 0.155 | 0.706 ± 0.111 | 0.993 ± 0.014 | 0.821 ± 0.047 | 0 | 0.52 | 25896/25896 | 8.29 | 78 |
| si | 0.132 ± 0.090 | 0.000 ± 0.000 | 0.722 ± 0.233 | 0.98 ± 0.02 / 0.39 ± 0.39 | -0.621 ± 0.160 | 0.662 ± 0.112 | 0.993 ± 0.014 | 0.837 ± 0.096 | 0 | 0.62 | 25896/25896 | 0.92 | 4 |
| ewc[lr=1e-3] | 0.284 ± 0.125 | 0.023 ± 0.057 | 0.802 ± 0.081 | 0.94 ± 0.02 / 0.67 ± 0.23 | -0.545 ± 0.101 | 0.556 ± 0.097 | 0.910 ± 0.114 | 0.685 ± 0.135 | 0 | 0.52 | 25896/25896 | 8.29 | 82 |
| si[lr=1e-3] | 0.334 ± 0.136 | 0.083 ± 0.152 | 0.729 ± 0.116 | 0.94 ± 0.02 / 0.50 ± 0.25 | -0.416 ± 0.075 | 0.454 ± 0.066 | 0.743 ± 0.052 | 0.635 ± 0.148 | 0 | 0.62 | 25896/25896 | 0.92 | 4 |
| ogd-grad | 0.082 ± 0.064 | 0.000 ± 0.000 | 0.433 ± 0.051 | 0.98 ± 0.02 / 0.01 ± 0.04 | -0.370 ± 0.061 | 0.786 ± 0.090 | 1.000 ± 0.000 | 0.887 ± 0.074 | 0 | 41.74 | 25896/25896 | 28.65 | 32 |
| ogd-disp | 0.139 ± 0.298 | 0.000 ± 0.000 | 0.749 ± 0.083 | 0.96 ± 0.04 / 0.49 ± 0.34 | -0.642 ± 0.314 | 0.655 ± 0.323 | 0.990 ± 0.025 | 0.830 ± 0.298 | 0 | 41.68 | 25896/25896 | 28.65 | 30 |
| ogd-both | 0.044 ± 0.010 | 0.000 ± 0.000 | 0.921 ± 0.031 | 0.99 ± 0.01 / 0.86 ± 0.11 | -0.924 ± 0.026 | 0.924 ± 0.026 | 1.000 ± 0.000 | 0.925 ± 0.022 | 0 | 41.74 | 25896/25896 | 36.53 | 36 |
| gpm-grad | 0.275 ± 0.006 | 0.003 ± 0.014 | 0.109 ± 0.019 | 0.45 ± 0.10 / 0.02 ± 0.01 | 0.174 ± 0.016 | 0.011 ± 0.022 | 0.067 ± 0.063 | 0.694 ± 0.009 | 0 | 0.42 | 25896/25896 | 6.98 | 5 |
| gpm-disp | 0.055 ± 0.008 | 0.000 ± 0.000 | 0.051 ± 0.003 | 0.26 ± 0.02 / 0.00 ± 0.00 | 0.003 ± 0.007 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.914 ± 0.005 | 0 | 0.41 | 25896/25896 | 6.91 | 5 |
| gpm-both | 0.218 ± 0.016 | 0.000 ± 0.000 | 0.166 ± 0.018 | 0.57 ± 0.18 / 0.06 ± 0.10 | 0.055 ± 0.016 | 0.002 ± 0.011 | 0.050 ± 0.043 | 0.751 ± 0.006 | 0 | 0.42 | 25896/25896 | 10.01 | 6 |
| experts | 0.714 ± 0.052 | 0.517 ± 0.125 | 0.814 ± 0.033 | 0.96 ± 0.02 / 0.71 ± 0.20 | -0.105 ± 0.027 | 0.105 ± 0.027 | 0.307 ± 0.063 | 0.255 ± 0.047 | 0 | 2.29 | 517920/27176 | 0.92 | 11 |
| cbp | 0.112 ± 0.110 | 0.000 ± 0.000 | 0.775 ± 0.136 | 0.98 ± 0.02 / 0.57 ± 0.14 | -0.698 ± 0.042 | 0.733 ± 0.044 | 1.000 ± 0.000 | 0.857 ± 0.121 | 0 | 0.42 | 25896/25896 | 0.92 | 5 |
| redo | 0.050 ± 0.025 | 0.000 ± 0.000 | 0.627 ± 0.094 | 0.98 ± 0.02 / 0.22 ± 0.39 | -0.608 ± 0.106 | 0.706 ± 0.054 | 1.000 ± 0.000 | 0.919 ± 0.018 | 0 | 0.31 | 25896/25896 | 0.92 | 3 |
| snp-boundary | 0.039 ± 0.040 | 0.000 ± 0.000 | 0.904 ± 0.068 | 0.97 ± 0.06 / 0.91 ± 0.05 | -0.899 ± 0.071 | 0.914 ± 0.046 | 1.000 ± 0.000 | 0.930 ± 0.041 | 0 | 0.10 | 25896/25896 | 0.92 | 3 |
| finetune-adam | 0.105 ± 0.102 | 0.000 ± 0.000 | 0.704 ± 0.192 | 0.98 ± 0.02 / 0.32 ± 0.30 | -0.631 ± 0.099 | 0.677 ± 0.143 | 1.000 ± 0.000 | 0.864 ± 0.103 | 0 | 0.31 | 25896/25896 | 0.92 | 2 |
| finetune-adam+opt-reset | 0.078 ± 0.055 | 0.000 ± 0.000 | 0.887 ± 0.034 | 0.99 ± 0.02 / 0.80 ± 0.20 | -0.852 ± 0.077 | 0.852 ± 0.077 | 1.000 ± 0.000 | 0.891 ± 0.044 | 0 | 0.10 | 25896/25896 | 0.92 | 3 |
| finetune-sgd | 0.064 ± 0.002 | 0.000 ± 0.000 | 0.995 ± 0.004 | 1.00 ± 0.00 / 1.00 ± 0.01 | -0.980 ± 0.002 | 0.980 ± 0.002 | 1.000 ± 0.000 | 0.905 ± 0.014 | 0 | 0.10 | 25896/25896 | 0.92 | 2 |
| frozen-after-t0 | 0.050 ± 0.001 | 0.000 ± 0.000 | 0.050 ± 0.001 | 0.25 ± 0.00 / 0.00 ± 0.00 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.919 ± 0.011 | 0 | 0.31 | 25896/25896 | 0.05 | 1 |
| frozen-random | 0.020 ± 0.007 | 0.000 ± 0.000 | 0.020 ± 0.007 | 0.02 ± 0.04 / 0.02 ± 0.04 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.949 ± 0.017 | 0 | 0.10 | 25896/25896 | 0.00 | 0 |
| pnn[ORACLE] | 0.995 ± 0.003 | 0.967 ± 0.038 | 0.995 ± 0.003 | 0.99 ± 0.00 / 1.00 ± 0.01 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | -0.026 ± 0.013 | 0 | 6.85 | 1442080/1442080 | 19.22 | 30 |

#### Diagnostics (cls)

| learner | protected-subspace component of applied displacement, mean / max over steps after task 0 | saturation at end (per layer or global) | dormant frac (end, mean over layers) | eff. rank (end) | routing acc |
|---|---|---|---|---|---|
| joint | — | — | 0.007 ± 0.006 | 78.7 ± 1.4 | — |
| analytic-rf1024 | — | — | n/a | n/a | — |
| frozen-knn | — | — | 0.021 ± 0.020 | 82.8 ± 1.8 | — |
| replay | — | — | 0.098 ± 0.010 | 81.1 ± 4.4 | — |
| mir | — | — | 0.091 ± 0.015 | 80.5 ± 3.4 | — |
| derpp | — | — | 0.076 ± 0.031 | 84.4 ± 3.2 | — |
| clear-sup | — | — | 0.076 ± 0.011 | 84.3 ± 0.7 | — |
| gem | — | — | 0.085 ± 0.050 | 79.9 ± 2.1 | — |
| agem | — | — | 0.164 ± 0.039 | 71.3 ± 8.2 | — |
| ewc | — | — | 0.243 ± 0.031 | 64.8 ± 6.4 | — |
| si | — | — | 0.234 ± 0.035 | 65.9 ± 6.4 | — |
| ewc[lr=1e-3] | — | — | 0.065 ± 0.028 | 82.4 ± 0.9 | — |
| si[lr=1e-3] | — | — | 0.031 ± 0.026 | 87.2 ± 1.5 | — |
| ogd-grad | 0.2090 ± 0.0130 / max 3.38e-01 | 0.015 | 0.109 ± 0.059 | 57.3 ± 8.5 | — |
| ogd-disp | 0.0000 ± 0.0000 / max 2.07e-07 | 0.015 | 0.250 ± 0.147 | 63.7 ± 14.8 | — |
| ogd-both | 0.0000 ± 0.0000 / max 2.70e-07 | 0.015 | 0.214 ± 0.031 | 53.4 ± 4.3 | — |
| gpm-grad | 0.4139 ± 0.0126 / max 9.27e-01 | 1.00, 0.84, 0.72 | 0.069 ± 0.048 | 79.9 ± 4.2 | — |
| gpm-disp | 0.0000 ± 0.0000 / max 2.12e-06 | 1.00, 0.84, 0.65 | 0.087 ± 0.015 | 77.5 ± 2.6 | — |
| gpm-both | 0.0000 ± 0.0000 / max 4.64e-07 | 1.00, 0.84, 0.75 | 0.062 ± 0.042 | 80.6 ± 3.5 | — |
| experts | — | — | 0.142 ± 0.006 | 71.2 ± 0.5 | 0.715 ± 0.049 (min task 0.52) |
| cbp | — | — | 0.270 ± 0.044 | 63.7 ± 6.8 | — |
| redo | — | — | 0.065 ± 0.050 | 81.2 ± 6.9 | — |
| snp-boundary | — | — | 0.030 ± 0.037 | 44.7 ± 2.6 | — |
| finetune-adam | — | — | 0.277 ± 0.076 | 62.0 ± 10.2 | — |
| finetune-adam+opt-reset | — | — | 0.375 ± 0.051 | 54.9 ± 7.6 | — |
| finetune-sgd | — | — | 0.022 ± 0.011 | 84.6 ± 0.3 | — |
| frozen-after-t0 | — | — | 0.132 ± 0.015 | 71.6 ± 2.0 | — |
| frozen-random | — | — | 0.021 ± 0.020 | 82.8 ± 1.8 | — |
| pnn[ORACLE] | — | — | 0.208 ± 0.040 | 32.7 ± 1.6 | — |

### compositional_nonlinear(n_tasks=50) — R² (floored at -1), 20 held-out tasks

mean ± 95% CI half-width over seeds [0, 1, 2] (t-interval, clr.metrics.mean_ci). Final = mean over all 50 tasks after the last task; min = worst task; forgetting = max-previous − final (mean / max over tasks 0..T-2); learn = just-trained score (plasticity); gap = Joint − final (mean).

| learner | final | min task | learn (all) | learn first/last 20% | BWT | forget mean | forget max | gap to joint | held-out (unseen combos) | stored samples | persist. MB | params total/active | train GFLOP | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| joint | 0.782 ± 0.031 | 0.381 ± 0.417 | 0.759 ± 0.028 | 0.71 ± 0.09 / 0.81 ± 0.05 | 0.023 ± 0.052 | 0.040 ± 0.027 | 0.152 ± 0.163 | 0.000 ± 0.000 | 0.711 ± 0.047 | 3200 | 0.46 | 18946/18946 | 47.54 | 251 |
| analytic-rf1024 | 0.772 ± 0.023 | 0.294 ± 0.493 | 0.700 ± 0.026 | 0.74 ± 0.04 / 0.77 ± 0.06 | 0.074 ± 0.004 | 0.003 ± 0.003 | 0.046 ± 0.073 | 0.009 ± 0.053 | 0.723 ± 0.045 | 0 | 8.42 | 18434/18434 | 34.21 | 81 |
| frozen-knn | 0.295 ± 0.076 | -0.494 ± 0.947 | 0.305 ± 0.057 | 0.38 ± 0.12 / 0.31 ± 0.12 | -0.010 ± 0.022 | 0.051 ± 0.019 | 0.255 ± 0.123 | 0.487 ± 0.095 | -0.011 ± 0.294 | 3200 | 0.31 | 18946/18946 | 0.00 | 82 |
| replay | 0.760 ± 0.044 | 0.344 ± 0.277 | 0.752 ± 0.004 | 0.69 ± 0.05 / 0.81 ± 0.04 | 0.008 ± 0.041 | 0.040 ± 0.037 | 0.193 ± 0.122 | 0.022 ± 0.064 | 0.706 ± 0.062 | 500 | 0.27 | 18946/18946 | 3.59 | 14 |
| mir | 0.742 ± 0.073 | 0.261 ± 0.328 | 0.670 ± 0.055 | 0.51 ± 0.16 / 0.78 ± 0.07 | 0.073 ± 0.111 | 0.043 ± 0.070 | 0.231 ± 0.056 | 0.040 ± 0.083 | 0.707 ± 0.151 | 500 | 0.27 | 18946/18946 | 8.44 | 32 |
| derpp | 0.742 ± 0.066 | 0.311 ± 0.059 | 0.757 ± 0.021 | 0.69 ± 0.05 / 0.81 ± 0.04 | -0.015 ± 0.051 | 0.051 ± 0.051 | 0.197 ± 0.130 | 0.039 ± 0.085 | 0.660 ± 0.119 | 500 | 0.27 | 18946/18946 | 5.38 | 16 |
| gem | 0.745 ± 0.033 | 0.302 ± 0.414 | 0.693 ± 0.040 | 0.65 ± 0.06 / 0.78 ± 0.05 | 0.053 ± 0.009 | 0.028 ± 0.009 | 0.141 ± 0.020 | 0.036 ± 0.061 | 0.679 ± 0.090 | 500 | 0.26 | 18946/18946 | 29.27 | 124 |
| agem | 0.501 ± 0.212 | -0.476 ± 1.266 | 0.719 ± 0.040 | 0.66 ± 0.07 / 0.78 ± 0.03 | -0.222 ± 0.185 | 0.245 ± 0.192 | 0.923 ± 0.642 | 0.280 ± 0.243 | 0.423 ± 0.317 | 500 | 0.26 | 18946/18946 | 22.86 | 24 |
| ewc | 0.601 ± 0.099 | -0.200 ± 0.863 | 0.692 ± 0.018 | 0.66 ± 0.09 / 0.72 ± 0.06 | -0.093 ± 0.090 | 0.129 ± 0.085 | 0.610 ± 0.675 | 0.181 ± 0.070 | 0.496 ± 0.080 | 0 | 0.38 | 18946/18946 | 2.51 | 23 |
| si | 0.570 ± 0.056 | -0.213 ± 0.886 | 0.717 ± 0.032 | 0.64 ± 0.11 / 0.77 ± 0.03 | -0.150 ± 0.046 | 0.178 ± 0.035 | 0.729 ± 0.489 | 0.212 ± 0.038 | 0.448 ± 0.053 | 0 | 0.45 | 18946/18946 | 1.79 | 12 |
| ogd-grad | 0.482 ± 0.217 | -0.678 ± 1.220 | 0.594 ± 0.038 | 0.53 ± 0.07 / 0.67 ± 0.07 | -0.114 ± 0.249 | 0.176 ± 0.236 | 0.653 ± 0.570 | 0.300 ± 0.235 | 0.473 ± 0.119 | 0 | 151.80 | 18946/18946 | 385.49 | 157 |
| ogd-disp | 0.616 ± 0.067 | -0.083 ± 0.543 | 0.657 ± 0.033 | 0.61 ± 0.03 / 0.72 ± 0.02 | -0.042 ± 0.089 | 0.090 ± 0.072 | 0.358 ± 0.308 | 0.165 ± 0.035 | 0.556 ± 0.188 | 0 | 151.80 | 18946/18946 | 385.49 | 162 |
| ogd-both | 0.732 ± 0.038 | 0.172 ± 0.902 | 0.730 ± 0.015 | 0.68 ± 0.02 / 0.79 ± 0.02 | 0.002 ± 0.052 | 0.041 ± 0.035 | 0.233 ± 0.475 | 0.050 ± 0.016 | 0.700 ± 0.132 | 0 | 151.80 | 18946/18946 | 459.75 | 168 |
| gpm-grad | 0.229 ± 0.121 | -0.832 ± 0.721 | 0.377 ± 0.084 | 0.44 ± 0.13 / 0.40 ± 0.09 | -0.151 ± 0.178 | 0.221 ± 0.136 | 0.919 ± 1.272 | 0.553 ± 0.098 | 0.120 ± 0.133 | 0 | 0.33 | 18946/18946 | 12.45 | 14 |
| gpm-disp | 0.029 ± 0.449 | -0.840 ± 0.690 | 0.071 ± 0.394 | 0.12 ± 0.41 / 0.08 ± 0.45 | -0.043 ± 0.088 | 0.127 ± 0.083 | 0.645 ± 0.593 | 0.753 ± 0.478 | -0.040 ± 0.561 | 0 | 0.32 | 18946/18946 | 12.35 | 14 |
| gpm-both | 0.407 ± 0.060 | -0.749 ± 0.552 | 0.480 ± 0.133 | 0.45 ± 0.23 / 0.52 ± 0.12 | -0.075 ± 0.106 | 0.148 ± 0.049 | 0.491 ± 0.349 | 0.375 ± 0.070 | 0.269 ± 0.215 | 0 | 0.32 | 18946/18946 | 17.53 | 18 |
| experts | 0.686 ± 0.013 | 0.292 ± 0.278 | 0.686 ± 0.013 | 0.70 ± 0.02 / 0.70 ± 0.05 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.095 ± 0.028 | 0.052 ± 0.195 | 0 | 3.95 | 947300/20546 | 1.79 | 47 |
| cbp | 0.280 ± 0.415 | -1.000 ± 0.000 | 0.680 ± 0.036 | 0.62 ± 0.12 / 0.75 ± 0.00 | -0.409 ± 0.394 | 0.432 ± 0.411 | 1.450 ± 0.395 | 0.502 ± 0.427 | 0.226 ± 0.313 | 0 | 0.31 | 18946/18946 | 1.79 | 9 |
| redo | -0.457 ± 0.832 | -1.000 ± 0.000 | 0.683 ± 0.061 | 0.65 ± 0.06 / 0.71 ± 0.06 | -1.163 ± 0.791 | 1.174 ± 0.781 | 1.746 ± 0.215 | 1.238 ± 0.841 | -0.548 ± 0.896 | 0 | 0.23 | 18946/18946 | 1.79 | 8 |
| snp-boundary | -0.169 ± 0.046 | -0.699 ± 0.306 | 0.583 ± 0.037 | 0.60 ± 0.09 / 0.59 ± 0.09 | -0.753 ± 0.042 | 0.753 ± 0.042 | 1.206 ± 0.093 | 0.950 ± 0.034 | -0.265 ± 0.234 | 0 | 0.08 | 18946/18946 | 1.79 | 10 |
| finetune-adam | 0.366 ± 0.125 | -0.813 ± 0.804 | 0.678 ± 0.041 | 0.62 ± 0.12 / 0.75 ± 0.03 | -0.318 ± 0.096 | 0.343 ± 0.111 | 1.244 ± 0.246 | 0.415 ± 0.143 | 0.256 ± 0.243 | 0 | 0.23 | 18946/18946 | 1.79 | 10 |
| finetune-adam+opt-reset | -0.110 ± 0.644 | -1.000 ± 0.000 | 0.671 ± 0.046 | 0.71 ± 0.09 / 0.69 ± 0.10 | -0.797 ± 0.611 | 0.809 ± 0.604 | 1.670 ± 0.344 | 0.892 ± 0.659 | -0.181 ± 0.758 | 0 | 0.08 | 18946/18946 | 1.79 | 8 |
| finetune-sgd | 0.263 ± 0.416 | -1.000 ± 0.000 | 0.702 ± 0.007 | 0.68 ± 0.00 / 0.74 ± 0.07 | -0.448 ± 0.425 | 0.456 ± 0.415 | 1.462 ± 0.383 | 0.519 ± 0.424 | 0.178 ± 0.440 | 0 | 0.08 | 18946/18946 | 1.79 | 10 |
| frozen-after-t0 | -0.682 ± 0.333 | -1.000 ± 0.000 | -0.682 ± 0.333 | -0.59 ± 0.43 / -0.72 ± 0.33 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.463 ± 0.364 | -0.798 ± 0.459 | 0 | 0.23 | 18946/18946 | 0.04 | 4 |
| frozen-random | -0.698 ± 0.356 | -1.000 ± 0.000 | -0.698 ± 0.356 | -0.67 ± 0.33 / -0.70 ± 0.40 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.479 ± 0.335 | -0.691 ± 0.635 | 0 | 0.08 | 18946/18946 | 0.00 | 4 |
| pnn[ORACLE] | 0.388 ± 0.080 | -0.895 ± 0.453 | 0.388 ± 0.080 | 0.35 ± 0.13 / 0.39 ± 0.16 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.393 ± 0.060 | -0.727 ± 0.606 | 0 | 6.10 | 1416100/1416100 | 47.42 | 337 |

#### Diagnostics (comp)

| learner | protected-subspace component of applied displacement, mean / max over steps after task 0 | saturation at end (per layer or global) | dormant frac (end, mean over layers) | eff. rank (end) | routing acc |
|---|---|---|---|---|---|
| joint | — | — | 0.056 ± 0.053 | 80.5 ± 3.0 | — |
| analytic-rf1024 | — | — | n/a | n/a | — |
| frozen-knn | — | — | 0.023 ± 0.019 | 75.0 ± 2.8 | — |
| replay | — | — | 0.091 ± 0.015 | 78.1 ± 1.6 | — |
| mir | — | — | 0.099 ± 0.028 | 78.8 ± 2.5 | — |
| derpp | — | — | 0.113 ± 0.026 | 77.3 ± 2.2 | — |
| gem | — | — | 0.142 ± 0.085 | 75.7 ± 9.1 | — |
| agem | — | — | 0.150 ± 0.006 | 73.2 ± 1.8 | — |
| ewc | — | — | 0.079 ± 0.040 | 72.3 ± 0.8 | — |
| si | — | — | 0.122 ± 0.011 | 74.6 ± 2.0 | — |
| ogd-grad | 0.3055 ± 0.0157 / max 7.68e-01 | 0.106 | 0.117 ± 0.044 | 62.8 ± 3.8 | — |
| ogd-disp | 0.0000 ± 0.0000 / max 8.75e-07 | 0.106 | 0.174 ± 0.063 | 63.0 ± 2.1 | — |
| ogd-both | 0.0000 ± 0.0000 / max 3.86e-07 | 0.106 | 0.079 ± 0.037 | 74.1 ± 5.4 | — |
| gpm-grad | 0.2400 ± 0.0425 / max 8.94e-01 | 1.00, 0.69, 0.83 | 0.035 ± 0.054 | 79.0 ± 4.8 | — |
| gpm-disp | 0.0000 ± 0.0000 / max 2.21e-06 | 1.00, 0.69, 0.76 | 0.038 ± 0.039 | 76.7 ± 3.4 | — |
| gpm-both | 0.0000 ± 0.0000 / max 3.83e-07 | 1.00, 0.68, 0.81 | 0.034 ± 0.044 | 78.4 ± 4.1 | — |
| experts | — | — | 0.060 ± 0.055 | 74.3 ± 2.3 | 1.000 ± 0.000 (min task 1.00) |
| cbp | — | — | 0.163 ± 0.092 | 72.2 ± 6.2 | — |
| redo | — | — | 0.029 ± 0.011 | 75.9 ± 7.0 | — |
| snp-boundary | — | — | 0.167 ± 0.131 | 43.8 ± 6.0 | — |
| finetune-adam | — | — | 0.181 ± 0.034 | 70.8 ± 4.2 | — |
| finetune-adam+opt-reset | — | — | 0.292 ± 0.020 | 60.1 ± 3.4 | — |
| finetune-sgd | — | — | 0.042 ± 0.129 | 82.7 ± 12.4 | — |
| frozen-after-t0 | — | — | 0.051 ± 0.051 | 74.5 ± 5.9 | — |
| frozen-random | — | — | 0.023 ± 0.019 | 75.0 ± 2.8 | — |
| pnn[ORACLE] | — | — | 0.344 ± 0.039 | 15.6 ± 1.0 | — |

Hyper-parameters chosen on dev seed 100 (hp_choice.json): {"cls": {"lr": 0.003, "sgd_lr": 0.05, "ewc_lam": 10.0, "si_c": 0.01}, "comp": {"lr": 0.003, "sgd_lr": 0.05, "ewc_lam": 10.0, "si_c": 0.1}}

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

