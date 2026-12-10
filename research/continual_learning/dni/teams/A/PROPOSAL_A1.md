# PROPOSAL A1 — CRG: conformal region-gated developmental growth (Family 1)

Team A, DNI wave 1, discovery mode. Code: `dni/teams/A/alab.py` (classes `CRG` = v0, `CRGD` = v1-v3), runner
`dni/teams/A/run.py`. Results: §7 and `dni/lab/LOG.jsonl` (team A).

## 0. Errata after the independent critique (dni/teams/K/A/CRITIQUE.md; registry: H-A1 refuted as an architecture line)

- **E1. α accounting was wrong.**
  - The "summable" schedule never took effect: α_k < 1/(m_k+1) at every birth (m_k = 50 held-out points per old
    task).
  - So `conformal_upper` fell back to the maximum held-out score, which certifies 1/(m_k+1) per birth, not α_k.
  - The union bound actually delivered is ≈ 0.020 on mix-50 and perm-100, not 0.01.
  - The measured forgetting numbers stand (0.002 / 0.025). The statements "Σα ≤ 0.01" and "K2 passed at 0.01" do
    not.
  - Code now records `alpha_eff` per gate (`alab.effective_alpha`) and reports its sum.
- **E2. Dominated by a simpler label-free baseline.** The critic's NC-route is one mean image per task as a
  nearest-centroid router, plus one fresh column per task.
  - mix-50: **0.759 vs CRG-D v2's 0.675** (rotations 0.653 vs 0.486), with 1/25 of the state.
  - perm-100: it routes 99.99 % of inputs correctly. On separable streams the conformal certificate is idle: every
    τ is a negative logit.
- **E3. Prior art I failed to cite.** The mechanism (OOD-gated per-task experts with label-free routing) is:
  - Expert Gate (arXiv:1611.06194);
  - CN-DPM (arXiv:2001.00689);
  - task-id prediction ≡ OOD detection (Kim et al., arXiv:2211.02633);
  - buffer-based task-id prediction (TPL, arXiv:2309.15048);
  - single-image task inference on PermutedMNIST (SupSup, arXiv:2006.14769).

  The only delta is the split-conformal, exactly-zero gate with its averaged-forgetting bound.
- **E4. K1 (integrity) is an implementation test of Prop. 1, not a kill test.** "0.0 in all runs" was also
  contradicted by the hybrid (0.999 on uncertified trunk-served inputs).
- **E5. "The price is exactly the information bound" is overstated.**
  - Prop. 3 is an inequality, and no TV was estimated.
  - The label-free centroid router recovers rotations to 0.653.
  - So the rotation lockout came from the max-score threshold plus a weak discriminator, not from information.
- **E6. Tuning asymmetry.** CRG-D's settings were chosen on mix-50 seed 0, the stream reported; replay ran at
  defaults.
- **E7. Overlapping streams.** perm-100 seed 0's first 50 tasks equal perm-50 seed 0. PNN's parameter count is
  16.7M, not 12.6M.

## 1. Idea in one paragraph

The network grows by adding **columns** (small sub-networks) that may **read** every older column's features but never
**write** to them. Each new column enters the output through a **gate** g(x) that is *exactly zero* on a protected
input region R of the old tasks. R is not a set of stored samples: it is a region of input space. A split-conformal
calibration on held-out old inputs makes R cover unseen old-task inputs with probability ≥ 1 − α. On R the old
function is reproduced **bitwise**, however long the new column trains.

This is the "protected residual pathway" of DIRECTIVE Part 7 §7, f_new = f_old + g(x)·h(x), with an invariant
stronger than function-preserving initialisation. It holds for the whole training of the new column, and its
coverage of unseen old inputs is stated and measured.

The difficulty the brief names is confronted directly: R must be inferred from the input alone. §4 shows the price is
exactly the information bound of theory/ROUTING_IMPOSSIBILITY.

## 2. Mathematical formulation

**Columns.** Column k has a first layer and a head:
- h1_k(x) = relu(W1_k x + b1_k)
- z_k(x) = W3_k relu(W2_k h1_k(x) + Σ_{q∈P_k} U_kq h1_q(x) + b2_k) + b3_k

Here:
- P_k (|P_k| ≤ 3) are **parent** columns, the ones that currently serve most of the new task's inputs.
- U_kq is initialised to 0, so birth is function-preserving (GradMax / PNN style).
- The CNN version reads parents' first conv block through a zero-initialised 1×1 lateral convolution.

**Mixture output.** The model output is built recursively:
- p_0(x) = uniform
- p_k(x) = (1 − g_k(x))·p_{k−1}(x) + g_k(x)·softmax(z_k(x) + m_k)
- the prediction is argmax p_K(x)

m_k masks classes not yet seen (class-incremental). Equivalently f_k = f_{k−1} + g_k(x)·h_k(x) with
h_k = softmax(z_k) − p_{k−1}.

**Gate (v1-v2, discriminative conformal).** At the birth of column k (k ≥ 2):
- D_k is a small "new task vs old" discriminator. It is trained on the new task's training inputs against half of an
  episodic buffer of old inputs (`buf_tr`, 50 per old task).
- τ_k is the split-conformal threshold: the ⌈(m+1)(1−α_k)⌉-th smallest D_k score among the m held-out old buffer
  points (`buf_cal`, 50 per old task, never used to fit D_k). If (m+1)(1−α_k) > m, the maximum is used.
- The gate is g_k(x) = clip((D_k(x) − τ_k)/w, 0, 1), with w = 0.5 logits.
- The protected region is R_k = {x : D_k(x) ≤ τ_k}, and g_k ≡ 0 on R_k.
- The level schedule is α_k = α·6/(π²k²), so Σ_k α_k ≤ α ("summable", v2). v1 used a constant α_k = α.

**Gate (v0, one-class).** R_j = {x : s_j(x) ≤ 1}:
- s_j is the PPCA Mahalanobis distance to task j's inputs, divided by its conformal quantile on task j's held-out
  split.
- g_k(x) = clip((min_{j<k} s_j(x) − 1)/w, 0, 1).
- This needs no episodic memory, only (k+1)·d floats per task.

**Growth rule.** A column is kept only if it raises the held-out (calibration-split) accuracy of the new task by
≥ 0.01. This is the usefulness criterion missing in VCEN (F-R-3). The task's buffer slice is stored either way.

**v3: certified takeover (H-A3).** This is the only mechanism that lets the model *improve* an old capability.
- Candidate B is a function-preserving copy (Net2Net) of the dominant parent q*, with the same parents.
- B is fine-tuned on the new task plus replay of the old buffer-train points in q*'s territory.
- The territory is W_q*(x), the mixture weight q* has in p_{k−1}.
- B's gate is g_B(x) = max(clip((D_k − τ_k)/w, 0, 1), W_q*(x)).
- B is promoted only if both of these hold:
  - on **held-out** old buffer points that q* mainly serves, B is no worse than the current model;
  - on the held-out data overall (old buffer and the new task's calibration split), B is no worse than the isolated
    column.
- Otherwise the isolated column is kept.

## 3. Protected unit, dependency closure, what can and cannot change

| item | v0 / v1 / v2 | v3 takeover |
|---|---|---|
| protected unit | the predictive function p_j restricted to R_j^old := ∩_{k>j} R_k (v1-v2) or R_j (v0): an **input region**, not a sample set | p_j on the part of R_j^old outside every promoted takeover territory; inside, only a held-out statistical certificate |
| dependency closure (immutable after birth) | columns ≤ j and their parameters; the first layers of their parents; D_{≤j}, τ_{≤j}, w; the masks m_{≤j}; the uniform base p_0; the order of the mixture arithmetic | same; a takeover column is itself immutable after promotion |
| what can change | new columns, new discriminators, new thresholds; the buffer is appended, never edited | plus: a promoted copy replaces its parent's *access* on the parent's territory (the parent's parameters are still unchanged) |
| what cannot change | anything in the closure. No gradient ever reaches it (requires_grad False; parents are read under no_grad) | same |
| guarantee granularity | **region**: bitwise equality of outputs for every x in the region; **coverage**: probability ≥ 1−α that an unseen old input falls in the region | as left outside territories; inside, a held-out binomial accuracy comparison |
| exact or approximate | exact on the region (measured: max \|Δp\| = 0.0 in every run); coverage holds in expectation over calibration draws under exchangeability | approximate inside territories |
| can it still learn new knowledge | yes, wherever the gate opens: off the old region. Inside the old region it cannot (§4) | yes, also inside a territory, when certified |
| expansion required | one column + one discriminator per growth event (about 0.12M params on MNIST) and 100 buffer images per task | one column per event; old columns stay on disk |
| how the protected function stays accessible | through ordinary single-sample inference: the gates are input functions. No task id, no batch statistics | same |

## 4. Theory (what the construction does and does not buy)

**Proposition 1 (bitwise region invariance).** If g_k(x) = 0 then p_k(x) = p_{k−1}(x), bitwise in IEEE arithmetic,
because (1 − 0)·a + 0·b = a for finite b. Consequently, for every x ∈ ∩_{k>j} R_k, p_K(x) = p_j(x).
*Proof.* Induction over k, using an unchanged closure. ∎
Test: in every run, `integrity_max_abs_dprob_in_region = 0.0` over all old validation inputs in the region.

**Proposition 2 (retention on unseen inputs).** Assume that, at each birth k, the held-out buffer points of the old
tasks are exchangeable with fresh draws from the uniform mixture D̄_{<k} of the old tasks' input laws, and that D_k
and τ_k do not depend on those points except through τ_k. Then split conformal gives
E[P_{x∼D̄_{<k}}(D_k(x) > τ_k)] ≤ α_k.

Averaging over the old tasks present at each birth:

 (1/J)·Σ_j [err_j(p_K) − err_j(p_j)] ≤ (1/J)·Σ_j P_{D_j}(∃k > j : g_k(x) > 0) ≤ Σ_k (k−1)/J · α_k ≤ α·(π²/6)·6/π² = α

for the summable schedule, in expectation over calibration draws.

The averaging over a task's own buffer needs care: the pool weights old tasks equally, so the bound is on the
**average** of old tasks. A per-task bound needs per-task calibration with ≥ 1/α_k points.

With a constant α_k = α (v1) the bound grows linearly with the number of later growths. This is the leak we measured:
- v1 average forgetting 0.017;
- v2 0.002.

**Proposition 3 (the price is the information bound).** For any measurable region R with P_old(R) ≥ 1 − α,

 P_new(R) ≥ 1 − α − TV(D_old, D_new).

*Proof.* P_old(R) − P_new(R) ≤ TV. ∎

So the fraction of a new task's inputs that the certified gate *must* leave to the old function is at least
1 − α − TV. The new task's accuracy is therefore at most P_new(g = 1) + P_new(g < 1)·acc_old-on-those.

When TV ≈ 1 (pixel permutations) this costs nothing. When TV is small (rotated digits, new classes of natural
images), the new task is locked out of the old region. It loses accuracy exactly where the old function is wrong on
it.

This is ROUTING_IMPOSSIBILITY Thm Q4 specialised to a certified gate. **It holds for every architecture that
guarantees region retention without a task label, not just ours.**

The only escapes are:
- (a) regimes that agree on overlapping inputs (Δ = 0), so the old function is already right there;
- (b) relaxing exactness to a statistical certificate on held-out old evidence (v3);
- (c) more information at test time (history / context, Thm Q3).

## 5. Implementation strategy (as built)

- `alab.py`:
  - `MLPColumn` / `CNNColumn`: columns with zero-initialised laterals.
  - `Region`: PPCA + conformal (v0).
  - `Disc` and `conformal_upper`.
  - `CRGD.learn_task` performs, in order: parents by mixture weight; discriminator + τ; column training through the
    fixed gate (the old mixture is precomputed under no_grad); the usefulness test; buffer append; optional takeover.
- `run.py` measures, per run:
  - the accuracy matrix (acquisition every task, full rows every 10 tasks);
  - the integrity check;
  - the protected fraction of every old task's validation inputs;
  - active params (newest-first gate evaluation + the columns with non-zero weight + their parents' first layers);
  - the scorecard.
- Single-sample inference throughout. There are no BatchNorm layers, so nothing depends on batch composition.

## 6. Anticipated failure modes (✓ = observed in §7)

1. ✓ **One-class regions do not exclude new regimes** (v0).
   - PPCA / feature-Mahalanobis regions at 99 % coverage contain 64-96 % of a 45-90°-rotated task's inputs.
   - The old column is only 16-27 % accurate there.
   - Result: rotation acquisition 0.30 vs fresh 0.87 (run 90c335ec3345, diag/region_sep.py).
2. ✓ **Compatible-but-distinguishable regimes are locked out** (v2 rotations: acquisition 0.49).
   - Isolation also forbids backward transfer: v1 / v2 final = acquisition on rotations.
3. ✓ **Union-bound leakage under a constant α** (v1 forgetting 0.017, worst 0.07). Fixed by the summable schedule
   (v2: 0.002 / 0.025).
4. ✓ **Active compute grows.**
   - Every input evaluates gates newest-first until one is fully open.
   - Mixed weights activate several columns.
   - Measured active 1.2-1.8M of 6.7-8.4M total params on MNIST, against 0.09M for the replay MLP.
5. **Episodic memory is required** for the discriminative gate (100 images per task), so the fair competitor is
   replay at equal bytes, not fine-tuning.
6. **Mixture vs per-task coverage**: the bound covers the average old task. One task can lose more: the worst-task
   protected fraction is 0.915 in v2.
7. ✓ (§7.3) **Class-incremental natural images**: new-class vs old-class discrimination from a small buffer cannot
   reach the conformal threshold, so the gate never opens and acquisition collapses.
8. **Covariate shift of old tasks** breaks exchangeability. The coverage guarantee then fails silently; it needs a
   drift test on the buffer.
9. ✓ (v3) **Statistical takeover leaks**: worst-task forgetting 0.175 when a copy is promoted on 50 held-out points.

## 7. Discovery results (validation data only, seed 0, 1,000 training images per task, 10 epochs; run ids in LOG.jsonl)

### 7.1 mnist_shift, 50 tasks, kind = mix (25 permutations, 25 rotations), class labels shared (domain-incremental)

| arm | final avg | perm final | rot final | avg / worst forgetting | acquisition / plasticity | total / active params | non-param state | run |
|---|---|---|---|---|---|---|---|---|
| fine-tune (MLP 100) | 0.428 | 0.392 | 0.463 | 0.454 / 0.74 | 0.872 / 1.00 | 90k / 90k | 0 | bbdcdea43330 |
| replay, 5,000 imgs (= CRG-D bytes) | **0.790** | 0.778 | **0.802** | 0.077 / 0.21 | 0.862 / 0.99 | 90k / 90k | 3.9 MB | 35003f25af14 |
| **static MLP w = 2466 (= CRG-D params) + replay 5,000** | **0.866** | 0.850 | **0.881** | 0.046 / 0.17 | 0.906 / 1.04 | 8.0M / 8.0M | 3.9 MB | 7633543ffa61 |
| 5-NN over the same 5,000 | 0.657 | 0.622 | 0.692 | 0.089 / 0.28 | 0.743 | 0 | 3.9 MB | 4ec633252892 |
| PNN, all laterals, **ORACLE task id** | 0.876 | 0.875 | 0.876 | 0 / 0 | 0.876 / 1.005 | 12.6M (laterals) | 0 | 52fecaa3bc9e |
| fresh column per task, **ORACLE** | 0.871 | 0.876 | 0.867 | 0 / 0 | 1.00 | 4.5M / 90k | 0 | 966d35bbf9d7 |
| CRG v0 one-class PPCA k = 50 | 0.568 | 0.840 | 0.296 | 0.001 / 0.015 | 0.569 / 0.65 | 3.9M / 0.53M | 8.0 MB | 90c335ec3345 |
| CRG-D v1, constant α = 0.01 | 0.732 | 0.838 | 0.627 | 0.017 / 0.070 | 0.748 / 0.86 | 8.0M / 1.8M | 3.9 MB | c2875b1b8c12 |
| **CRG-D v2, summable α (Σ ≤ 0.01)** | 0.675 | **0.863** | 0.486 | **0.002 / 0.025** | 0.676 / 0.77 (perm 0.99) | 6.7M / 1.7M | 3.9 MB | df01f60ee9a3 |
| CRG-D v3 = v2 + certified takeover | 0.771 | 0.855 | 0.686 (BWT +0.05) | 0.017 / 0.175 | 0.747 / 0.86 | 7.9M / 1.2M | 3.9 MB | 0364e694484f |

Every CRG run: integrity max |Δp| on protected inputs = 0.0 (bitwise).

### 7.2 mnist_shift, 50 tasks, permutations only

| arm | final avg | avg / worst forgetting | plasticity | params | run |
|---|---|---|---|---|---|
| fine-tune | 0.369 | 0.509 / 0.78 | 0.99 | 90k | f5c21adb0720 |
| replay 5,000 (equal bytes) | 0.758 | 0.104 / 0.21 | 0.98 | 90k | 6d514110bc73 |
| fresh, ORACLE | 0.875 | 0 | 1.00 | 4.5M | 7a6c6cdd32d2 |
| CRG-D v1 (constant α) | **0.834** | 0.027 / 0.065 | 0.98 | 8.4M / 1.6M active | dd1828b7d1f0 |

### 7.3 Split CIFAR-100: 20 tasks × 5 classes, class-incremental, CNN columns (c = 16), 6 epochs, 2,250 training images per task

| arm | final avg | avg / worst forgetting | acquisition | params | state | run |
|---|---|---|---|---|---|---|
| fine-tune | 0.025 | 0.527 / 0.70 | 0.526 | 32k | 0 | 23fe5b597f62 |
| replay 2,000 (= CRG-D bytes) | **0.144** | 0.495 / 0.60 | 0.614 | 32k | 6.1 MB | 2559831ed34d |
| fresh column per task, task-IL **ORACLE** (5-way) | 0.587 | 0 | 0.587 | 0.65M | 0 | 8a45796aa91d |
| CRG-D v2, certified (Σα ≤ 0.01) | 0.040 | **0.001 / 0.012** | 0.042 | 0.43M / 0.23M | 6.1 MB | dcd38e9bdb02 |
| CRG-D, loosened (α = 0.2 per growth) | 0.091 | 0.207 / 0.53 | 0.288 | 1.3M / 0.32M | 6.1 MB | 2ef74b4cd00d |

**Kill test K6 failed.** The certified gate almost never opens on new classes of natural images, so the model keeps
everything and learns nothing.

Loosening the certificate buys some acquisition. It loses the guarantee (forgetting 0.21) and still stays below replay.

The ceiling diagnostic (`diag/cifar_gate_ceiling.py`, task 0 vs task 1) trains a new-vs-old discriminator:

| old images seen by the discriminator | AUC | new images certified at α = 0.01 | at α = 0.05 | at α = 0.2 |
|---|---|---|---|---|
| 50 (the CRG-D buffer) | 0.80 | 0.09 | 0.24 | 0.62 |
| all 1,800, small or larger CNN | 0.86-0.87 | 0.17-0.29 | 0.48 | 0.69-0.74 |

So the collapse is mostly *not* a memory artefact. From-scratch features leave old and new classes overlapping in
their tails. Prop. 3 then forces most new-class inputs to the old function at any useful certificate level.

A frozen pretrained encoder would change TV. That is a different regime: the encoder would be given, not developed.

### 7.4 Forward transfer through read-only laterals (H-A2): mix, 30 tasks, **200** training images per task, 30 epochs

| arm | acquisition | FWT vs fresh (mean; tasks ≥ 10) | share of tasks above fresh | final | forgetting | run |
|---|---|---|---|---|---|---|
| fresh, ORACLE | 0.794 | 0 | — | 0.794 | 0 | 614171c8f23e (fresh) |
| PNN, all laterals, ORACLE | 0.804 | +0.010; +0.014 | 0.63 | 0.804 | 0 | f2ddc8a1f652 (pnn) |
| replay 1,200 (equal bytes) | 0.776 | −0.018 | 0.30 | 0.687 | 0.095 | ecb1d9039c49 |
| CRG-D v2, 3 lateral parents | 0.553 | −0.241; −0.284 | 0.13 | 0.552 | 0.001 | d5cb0a2e5608 |
| CRG-D v2, no laterals | 0.562 | −0.232 | 0.17 | 0.561 | 0.001 | e499ef604ae1 |

**H-A2 refuted (discovery).** First-layer read-only laterals give no forward transfer inside CRG. Under oracle routing
they give only +0.01.

CRG's acquisition deficit here is the gate (rotations) plus the 20 % calibration hold-out. The laterals play no part
in it. The run ids in parentheses are the run.py records of those arms.

### 7.5 Permutations only, 100 tasks (capacity binds): equal ACTIVE parameters

| arm | final avg | avg / worst forgetting | acquisition | total / active params | state | run |
|---|---|---|---|---|---|---|
| replay, MLP 90k, 10,000 images | 0.691 | 0.151 / 0.28 | 0.840 | 0.09M | 7.9 MB | 9d5ad93d02cc |
| replay, MLP width 1000 (1.8M), 10,000 images | 0.809 | 0.084 / 0.26 | 0.892 | 1.8M / 1.8M | 7.9 MB | 2f23ce3125db |
| fresh, ORACLE | 0.875 | 0 | 0.875 | 9.0M / 0.09M | 0 | 5cdf3c0662da |
| replay, MLP width 1450 (3.3M ≥ CRG-D measured active 2.9M), 10,000 images | 0.811 | 0.088 / 0.20 | 0.897 | 3.3M / 3.3M | 7.9 MB | 962755a222d2 |
| **CRG-D v2 (certified)** | **0.861** | **0.002 / 0.025** | 0.863 (plasticity 0.986) | 16.9M / 2.9M | 7.9 MB | 32c3f281a897 |
| seed 1: CRG-D v2 / dense w = 1000 + replay | **0.862** / 0.807 | 0.001 / 0.085 | 0.863 / 0.891 | 16.9M / 2.9M ; 1.8M | 7.9 MB | 7872de8de67d / 5534d5e35554 |

Integrity is bitwise (0.0). The protected fraction of old validation inputs is 0.992 on average (minimum 0.955).

A dense network with equal *total* parameters (16.9M, width ≈ 3,700) was not run: it would take about 90 CPU-min. On
the 50-task mix, the equal-total-params dense model tied CRG-D on the permutation half (§7.1).

### 7.6 Hybrid: plastic replay trunk (width 1000) under certified columns (H-A4), mix 50 tasks

| arm | final | perm | rot | avg / worst forgetting | columns grown | total / active | run |
|---|---|---|---|---|---|---|---|
| hybrid: trunk w = 1000 with replay of the 5,000 buffer + certified columns | 0.840 | 0.827 | 0.854 | 0.055 / 0.23 | 2 of 50 | 2.1M / 1.9M | a15f2b9f5e0e |
| (ref) dense w = 2466 + replay 5,000 | 0.866 | 0.850 | 0.881 | 0.046 / 0.17 | — | 8.0M | 7633543ffa61 |

The hybrid degenerates to replay. The growth rule ("keep a column if it raises the new task's held-out accuracy by
≥ 0.01") almost never fires: the plastic trunk always fits the *current* task. The interference arrives later (trunk
forgetting 0.055).

**Lesson:** a growth trigger based on immediate gain is myopic. Growth for retention must be triggered by measured
*future* interference or saturation. Examples: the trunk's held-out buffer accuracy falling, or a NORTH*-style
effective-rank / residual-gradient saturation (SYNTHESIS §3d).

The integrity check correctly reports 0.999 here. Trunk-served inputs are not certified, and the check is computed on
all inputs with closed later gates.

## 8. Decisive tests that could kill it, and their status

| kill test | criterion | status |
|---|---|---|
| K1 integrity | any protected input whose output changes after later training | **passed**: 0.0 in all runs |
| K2 retention bound | average forgetting on *unseen* old inputs > α + sampling error | **passed** for v2 (0.002 ≤ 0.01); v1's constant α violated the intended 0.01, as the union bound predicts |
| K3 plasticity on separable regimes | perm acquisition < 0.9 × fresh | **passed** (0.99) |
| K4 beats replay at equal memory on the mixed stream | final avg > ER(5,000) | **failed**: v2 0.675 and v3 0.771 vs 0.790. It wins only on permutations (0.863 vs 0.778) |
| K5 beats an equally large static network with replay | final avg > ER-large | **failed on the mix** (0.675 vs 0.866); on the permutation half a tie (0.863 vs 0.850) at 1/5 the active params and 1/20 the forgetting |
| K6 class-IL natural images | acquisition ≥ 0.5 × fresh with forgetting ≤ 0.05 | **failed** (§7.3): certified acquisition 0.042; loosened 0.288 with forgetting 0.21; replay wins (0.144 final vs 0.040 / 0.091) |
| K8 capacity-binding separable stream at equal active compute | final > dense + replay at the same active params | **passed** (§7.5): 0.861 vs 0.809 (1.8M) and 0.811 (3.3M ≥ CRG active); seed 1 0.862 vs 0.807; equal TOTAL params (16.9M) not run |
| K7 forward transfer from laterals | acquisition > fresh in the low-data regime | **failed** (§7.4): laterals add nothing inside CRG (0.553 vs 0.562 without); PNN with an ORACLE label only +0.010 over fresh |

## 9a. Wave 1b outcome (after the critique): both growth triggers refuted on the 100-task mix

Two triggers were tested on the 100-task mix, seed 0, each with a pre-registered card. The mandatory arms were:

| arm | final | run |
|---|---|---|
| dense + equal-byte replay, 1.8M | 0.856 | 8fc485452cd9 |
| NC-route | 0.773 | cfeeda65db5a |

Results:
- **ITG** (interference trigger): 0.746 (fa5783412c41). It isolated rotations, the wrong regime.
- **STG** (separability trigger): 0.816 (597d19959eec). The split was right, but older permutation columns captured
  0.29 of the trunk-served inputs.

Structural lesson: a chain of gates, each certified only against the *past*, is not future-proof. Label-free routing
must compare against all regimes at test time, and then the "exactly zero on old regions" certificate is gone.

H-F1's equal-total control (perm-100, seed 0) is a dense 16.9M model + equal-byte replay (run f5160f9b9726):

| arm | final |
|---|---|
| dense 16.9M + replay | 0.824 |
| CRG-D | 0.861 |
| NC-route | 0.865 |

Isolated experts beat dense + replay at equal total parameters on the separable stream. The certificate adds nothing
there: the critic's NC-route matches CRG-D.

## 9. What to do next (if CRG survives)

Verdict on this evidence:
- CRG survives as a **retention and sparse-capacity mechanism for separable regimes**. There it gives certified
  retention, plasticity of 0.99, and accuracy above dense + replay at equal active parameters (0.861 vs 0.809).
- It does **not** survive as a general continual learner. On overlapping regimes (rotations, CIFAR class-IL) the
  price of Prop. 3 is paid in full, and replay with width wins.

Next steps, in order of decisiveness:

1. **Interference-triggered growth on a plastic trunk (H-A4, v2 of the hybrid).**
   - A dense trunk with replay serves compatible regimes.
   - A certified column is born for a set of tasks only when the trunk's *held-out buffer accuracy* on them drops by
     more than δ, i.e. measured interference rather than immediate gain.
   - The column takes those tasks' regions.
   - Test: 100-task mix (50 perm + 50 rot) vs dense + replay at equal total and equal active params.
   - Prediction if it works: rotations at dense + replay level, permutations at CRG level, overall above both.
2. **H-A3, certified takeover done properly.** v3's copy-and-certify rule is the only mechanism here that delivers both
   region-exact retention and backward transfer (rotation final 0.686 > acquisition 0.634). It fails on 50 held-out
   points per task. It needs:
   - a per-territory sequential test with a stated error probability;
   - a larger held-out pool;
   - an acceptance rule that bounds the promoted territory's loss.
3. **Boundary-free growth** via a NORTH* / GradMax trigger on the residual gradient of incoming data restricted to
   free directions (SYNTHESIS §3d).
4. **Context-window gates** (ROUTING_IMPOSSIBILITY Thm Q3), for deployments with temporal coherence. They must be
   reported separately from single-sample results.
5. **Gate cost.** Active parameters grow linearly with the number of growths: all newer gates are evaluated. Fix this
   with a hierarchical (tree) gate whose internal nodes are themselves conformal tests, giving O(log K) per input.
