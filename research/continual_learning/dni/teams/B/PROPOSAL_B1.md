# PROPOSAL B1 — LCO: a learned consolidation operator (DIRECTIVE Part 7 §13, Family 4)

Team B, 2026-12-10. Status: discovery prototype, tested once (`RESULTS.md`). This proposal is written so that the
prototype can be killed cleanly. §7 gives the outcome and what it implies for B2.

## 1. Idea in one paragraph

**The idea.** Hand-designed consolidation rules are fixed functions of a few per-parameter statistics: the anchor θ*
(the weights at the last consolidation) and an importance estimate Ω.
- EWC: g + λ Ω (θ − θ*).
- SI: the same form, with a path-integral Ω.
- PackNet-like gating: freeze weights with large Ω.

LCO replaces the fixed function with a small learned one, shared by every parameter. It is meta-trained across many
streams to maximise *anytime average accuracy*, which rewards acquisition and retention together. It is then deployed
unchanged on streams from other families.

**Why this is Family 4.** The operator — not a representation, not a buffer, not an initialisation — is what is
learned. And it is tested for transfer to stream families it never saw.

## 2. Mathematical formulation

### Network and per-parameter state

- **Network.** Any differentiable network f_θ. In the prototype it is a one-hidden-layer ReLU MLP. The parameters
  are grouped in tensors W ∈ {W1, b1, W2, b2}.
- **Per-parameter state** at step t in task k:
  - m, v: Adam moments, β = (0.9, 0.99). Every method has these.
  - θ*: the anchor, i.e. θ at the end of task k − 1 (θ₀ for k = 0).
  - Ω: consolidated importance, Ω ← Ω + (1/N_k) Σ_{s ∈ task k} g_s² at each boundary. This is an online empirical
    Fisher of minibatch gradients, identical to the EWC baseline's.
  - A: the within-task accumulator Σ g².
  - The persistent bytes beyond Adam are 3 floats per parameter (θ*, Ω, A), the same as EWC and SI.

### Features

For parameter i of tensor W, every feature is scale-free (normalised within W) and clipped to [−5, 5]:

| feature | definition | meaning |
|---|---|---|
| f1 | m̂_i / (√v̂_i + ε) | Adam direction |
| f2 | g_i / (√v_i + ε) | normalised raw gradient |
| f3 | d_i / RMS_W(d), with d = θ − θ* | deviation from the anchor |
| f4 | log(1 + Ω_i / mean_W(Ω)) | relative consolidated importance (0 before the first anchor) |
| f5 | 1[k ≥ 1] | "has an anchor" |

There is deliberately **no** horizon, step-count, task-count or loss feature (§3 of `SYNTHESIS.md`: those are the
inputs that break learned optimizers out of distribution).

### Learned rule φ (45 meta-parameters)

- **Shared MLP:** h = tanh(W1ᵠ f + b1ᵠ) with 4 hidden units, o = W2ᵠ h + b2ᵠ with 3 outputs. W2ᵠ = b2ᵠ = 0 at init.
- **Direction:** u_i = f1_i + o_{i,0}, a nominal Adam term plus a learned residual (STAR / Celo style).
- **Plasticity gate:** γ_i = 2 σ(a0 + a1 f4_i + o_{i,1}) ∈ (0, 2).
- **Pull fraction:** κ_i = min(½, exp(c0 + c1 f4_i + o_{i,2})).
- **Update:** θ_i ← θ_i − η γ_i u_i − κ_i (θ_i − θ*_i).
- **Boundary:** Ω ← Ω + A / N_k, A ← 0, θ* ← θ.

The meta-parameters are φ = (W1ᵠ, b1ᵠ, W2ᵠ, b2ᵠ, a0, a1, c0, c1, log η) (plus 1 reserved slot).

**Initialisation.** a0 = a1 = 0, c0 = −6, c1 = 1, η = the tuned Adam learning rate. So φ₀ is Adam plus a weak,
importance-proportional pull. The function class contains, approximately:
- Adam fine-tune (γ = 1, κ = 0);
- importance-weighted L2-to-anchor, EWC-like (κ ∝ (1 + Ω̃)^{c1});
- importance-based freezing, PackNet-like (γ → 0 for large f4);
- gradient-alignment-dependent protection, through the MLP's f2 · f3 interactions.

### Meta-objective and meta-training

- **Meta-objective:** J(φ) = E_{stream ∼ 𝒟_train} [ (1/T) Σ_{r<T} mean_{j ≤ r} acc_j(θ_r) ], the anytime average
  accuracy on held-out validation data of the stream's own tasks.
- **Meta-gradient:** antithetic ES, ∇̂J = Σ_k (J(φ + σε_k) − J(φ − σε_k)) ε_k / (n · mean_k|ΔJ_k|). Each pair shares
  the stream, the init and the batches. Adam is the outer optimiser. Meta-validation on 4 fixed in-family streams
  selects the returned φ.
- **𝒟_train:**
  - permuted MNIST, T ∼ U{3, 4, 5} tasks;
  - 1,000 examples per task, 100 steps per task, batch 32;
  - MLP 784-50-10.

## 3. What runs at deployment

The rule φ is frozen. Each step costs one forward and backward pass plus the per-parameter MLP (5 → 4 → 3, about 50
FLOPs per parameter). At task boundaries the operator consolidates.

**Task boundaries are given**, as they are for EWC and SI. Removing that assumption is listed under failure modes.
- **No raw data is stored.** Retrieval is not used: there is no retrieval-enabled or retrieval-disabled split to
  report, because the operator has no memory of inputs.

## 4. Protected unit and dependency closure

**There is no exact protected unit.** The intended protection is soft and statistical: parameters with high
consolidated importance are pulled toward θ* or have their plasticity gated.

- **What can change:** every parameter, at every step.
- **What cannot change:** nothing, exactly. This is the honest weakness of every archive-free per-parameter rule.
- **Dependency closure.** Old-task function depends on all parameters feeding its outputs. A diagonal importance
  cannot represent the off-diagonal curvature through which shared parameters interact. So the closure is never
  protected, only weighted (`SYNTHESIS.md` §3.3; lab failure F-R-1).

LCO is therefore a *trade-off optimiser*: meta-learning chooses where on the retention / plasticity frontier to sit,
and how to spend protection across parameters. It is not a retention guarantee.

**Remark B1-1 (identifiability: what meta-learning cannot buy).**

*Setup.* Let the operator's persistent state be S = (θ*, Ω), with Ω diagonal. Take two pasts H and H′ that leave the
same S. Locally their old-task losses are L(θ) = ½ δᵀ F δ and L′(θ) = ½ δᵀ F′ δ, with δ = θ − θ*. Assume F and F′ have
the same diagonal (diag F = diag F′ = Ω) but different off-diagonals.

*Claim.* Any operator U_φ, learned or not, produces the same trajectory θ_t on a new task after H and after H′,
because its inputs are identical.

*Consequence.* The two old-task losses at the end differ by ½ δᵀ (F − F′) δ. That gap can be as large as
‖F_offdiag − F′_offdiag‖₂ · ‖δ‖². No φ can be good for both pasts, unless it stops moving (δ → 0, i.e. no plasticity
on shared parameters).

So meta-learning φ picks the best trade-off *on average over the meta-training distribution of pasts*. If the test
family's off-diagonal structure differs (permutation vs rotation interference), the learned trade-off is
miscalibrated.

*What escapes the bound.* A raw buffer of n old examples identifies L on the data distribution up to O(n^{-1/2}),
whatever the off-diagonal structure. That is why equal-bytes replay is the killer baseline (H-LO2), and why Family 4's
next operator should act on a memory, not only on parameters (§7).

This is the per-parameter analogue of the lab's F-R-1 / protected-rank results.

## 5. Anticipated failure modes

1. **Rediscovery.** φ converges to a tuned EWC: it is in the function class, and ES on 45 parameters finds the
   obvious optimum.
2. **Meta-overfitting to the interference geometry.** Permutation tasks are near-orthogonal at the input layer. The
   best protection there (pull hard on the first layer's important weights) can be wrong for rotations, whose tasks
   share features, and for class-incremental heads, where the problem is output-logit bias, not weight drift.
3. **Horizon.** Ω accumulates without bound over 20 tasks while meta-training saw ≤ 5 boundaries. The relative
   feature f4 = log(1 + Ω/mean Ω) is normalised, but its *distribution* shifts as more tasks consolidate. The rule
   may then over-freeze (plasticity loss) or under-protect.
4. **Information bound.** Whatever the rule, it only knows θ*, Ω and the current gradient. Equal-bytes replay holds
   about 1,200 raw images (H-LO2).
5. **Task-boundary dependence.** Without given boundaries the anchor and Ω are undefined. An EMA anchor or loss-jump
   detection (OSAKA) is needed.
6. **Compute.** About 5× the per-step cost of Adam in this numpy-style implementation (elementwise feature
   computation dominates). Fused kernels would make it about 1.5×.

## 6. Decisive tests that could kill it (all pre-registered in `PROPOSED_REGISTRY_EDITS.md`)

| test | kills B1 if |
|---|---|
| K1 out-of-family vs meta-train-tuned EWC / SI / L2 / fine-tune (perm ×4 length, rotations, mixed, CLIP superclass domain-IL, CLIP class-IL) | LCO is not ≥ 0.02 above the best hand rule in final average accuracy on ≥ 2 of the 3 primary held-out families (perm20, rot10, clipdil5), with plasticity ≥ 0.95 |
| K2 in-family vs out-of-family gap | LCO's in-family advantage disappears or reverses out of family (meta-overfitting) |
| K3 equal-bytes replay (H-LO2) | replay ≥ LCO on every family. **Does not kill the operator idea, but redirects Family 4 to rules over memory** |
| K4 mechanism ablation (H-LO3) | LCO without importance and pull performs the same → the gain is a learned step size, not consolidation |
| K5 untrained operator | LCO(φ₀) performs the same as LCO(φ*) → meta-learning added nothing |

## 7. Outcome and next step (discovery, 3 dev seeds; details in `RESULTS.md`)

| test | outcome |
|---|---|
| K1 out of family | **killed.** LCO is below the best meta-train-tuned hand rule on rot10 (−0.053), clipdil5 (−0.020), mix20 (−0.051) and perm20 (−0.074). At perm20 it is also below plain fine-tune (−0.030) |
| K2 in vs out of family | in family it ties tuned EWC (rediscovery, branch C). The gap opens out of family (branch B), and at 4× length it becomes negative transfer (branch D). **The result is symmetric:** an operator meta-trained on rotations ties EWC on rotations (0.576 vs 0.570) and loses on permutations (−0.039) and at 4× length (perm20 −0.190) |
| K3 equal-bytes replay | replay wins on every family, by +0.035 to +0.237 |
| K4 mechanism | importance-gated protection is load-bearing in family: the ablation gives 0.612 vs ft 0.753. Out of family the protection is exactly what fails |
| K5 untrained operator | meta-learning helps in family (+0.037 over φ₀) and on rot10 (+0.051). It hurts at 4× length (−0.067) |

**What we learned about Family 4.**
1. A learned per-parameter rule transfers its *stepping* (acquisition stays at 0.98-1.00 of a fresh learner off
   family) but not its *protection*.
2. Its meta-learned aggressiveness (a 1.36× Adam step on low-importance weights) is a short-horizon artefact that
   destroys plasticity at 4× length.
3. A two-hyperparameter hand rule is the better-transferring object. EWC's meta-train-tuned hyperparameters equal its
   rot10-oracle hyperparameters (`runs/tune_oracle_rot10_h100.json`).

**Next operator, B2.** Remark B1-1 and H-LO2 say Family 4 should learn rules over a memory, not over parameters.
- **The rule:** a meta-learned write / evict / replay-weighting policy for a fixed-bytes buffer, computed from
  scale-free per-example features (loss, margin, age, class frequency, gradient norm).
- **Meta-training:** a *mixture* of families with log-uniform horizons (persistent ES / PES).
- **Test:** leave one family out.
- **Killer baselines:** reservoir, class-balanced and MIR-style replay at equal bytes.

This is H-LO4. It is the only Family-4 variant whose information is not capped by diagonal parameter statistics, and
CaMeLS is evidence that rules over data salience transfer across datasets and model sizes.
