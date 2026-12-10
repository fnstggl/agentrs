# PROPOSAL D1 — EGL: an Explain-then-Grow library of frozen, capacity-bounded neural modules

Family 3 (compositional neural operating architecture). Hypothesis id **H-C1** (registry) plus new sub-ids
H-C1a … H-C1d below. Code: `learner/egl.py`. Benchmark: Tier 2, T2-TAPE (`tier2/TIER2.md`).

Written before the first full EGL result. Predictions are in §6. Outcomes go in PROGRESS.md and LOG.jsonl.

## 1. Idea in one paragraph

Learned modularity fails to find the generating modules for seven reasons (SYNTHESIS Part 2). EGL removes them by
construction, not by regularisation:
- Modules have bounded capacity, so a composite cannot be absorbed by one module (F1, F2).
- Modules read and write one shared interface (F5).
- Structure is a discrete program chosen by likelihood over frozen modules: no router, no soft mixture (F3, F4).
- A module is added only when no program over the library explains a task's *function*, and one new module in some
  position does (F7).
- Accepted modules are frozen, so every accepted program is bit-stable.
- Sub-programs that recur become macros: call graphs with no parameters (higher-level mechanisms).

## 2. Mathematical formulation

**Interface and modules.**
- Interface: token distributions on the tape, P = Δ_V^L (one-hot for observed tapes).
- A module is m_θ: P → ℝ^{V×L} (logits), local with radius r. Its output at position i depends only on positions
  i−r … i+r.
- Implementation: circular conv with kernel 2r+1, then two 1×1 layers; hidden 48; 3.6 k parameters for V = 6, r = 1.
- Composition passes softmax(logits) to the next module.

**Library and programs.**
- Library: L = (m_1 … m_k) frozen, plus macros μ ∈ {1..k}^2.
- Symbols: Σ = {1..k} ∪ macros.
- A program ρ ∈ Σ^{≤ d_max} expands to module ids (j_1 … j_D).
- Its function is f_ρ = softmax ∘ m_{j_D} ∘ softmax ∘ … ∘ m_{j_1}.

**Explain (assimilation).** For task data D = (X, Y) with N tokens:
- ρ*(D) = argmax_ρ [ log p(Y | X, ρ) − |ρ|_Σ · log |Σ| ].
- The second term is a uniform code over symbols (DreamCoder's P[ρ | library] with a flat θ).
- Accept if nacc(f_ρ*, D) ≥ τ_e (0.95). Then **no parameters change**.

**Grow (accommodation by exactly one new module).**
- Hypotheses: H = {(π, σ) : π, σ ∈ {1..k}^*, |π| + |σ| ≤ d_max − 1}.
- For each h, fit θ_h = argmin_θ CE(Y_tr, f_σ ∘ m_θ ∘ f_π(X_tr)), with π and σ frozen.
- Choose h* by held-out accuracy (25 % of the task's tapes).
- **MDL acceptance (motivation):** grow iff CL(Y | ρ*_L) − CL(Y | ρ*_{L ∪ m_new}) > DL(m_new) + DL(program).
  - CL is the code length in bits on held-out data.
  - DL(m_new) uses the module's *table-equivalent* description, V^{2r+1} · log₂ V bits (558 bits for V = 6, r = 1).
    This is because the module's function on one-hot inputs is a lookup table.
  - Consequence 1: a k-shot held-out task (96 tokens ≈ 248 bits) can never pay for a module. Few-shot adaptation is
    therefore *explain-only*.
  - Consequence 2: a full stream task (1,152 tokens ≈ 2,977 bits) can pay for a module only if the grown program
    explains it nearly exactly.
- **Implemented surrogate:** accept iff held-out nacc ≥ τ_g = 0.9, after explain failed. With the numbers above, the
  two rules agree in every case we can construct on T2-TAPE. A real MDL accept rule is the planned replacement.

**Search cost.**
- Explain scores |Σ| + |Σ|² + |Σ|³ programs. Each costs one module forward on a prefix-cached tree.
- Grow tests at most 1 + 2k + 3k² hypotheses:
  - Suffix-free hypotheses are screened *exactly*: the held-out accuracy of the majority-label table of the prefix's
    output windows.
  - Hypotheses with a suffix get a 60-step fit.
  - The top 4 are fully fitted (500 steps, early stopping on held-out).

**Defer.** A task that neither explains nor grows is stored (bounded at 512 tapes) and retried after every growth
event. It is answered meanwhile with its best partial program. This is how a task with *two* unknown primitives (for
example two latents) waits until one of them is learned elsewhere.

**Compress.** A contiguous sub-program used by ≥ 3 accepted contexts becomes a macro. It costs one symbol, lowers the
prior cost of programs that use it, and lets d_max symbols reach depth d_max + 1.

**As implemented in v0.** These changes were made during development on dev seed 0, before any recorded run; the
predictions in §6 were not changed.
- τ_e = 0.9 (not 0.95). Module errors compound along a program (D-F2).
- Growth is searched level-wise in Occam order: prefix + NEW, then NEW + 1 suffix, then 1 prefix + NEW + 1 suffix,
  then NEW + 2 suffixes. It exits early at the first accepted fit.
- Screens below 0.25 are not fully fitted. The top 2 per level are fully fitted (400 steps, early stopping on
  held-out).
- An accepted module is then refit on all of its task's tapes (600 steps) before freezing.
- Suffix hypotheses are screened in one grouped convolution.
- Few-shot adaptation is explain-only.

## 3. Protected unit and dependency closure

- **Protected unit.** Module m_j's *function on the interface*, i.e. its frozen parameters.
  - Every module sees the same interface distribution in every context: permutive primitives preserve the uniform
    measure, and learned modules approximate them.
  - Protecting the parameters therefore protects the function everywhere it is used. Contrast F-R-1, which protected
    samples, not functions.
- **Dependency closure.**
  - Closure of a program ρ: the set of modules it expands to.
  - Closure of a macro: its modules.
  - Closure of a context: its program's closure.
  - Nothing in any accepted closure ever changes. New modules, macros and programs only *add*.
- **Consequences.**
  - Every accepted context's predictions are bitwise identical forever after: forgetting is exactly 0.
  - Pending contexts are not protected; their answer can change when the library grows. This is allowed backward
    transfer.
  - Restart: the state is (modules, macros, programs, pending store), all explicit tensors and tuples.
- **Not protected.**
  - A module accepted while slightly wrong stays slightly wrong. There is no refinement in v0, which is the price of
    exact retention.
  - Refinement under replay of the module's dependants, accepted only if no dependant's held-out score drops, is v1
    (§7).

## 4. Implementation strategy

v0 (this prototype) is `learner/egl.py`, ~330 lines of torch (CPU, one thread). It follows the harness protocol and
records events (explain / grow / fail / recur-ok / macro / drop-pending) and search effort.

Diagnostics come from the generator's private tables, used only after the run, never by the learner:
- Module-primitive alignment: each module's accuracy against each true primitive on random tapes.
- Growth precision and recall: was the task's program novel to the library?

## 5. Anticipated failure modes

1. **Latent-first ambiguity.**
   - A primitive seen only as P_known ∘ P_latent (latent applied first, under a non-injective known rule) may be learned
     only up to the known rule's ambiguity.
   - Gradient through a frozen suffix can also stall in a poor local optimum.
   - Detected by `hprim` and the alignment matrix.
2. **Library bloat.** An imperfect module makes a correct program score below τ_e, which triggers a spurious module.
3. **Search blow-up.**
   - Growth costs O(k²) short fits.
   - Explanation costs O(|Σ|³), or more with macros.
   - The big preset (K = 11) and depth > 3 will need an amortised proposer (DreamCoder recognition model).
4. **Threshold brittleness.** With target noise, τ_e = 0.95 may reject correct programs. The planned fix is the MDL
   form with a noise model.
5. **Capacity bound vs reality.** On data with no exact locality (Tier 1/3), the bound must become an explicit DL
   penalty, and absorption (F2) may return.

## 6. Decisive tests and pre-registered predictions (dev seeds 0-4, calib preset unless stated)

**H-C1a, discovery.** EGL held-out h2 / h3 / hmacro ≥ 0.9 mean.
- The best non-oracle control (memorisers, conv_joint embedding fit, conv_replay) ≤ 0.2 on the same groups.
- **Kill:** EGL h3 < 0.5, or a non-oracle control within 0.2 of EGL.

**H-C1b, primitives are the generating ones.**
- hprim ≥ 0.8.
- The number of modules is within K_true ± 1, and ≥ 6 of 8 modules align (≥ 0.99) with distinct true primitives.
- **Kill:** hprim < 0.5, or more than 2K_true modules.

**H-C1c, the capacity bound is what forces discovery (ablation r = 2).**
- With radius-2 modules, depth-2 tasks are absorbed by single modules.
- hprim and h3 drop by ≥ 0.3 relative to r = 1.
- **Kill (of the C1 explanation):** r = 2 within 0.1 of r = 1 on both.

**H-C1d, deferral and growth control.**
- Without deferral (forced growth), the library grows by ≥ 2 spurious modules and hprim drops.
- **Kill:** no difference.

**Retention.** EGL forgetting is exactly 0 on accepted contexts. conv_replay (equal parameters, 512-tape buffer)
forgets more and acquires less.

**Curriculum.** Shuffled preset: EGL keeps h3 ≥ 0.8 (prediction: deferral absorbs the lost curriculum).
- **Kill of "no curriculum needed":** h3 < 0.5.

**Compute.** Each EGL run ≤ 10 CPU-min on calib.

## 7. If it survives: what comes next

- v1 adds refinement under dependants' replay, the MDL accept rule with a noise model, and a learned program proposer
  (fantasies from the library) so that depth and K can grow.
- Then the question that matters for DNI: replace the hand-chosen tape interface with a *learned* interface on
  perceptual inputs.
  - Use the mnist render first: a perception module must be discovered as the first library entry.
  - Then move to Tier-1/3 data, where locality is not exact.

## 8. Outcome (2026-12-10, dev seeds; PROGRESS.md "Results")

| Prediction | Outcome |
|---|---|
| H-C1a | met (held-out 0.95-0.99, controls ≤ 0.01 on composites) |
| H-C1b | met (8/8 primitives; hprim 0.995) |
| H-C1c | the drop held, but because radius-2 modules are unlearnable from one task, not because of absorption |
| H-C1d | refuted |
| Retention | met (0 forgetting) |
| Curriculum | met on the mean, 1/5 seeds failed; fixed by a larger deferral store |
| Compute | met |

**Not anticipated.**
- Brittleness of per-task absolute acceptance under noise, low data and a large alphabet. This leads to H-C4 (pooled
  MDL with an error model).
- Geometry discovery solves the scrambled condition (H-C2).
