# R2-ROUTE on H3 (exact null-space projection + keyed superposition + ridge router)

Reviewer: R2-ROUTE (session 2). Lens: task-agnostic routing and context inference, privileged-information leaks,
contradictory evidence, change-and-return, observationally indistinguishable regimes, mixed-context batches,
single-example inference. I authored no proposal. Target: `proposals/H3/` (PROPOSAL.md, proto/, results/) as
committed at `e787e46d9` and unchanged in the worktree. H3's learner code was imported read-only.
Checks: `reviews/R2/checks/R2-ROUTE_on_H3_*.py`. Outputs are saved next to each script as `.out` / `.json`. Each
ran on CPU 48 with 1 thread and took ≤ 15 CPU-min.
Tags: [EMP-ours] = my checks; [EMP-H3] = H3's result files; [CODE file:line] = H3 proto at `e787e46d9`
(`learners.py`, `nsp.py`, `exp_streams.py`) or `src/clr` at the worktree HEAD.

---------------------------------------------------------------------------------------------------------------

## 0. Verdict

H3's exact operator is sound. It works within its stated conditions C1–C6 and on its protected set (R2-PROT and
THEORY-R2 examine it). My concern is the routing half of the headline learner `kns-ridge-m2`. The proposal itself
flags it as "not retention-safe".

**1. The router is a boundary-supervised task-ID classifier. It is not task-agnostic context inference.**

- The key index and the router's training label are the learner's boundary counter.
- The harness increments that counter at every true task boundary.
- With no recurrence, the counter equals the stream's task index. H3's `routing_accuracy` relies on exactly that
  identity.
- So the setting is "task ids at training via boundaries, task inference from x at test". This is the standard
  class-incremental task-inference setting, not the directive's §16 setting.

**2. The router sees x only.** It therefore fails exactly where keys are claimed to be needed: on conflicting
contexts over the same inputs (Thm B2 consequence).

- Label-permuted digits (5 contexts, identical pixels): oracle keys reach ACC 0.94–0.95, but the router reaches
  0.26–0.29, with routing accuracy at chance (0.17–0.25).
- A history-conditioned router given 4 labelled examples of the current context recovers the oracle exactly
  (functional routing 1.00).
- So the keyed network stores the conflicting tasks. The x-only router is what discards them.

**3. Change-and-return allocates a new context per recurrence.** There is no reuse.

**4. The router drifts and has no unknown-context output.** On class-incremental Gaussians, the worst-task routing
accuracy fell from 0.98 to 0.77–0.79 over 100 contexts. A max-score threshold would detect novel contexts well
(AUROC 0.94–0.999), but none is implemented.

**5. Mixed-context batches and single-example inference are handled correctly.** Routing is per example: a mixed
batch differs from per-task prediction by 0.0, and single examples by ≤ 5e-15.

**6. "Replay at matched memory" is matched to the protector, not to kns-ridge-m2's footprint.**

- Replay was given 1.77 MB; kns-ridge-m2 persists 12.04 MB, of which the router is 10.5 MB.
- Rerun at equal total bytes, H3's own replay learner reaches perm ACC 0.756 against kns-ridge-m2's 0.741.
- Replay wins in 3 of 3 seeds: paired difference +0.015, 95% CI [+0.005, +0.026]; worst task +0.04 to +0.08.

**7. The A3 "duality" explanation of the plasticity collapse does not survive a closed-form test.**

- With the same protected head-input span and 2 probes per task, an exact closed-form admissible update learns every
  new class-incremental task to ≥ 0.99. Protected probes are untouched by construction: ΔW Q = 0 up to rounding,
  measured ≤ 6e-14 in part (a).
- So the collapse in H3's runs is an optimiser and step-budget effect. Adam with H3's budget learns nothing after
  task 0 in the same setting.
- The real price of plasticity is off-probe forgetting (0.68–0.72). That is consistent with A3 read as a bound, but
  it is not an inability to learn.

---------------------------------------------------------------------------------------------------------------

## 1. Central claims and guarantees, restated precisely

| id | claim | exact assumptions |
|---|---|---|
| A1 | Projecting every linear site's **committed** displacement onto the annihilator of its protected inputs keeps all protected outputs and intermediate activations unchanged, at any step size, for any optimiser | C1–C6: every parameter is a linear map of per-sample site inputs (biases absorbed); no learned affine or additive tables on protected paths; no cross-sample state; every application of a shared site protected; float64 (tolerance) or axis-aligned supports (bitwise); pinned evaluation protocol. **For keyed learners: given the key used at protection time** |
| A2 | Raw-gradient projection is insufficient for momentum, Adam, AdamW and weight decay | elementary |
| A3 | ‖f′(x) − f(x)‖ ≤ Σ_l (Π_{k>l} L_k‖W′_k‖) L_l ‖Δ_l‖ ρ_{l−1}(x), with ρ the residual of x's site input outside the protected span. "Duality": a new input in the protected span can be changed only by a large ‖Δ‖, which disturbs old test inputs with the same residual. This is claimed as the mechanism of the class-incremental failure | feedforward, Lipschitz activations. **An upper bound.** The duality sentence is not a theorem (§4.2) |
| A4 | Dense site s is frozen iff its protected span is full; capacity ≈ max_s(d_s + 1) | general position |
| B1 | Keyed-superposition interference is a Rademacher sum with Hoeffding tails | keys iid, independent of the stored models **and of the query** |
| B2 | Exactly interference-free storage ⇔ independent bound subspaces ⇒ Σ r_s ≤ D. "Keys make conflicting tasks with the same input subspace storable" | linear binding |
| C1 | End-to-end keyed retention ≥ (exact computation retention = 1) × P(route correct); the ridge router is not output-retentive | — |
| emp | kns-ridge-m2 (keys + 2 exact anchors per task + ridge router) stayed plastic for 100 tasks: perm ACC 0.741 ± 0.038 (replay "at matched memory" 0.585), cig 0.891 ± 0.012, routing 0.9997 / 0.974, worst-task forgetting 0.35 / 0.13 | BOUNDARIES setting (see §2) |

---------------------------------------------------------------------------------------------------------------

## 2. What the learner was given, per result (read from the code)

**Mechanics (all [CODE]):**

- `run_stream` calls `end_task()` at every true boundary in the BOUNDARIES setting [src/clr/core.py:236-238].
- `end_task()` protects the task's probes under the key `cur_ctx`, resets the optimiser and increments `cur_ctx`
  [learners.py:120-151].
- Training batches are task-pure: the harness presents one task at a time. Each batch is keyed by `cur_ctx`
  [learners.py:73-74, 94, 104].
- The router is trained online with target one-hot(`cur_ctx`) on each distinct training input
  [learners.py:81-92]. At test it routes **per example from x only** [learners.py:154-159, 182-183].
- `routing_accuracy` scores route == task index [learners.py:207-213]. This is meaningful only because, without
  recurrence, `cur_ctx` is the task index.
- Keys are regenerated from a seed (0 bytes) [nsp.py:27-44]. They carry no information beyond their index.
- Hard cap: `n_ctx_max = 256` contexts [learners.py:33, 58, 89-91; nsp.py key table].

| result (H3 section) | information beyond x at train / test | classification |
|---|---|---|
| E1/E2 exactness and breakers (§4.1–4.2) | protected set defined by the experimenter; keys n/a | mechanism check (no routing claim). The MoE "projected router, mixed batch" row is routing-relevant and supports per-example routing |
| E3/E5 nsp-*, ft, replay, analytic (§4.3) | boundaries (protector update, optimiser reset); no id at test | end-to-end at test, **boundary-assisted** at train |
| psp-oracle, kns-oracle | task id at test | **oracle** (reported as such) |
| psp-ridge, kns-ridge, kns-ridge-m2 (§4.3, headline) | boundary counter = task index used as **key and router label** at train; task-pure training batches; x-only per-example routing at test | **boundary-supervised task inference**: end-to-end at test, privileged at train |
| probe audits ("probe max rel dev") | audited with the stored (oracle) key [learners.py:186-205] | oracle-key computation retention, not end-to-end |
| comp stream | the task coefficient vector c_t is appended to x for every learner (`descriptor=True`, src/clr/streams.py:105-131) | a **context code inside the input** (defensible as a goal descriptor, but a task descriptor nonetheless); the router still reached only 0.70 |
| E4 superposition (§4.4) | oracle context | diagnostic |
| E6 capacity (§4.5) | parameter-free LSH router (legitimate) | end-to-end |

---------------------------------------------------------------------------------------------------------------

## 3. Strongest objections

**O1. Keys are justified by conflicts on shared inputs, which is exactly the case an x-only router cannot resolve.**
`R2-ROUTE_on_H3_conflict.py` runs H3's own learner and configuration (2×256 ReLU, Adam 1e-3, 2 epochs, float64,
`run_stream`, BOUNDARIES), 2 seeds [EMP-ours]. Streams:

- LP5: sklearn digits with identical pixels in all 5 tasks and 5 different label maps.
- ABCAB: label maps A, B, C, A, B.

| stream | learner | ACC (seeds 0 / 1) | routing acc. (own context) | functional routing (same label map) |
|---|---|---|---|---|
| LP5 | kns-oracle-m2 (key = true task) | 0.938 / 0.948 | — | — |
| LP5 | **kns-ridge-m2** (x-only router) | **0.263 / 0.289** | 0.20 / 0.20 (chance = 0.2) | 0.20 / 0.20 |
| LP5 | psp-ridge | 0.264 / 0.288 | 0.20 / 0.20 | — |
| ABCAB | kns-oracle-m2 | 0.942 / 0.947 | — | — |
| ABCAB | **kns-ridge-m2** | **0.407 / 0.411** | 0.20 / 0.20 | 0.21–0.44 |
| LP5 / ABCAB | history-conditioned router on the **same trained net** (n labelled examples of the current context; key = argmax log-likelihood) | n = 1: 0.78–0.86; n = 2: 0.90–0.95; **n = 4: 0.938–0.949 = oracle** | — | n = 4: **1.00** |

Even the *current* task degrades end to end as conflicting contexts are added. Just-trained ACC under the router
falls 0.93 → 0.50 → 0.42 → 0.27 → 0.26.

**This is not a defect of the ridge router.** For contexts with identical x-laws, every x-only router has average
routing accuracy 1/K. That is the impossibility the directive asks to be stated (§4.1).

The point is architectural. B2's "keys make conflicting tasks on a shared input subspace storable" is true given the
key. The router H3 proposes cannot supply the key in exactly those cases.

The same net with a 4-example feedback history routes perfectly. So the missing component is history-conditioned
(prediction-error-driven) routing, as in X3's identification window. That router needs labelled or outcome feedback
from the current context, so it cannot serve a cold single query.

**O2. "Task-agnostic" means boundary-supervised. Recurrence is not recognised.** In ABCAB the learner allocates 5
contexts for 3 label maps:

- each recurrence consumes fresh keys, a fresh nullity budget (2 probes per context per site) and a fresh router
  class;
- the router then splits one input distribution across several classes.

In a task-free stream (no `end_task` calls) the counter never advances. There, every learner in the keyed family
collapses to a single context, i.e. to plain NSP. Neither variant infers contexts from data. The directive's §16
target ("may use observations and legitimate action-outcome histories") is not met at training time.

**O3. The router drifts on old contexts and cannot say "unknown".** `R2-ROUTE_on_H3_router.py` isolates the router
with the same classes and seeds (1025 random ReLU features, ridge λ = 1, counter labels) [EMP-ours]:

- on perm, mean routing reproduces H3's numbers exactly (0.99991 / 0.99978);
- the cig stream is regenerated with 120 classes, so its centres differ from H3's run (same generator family).

| stream | worst-task routing after 10 / 25 / 50 / 100 contexts | tasks < 0.9 at 100 | mean at 100 | Gaussian test noise 0.5 sd: mean / worst | novelty AUROC (max score) |
|---|---|---|---|---|---|
| cig s0 | 0.98 / 0.97 / 0.88 / **0.77** | 3 | 0.971 | 0.863 / 0.69 | 0.940 |
| cig s1 | 0.98 / 0.97 / 0.95 / **0.79** | 3 | 0.969 | 0.854 / 0.70 | 0.937 |
| perm s0 | 1.00 / 1.00 / 1.00 / 0.998 | 0 | 0.9999 | 0.997 / 0.991 | 0.9995 |
| perm s1 | 1.00 / 1.00 / 1.00 / 0.996 | 0 | 0.9998 | 0.996 / 0.989 | 0.9986 |

Three things follow:

- Routing of old contexts is not retained. The exact cumulative ridge re-solves its decision regions with every new
  context, which confirms C1's caveat quantitatively.
- Inputs from 20 never-seen contexts are all routed to some old context, i.e. incorrect reuse 100% of the time.
  Novelty detection is feasible (AUROC 0.94–0.999) but absent.
- The reported mean routing (0.974 on cig) hides a worst task at 0.77–0.79.

**O4. 1,000–10,000 shifts are out of reach as implemented.**

- Contexts are capped at `n_ctx_max = 256` (the router target and key table are indexed by `cur_ctx`); beyond that
  the code indexes out of range.
- The nullity budget (A4) also binds. At 2 probes per context, the 65-dimensional input site of perm fills after
  ≈ 33 contexts, and the 257-dimensional hidden sites after ≈ 128.
- Router persistent memory is D² + D·K floats, and its per-class decision regions shrink with K (drift above).

**O5. The memory match in the headline comparison is off by 6.8×.**

- Replay was given the byte size of a saturated protector, 2 097 samples [CODE exp_streams.py:40-42, 63-66], for a
  total of 1.77 MB.
- kns-ridge-m2 persists 12.04 MB: router 10.50 MB, protector 0.86 MB, weights 0.68 MB
  [EMP-H3 results/streams/perm__kns-ridge-m2__0.json].
- My rerun of H3's replay learner on H3's perm stream, seed 0, uses a replay buffer sized to the full 12.04 MB:


  | seed | byte-matched replay (21 846 samples, 12.04 MB): ACC / worst task | kns-ridge-m2 (H3, 12.04 MB): ACC / worst task | H3's "matched" replay (2 097 samples, 1.77 MB) |
  |---|---|---|---|
  | 0 | **0.771 / 0.600** | 0.752 / 0.56 | 0.591 / 0.395 |
  | 1 | **0.758 / 0.600** | 0.747 / 0.52 | 0.577 / 0.38 |
  | 2 | **0.740 / 0.595** | 0.723 / 0.55 | 0.586 / 0.455 |
  | mean | **0.756** | 0.741 | 0.585 |

  - The paired difference (replay − kns) is +0.015 (95% t-interval [+0.005, +0.026], 3 seeds), and replay is ahead
    in every seed. The worst task is +0.04 to +0.08 for replay.
  - At equal persistent bytes, plain reservoir replay therefore matches or beats H3's best exact-retention learner on
    its headline stream, with far less training compute (about 45–52 s vs 415–525 s per run, not like-for-like
    lanes).
  - H3's claim "kns-ridge-m2 > replay at matched memory" holds only if the router's 10.5 MB is excluded from the
    match [EMP-ours, `R2-ROUTE_on_H3_replay12MB.py` / `.out` / `_s{0,1,2}.json`].
  - Caveat: replay stores raw inputs, which the directive does not count as "learning". kns stores none, but its
    router stores an equivalent D² sufficient statistic of all inputs.

**O6. The duality (A3) does not explain the observed plasticity collapse; the optimiser budget does.**
`R2-ROUTE_on_H3_duality.py` [EMP-ours].

(a) Exact algebra at one site (d = 257, protected rank 100, ‖r_new‖ = 0.05, ‖r_old‖ = 0.3). The min-norm admissible
update that moves the new output by 1 has ‖Δ‖ = 20. Its effect on the old input is exactly ⟨r_new, r_old⟩/‖r_new‖²:

| residuals | effect on the old input |
|---|---|
| orthogonal | **−1.4e-14** (A3 bound 6.0) |
| random | −0.54 |
| aligned | **6.00** (= the bound) |

A tiny residual forces a large ‖Δ‖. It disturbs old inputs only through residual *alignment*. "Cannot be learned"
does not follow.

(b) H3's class-incremental stream, 40 tasks, 2 seeds. Head-only model on a frozen random ReLU body of H3's
head-input width 257; single 200-way head; exact span of the protected probes at the head input.

| update rule | probes/task | just-trained ACC (mean; late 10) | final ACC | mean forgetting |
|---|---|---|---|---|
| projected Adam, H3's budget (lr 1e-3, 10 epochs) | 10 / 2 | 0.025 (task 0 only); 0.0 | 0.025 | 0 |
| **exact closed-form admissible update** (λ = 1) | 2 | **0.997–0.998; 0.997–1.0** | 0.31 | **0.68–0.69** |
| exact closed-form (λ = 1) | 10 | 0.59; 0.0 (≥ 0.93 for the first 19 tasks, then decays to 0 as the rank reaches 257 at task 26) | 0.26–0.28 | 0.32–0.33 |
| unprotected closed form (fine-tune analogue) | — | 1.00 | 0.025 | 0.97 |
| exact joint ridge (analytic reference) | — | 0.98–0.99 | 0.95–0.97 | 0.02–0.04 |

At task 10, the new task's head-input residual energy was 0.11–0.14. That is H3's own figure (0.11), which H3 cites
as the reason nothing could be learned. Yet the exact closed-form update learned every task at ≥ 0.99 with 2 probes,
and at ≥ 0.93 for the first 19 tasks with 10 (until the budget ran out). Two corrections follow:

- H3's statement "the A3 duality, not the nullity, binds first" should be reversed for the exact update: the nullity
  budget (A4) binds, and the duality governs *forgetting*, not *plasticity*.
- The genuine trade-off is "plasticity through aligned residuals = off-probe forgetting" (0.68 with exact anchors vs
  0.97 unprotected). Protection on 2 anchors per task buys only a third of the forgetting reduction that joint ridge
  achieves.

This head-only check does not reproduce H3's all-layer nets. It shows that the mechanism H3 names cannot by itself
explain the collapse.

**O7. Per-example routing is correct, and mixed batches are safe (honest support).**

- Mixed batches: predicting the concatenated, shuffled test sets of all tasks in one batch gave max |difference|
  **0.0** from per-task prediction, with argmax 100% equal.
- Single examples: 200 single-example predictions differ by ≤ 5.3e-15 (batch-shape BLAS rounding; condition C6)
  [EMP-ours, `_conflict.out`].
- This is better than X3's window-level identification on mixed batches. It is per-example only because it ignores
  history.

---------------------------------------------------------------------------------------------------------------

## 4. Counterexamples

### 4.1 Mathematical: x-only routing between observationally identical contexts

Let contexts k = 1..K have the same input law P_X and conflicting conditionals p_k(y|x). Any router r(x) satisfies
P(r(x) = k | context k) averaged over a uniform prior equal to (1/K) Σ_k P_X(r = k) = 1/K. With label maps that are
permutations with no common fixed structure, the end-to-end accuracy of any x-only predictor is ≤ max_y (1/K) Σ_k
p_k(y|x), which is ≈ 1/K + chance agreement.

C1 is therefore correct but vacuous on these streams. Keys cannot help without information beyond x. The minimal
legitimate extra information is a feedback history from the current context. With n labelled examples, the
likelihood-ratio router errs with probability that falls geometrically in n (measured: n = 4 suffices here).

Executable: `R2-ROUTE_on_H3_conflict.py` (§3 O1).

### 4.2 A3 "duality" as stated

For a single linear site with fixed lower layers, the set of admissible updates achieving Δf(x_new) = t is
{Δ : Δ Q = 0, Δ r_new = t}. Its minimum-norm element changes an old input by t⟨r_new, r_old⟩/‖r_new‖². That is 0
whenever r_old ⊥ r_new, however small ‖r_new‖ is. Hence "a new input in the protected span can be changed only by a
large ‖Δ‖, which disturbs old test inputs" holds only for old inputs whose residuals align with the new one's. A3 is
an upper bound, and its tightness is an alignment property.

Executable: `R2-ROUTE_on_H3_duality.py` part (a), plus the empirical part (b) in §3 O6.

### 4.3 Router drift, noise, novelty

`R2-ROUTE_on_H3_router.py` (§3 O3).

### 4.4 Memory-matched replay

`R2-ROUTE_on_H3_replay12MB.py` (§3 O5).

---------------------------------------------------------------------------------------------------------------

## 5. The 17 questions (DIRECTIVE Part 5 §10)

1. **What exactly is preserved?** Outputs and every intermediate activation of the protected probes (2 or 10 per
   context), **under the key they were protected with**, within float64 tolerance (≤ 1.3e-14), or bitwise with slot
   protection. Not preserved:
   - old-task test distributions (worst-task forgetting 0.35 / 0.13 [EMP-H3]);
   - router decisions (worst-task routing 0.98 → 0.77 on cig [EMP-ours]).
2. **What may change?** Everything in the annihilator of the protected bound inputs, and the whole router (an exact
   cumulative ridge re-solved on every context).
3. **Mathematical guarantees.**
   - A1 under C1–C6 on the protected set.
   - A2.
   - A3 as an upper bound (not the duality sentence).
   - A4.
   - A5(b).
   - B1 (keys independent of models and query).
   - B2.
   - C1. Its factor P(route correct) has no guarantee.
4. **Numerical approximations.** Dense float64 drift of 1e-14, float32 of 1e-4 to 1e-6, batch-shape rounding of
   1e-16 (C6).
5. **Privileged routing.**
   - Boundary counter as key and router label (= task index);
   - task-pure training batches;
   - oracle keys in the psp/kns-oracle rows and in every probe audit;
   - the task descriptor appended to x on comp.
6. **Unseen examples.** Only through A3 residual geometry and key decorrelation. Keys worsen held-out compositional
   transfer (kns −0.89 vs nsp-probe −0.27 [EMP-H3]).
7. **Contradictory evidence.**
   - Same-input conflicts are storable (oracle ACC 0.94) but not routable from x (0.26–0.29).
   - Conflicts with distinct inputs are routable.
   - The architecture cannot tell these two cases apart, and has no history-based fallback.
8. **Change and return.** A new context per recurrence (ABCAB: 5 contexts for 3 regimes; ACC 0.41); no reuse;
   budget consumed again.
9. **Saturation.**
   - A4: the input site after ≈ 33 contexts at 2 probes (perm), hidden sites after ≈ 128.
   - Router at 256 contexts (hard cap).
   - With 10 probes, the head site saturated at task 26 in my head-only test.
10. **Noisy observations.** Router robust on perm. On cig: mean 0.97 → 0.86 and worst 0.77 → 0.69 at noise
    0.5 sd [EMP-ours]. Probe exactness unaffected.
11. **1,000–10,000 shifts.** Not executable as implemented (256-context cap); nullity exhausted near 128 contexts at
    width 256 with 2 anchors; router memory and drift grow with K.
12. **Shared representations must change.** Only within the annihilator of the protected spans, which shrinks
    monotonically. Early sites freeze first (input site after about 6–33 contexts). H3's evolve-and-repair answer
    broke at 120–620 probes [EMP-H3].
13. **Real persistent memory.**
    - weights 0.68 MB;
    - protector Σ_s (d_s+1)·rank_s floats (0.86 MB);
    - router (D+1)² + (D+1)·K floats (10.5 MB, 87% of the total);
    - keys 0 bytes (regenerated from a seed).
14. **Active compute.**
    - Prediction: router features (1024 × d_in) + readout (1025 × K) + one keyed forward pass.
    - Training: O(Σ_s d_out d_in rank_s) projection per committed step (≈ 2.3× forward+backward at saturation
      [EMP-H3]).
15. **Can it outperform simple replay?** Not at equal persistent bytes. On perm, byte-matched reservoir replay
    reaches 0.756 vs 0.741, ahead in 3 of 3 seeds, with a better worst task [EMP-ours]. H3's reported win was
    against replay holding 6.8× fewer bytes. On cig, keys-only psp-ridge (0.953) and analytic ridge (0.989) beat
    kns-ridge-m2 (0.891) [EMP-H3].
16. **Novel combinations?** No. Keys remove compositional transfer (comp held-out R² of keyed learners −0.30 to
    −0.89).
17. **Does it truly learn neural parameters?** Yes. Gradient-trained MLP weights under exact projection. This is the
    only one of the two targets that does. The router is an analytic ridge on random features.

---------------------------------------------------------------------------------------------------------------

## 6. Most decisive discriminating experiment (pre-registrable)

**E-ROUTE-H3: a task-free stream with three kinds of context change, routed end to end.**

- **Stream.** 300 contexts drawn from 60 regimes (recurrences included), in three equal families:
  - (i) input-shift contexts (permutations);
  - (ii) same-input conflicts (label maps);
  - (iii) mixtures (new permutation + recurring label map).
- **Information.** No `end_task` calls and no task ids. The learner must segment itself. Test queries arrive as
  single examples and as mixed batches. Half of the queries come with the last n ∈ {0, 4} labelled outcomes of the
  same context.
- **Arms.**
  - H3 kns with the x-only router;
  - H3 kns with a history-conditioned router;
  - H3 kns with oracle keys (upper bound);
  - analytic random-feature ridge on [x];
  - analytic ridge on [x, history summary];
  - MLP + reservoir replay at **equal total persistent bytes** (router included);
  - X3-style per-context library with window identification;
  - H2 / X1 / X2 / H1 where they can run.
- **Metrics.**
  - ACC and worst-context ACC per family;
  - routing accuracy (functional) vs n;
  - false novelty and missed novelty;
  - recurrence reuse rate (fraction of recurrences mapped to an existing key);
  - persistent bytes.
- **Pre-registered success criterion for H3.**
  - End-to-end ACC ≥ 0.9 × oracle-key ACC on all three families with n = 4.
  - Recurrence reuse ≥ 0.9.
  - Worst-context routing ≥ 0.9 after 300 contexts.
  - Beating byte-matched replay by ≥ 0.05 ACC.
- **Refuted if:** byte-matched replay or history-conditioned analytic ridge is within 0.02 ACC.
- **Expected impossibility (stated in advance):** with n = 0, family (ii) is at 1/K for every learner.

---------------------------------------------------------------------------------------------------------------

## 7. What is genuinely complementary / worth adopting

- **Per-example routing with parameter-free or projected routers.** It is exactly batch-invariant and
  single-example capable (C3 and C6 made explicit). Adopt it as a requirement for any router.
- **Keys as the conflict-resolution primitive (B2), paired with a history-conditioned key selector.** Measured: 4
  labelled examples recover oracle performance on same-input conflicts. This is a concrete synthesis with X3's
  identification window and with directive §16's p(k | history).
- **C1 factorisation as a reporting rule.** Report computation retention under the stored key separately from
  routing.
- **The router's max-score novelty signal** (AUROC 0.94–0.999). Turn it into an explicit "new context" decision
  before a key is spent.
- **Reject the duality-based design rule** "keys are needed because new inputs in the span cannot be learned". The
  closed-form check shows that the nullity budget, not the duality, limits plasticity. Keys are needed for
  *forgetting* control on aligned residuals and for same-input conflicts.

---------------------------------------------------------------------------------------------------------------

## 8. Proposed KB entries

See `reviews/R2/R2-ROUTE_KB_ENTRIES.md`. The H3-related lines are C-R2ROUTE-10 to 16, Q-R2ROUTE-4 to 5 and
D-R2ROUTE-3 to 4.
