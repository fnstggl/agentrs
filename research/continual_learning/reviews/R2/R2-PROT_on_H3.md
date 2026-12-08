# R2-PROT on H3 (exact null-space-constrained learning + controlled superposition) — protected computation, closure, integrity

Reviewer: R2-PROT (session 2; authored no proposal). Lens: protected computation and its full dependency closure,
integrity under adversarial or incidental state change, optimiser/normalisation/EMA leaks, finite precision and
environment assumptions.

Target: `proposals/H3/PROPOSAL.md`, `proposals/H3/proto/nsp.py`, `learners.py`, `exp_restart.py` at `e787e46d9`
(unchanged at `024c1cfd3`).

All checks ran on CPU 49, 1 thread, torch 2.14.1+cpu, float64, using H3's own classes without modification (only
the optimiser is subclassed to *log* energies). Scripts and raw outputs: `reviews/R2/checks/R2-PROT_on_H3_*`.
Superposition theory (Thm B1/B2) is outside my lens and is left to THEORY-R2; I touch it only where keys enter the
closure.

## 0. Verdict

**Thm A1 is right in exact arithmetic, and committed-displacement projection is the correct operator.** Projecting
whatever the optimiser *commits* is the only placement that survives Adam, momentum and weight decay.

Every **guarantee beyond A1's exact-arithmetic statement is weaker than stated**. Five gaps, each with a check:

1. **"At any step size" is false in floating point, and the 1e-9 margin of §7 is not architectural.**
   - Per-commit drift scales with the *proposed* displacement, not the committed one.
   - It accumulates over commits that make no progress. Example: one protected linear site, Adam 1e-2, a new input
     lying just outside the protected span. After 5,000 commits the protected drift is 1.1e-9 relative, above H3's
     own failure threshold, and the new input is still not learned at all (B2).
   - One SGD step: drift is proportional to the learning rate, 1e-7 at lr 1e6.
2. **Discontinuous operations listed as compatible (argmax routing, top-k, k-WTA) need a margin certificate.**
   Protected probes whose router margin is ≤ 1e-15 relative switch expert at the first projected update in 9–20 of
   20 trials. Margins ≥ 1e-14: no flip in 200 steps (B3).
3. **Write paths other than the committed optimiser step are outside the operator.**
   - A deployed EMA copy drifts by 2–3% relative on protected probes while the live weights stay within 3e-14.
   - Projecting the EMA increment with a protector built from the EMA copy's own activations repairs it (≤ 2e-15)
     (B1).
4. **The operator's own configuration and state are not persisted or verified.**
   - A saved `nsp-probe` state loads silently into `proj="grad"`: drift 0.29 after 2 tasks.
   - Loaded with a different key seed: drift 1.11 immediately. Keys are regenerated from the seed and neither
     stored nor hashed.
   - `RoutedNSPLearner` (the 7.5× capacity variant) persists no protectors: drift 0.28 after a restart and 2 tasks,
     against 1.4e-15 without the restart (B4, B5).
5. **Much of the plasticity H3 reports as lost to the A3 duality is lost to its operator choice.**
   - All H3 stream learners project only the committed Adam displacement (`proj="disp"`). That removes 55–96% of
     the proposed displacement energy at the hidden sites (more as the protected span grows).
   - Feeding projected gradients to the moments as well (`proj="both"`) keeps 82–99%, with the same exactness
     (≤ 2e-15).
   - Results, class-incremental Gaussians, 20 tasks, 3 seeds:

     | metric | disp | both |
     |---|---|---|
     | task-1 just-trained accuracy | 0.29–0.45 | 0.88–1.00 |
     | final accuracy | 0.089 | 0.480 |

     Permuted digits, 12 tasks: final accuracy 0.47 (disp) vs 0.75 (both).
   - The duality itself is real. Only 1.6–9% of new-task gradient energy lies outside the protected span at hidden
     sites by tasks 10–19, for every learner (§3 C2).

The central finding of §5.2 and §5.4 stands and is reproduced here: exact anchors are not task retention. On permuted
digits, `nsp10-both` keeps its anchors to 2e-15 while worst-task forgetting is 0.33.

The exact-anchor + ridge-router combination (`kns-ridge-m2`) **held end-to-end** in my 100-task rerun (3 seeds):
- 0/200 anchors misrouted; end-to-end drift ≤ 3.7e-15;
- final accuracy 0.888–0.897; test routing 0.970–0.978.

That reproduces H3. It is an observation, not a guarantee: nothing protects the router's decisions (O7).

**Verdict.** Adopt the operator with these changes:
- project gradient and commit (`both`);
- project every write path, including EMA and averaging;
- add margin certificates for discontinuous sites;
- persist the protector and the operator configuration in a checksummed manifest;
- report dense exactness as a drift curve against the number of commits.

Do not read the anchor exactness as retention of the task.

## 1. Central claims and guarantees restated (exact assumptions)

- **Thm A1 [THM-ours, H3]** (exact arithmetic). If every linear site's cumulative displacement annihilates the
  protected site inputs U_s, computed at θ⁰, then every intermediate value of the forward pass on the protected set P
  is unchanged, at any step size and for any optimiser whose committed displacement is projected.
  - Hypotheses: every parameter enters as a linear map of per-sample site inputs (biases absorbed); all other
    operations are parameter-free per-sample maps; and conditions C1–C6 of §8 Q10:
    - C2: no learned affine and no additive tables on protected paths;
    - C3: no cross-sample state;
    - C4: every application of a shared site is protected;
    - C5: float64 for tolerance-exactness, or axis-aligned supports for bitwise equality;
    - C6: pinned evaluation protocol.
- **Prop A2.** Raw-gradient projection is exact only for SGD.
- **Thm A3** (off-probe bound and duality). ‖f′(x) − f(x)‖ ≤ Σ_l (Π L‖W′‖) L_l ‖Δ_l‖ ρ_{l−1}(x).
- **Thm A4.** Exact budget ≈ max site width. Depth adds nothing; parameter-free sparse routing multiplies the budget.
- **Prop A5.**
  - Dense projection in IEEE arithmetic leaves Δ_s u = O(ε_mach‖Δ_s‖‖u‖) per commit: tolerance-exact only.
  - Slot (axis-aligned, k-WTA) protection is bitwise, given a deterministic kernel (fixed batch shape, threads, ISA).
- **Prop C1.** End-to-end retention of keyed models = stored-computation retention × P(route correct). The ridge
  router is not output-retentive.
- **§7 "12 nines".**
  - Failure = |Δf| > 1e-9·max|f| or a changed argmax, under a pinned protocol.
  - "Measured drift ≤ 8e-13 … ≥ 3 orders of margin, so retention of the protected set is an architectural property
    … not a statistical estimate."
  - Slot protection: bitwise by construction.
- **Empirical [EMP-ours, H3].**
  - Dense stream audits ≤ 3.1e-13; slot audits 0, or ≤ 3.6e-16 where the audit changed batch shape.
  - Restart reproduces routed predictions bitwise (6/6).
  - `kns-ridge-m2`: perm 0.741, cig 0.891 over 100 tasks; worst-task forgetting 0.35 / 0.13.

## 2. Strongest objections

**O1. Tolerance-exactness is not an architectural margin. Drift accumulates with futile commits** [EMP-ours B2; THM below].
- Prop A5(a) bounds the per-commit residual by O(ε‖Δ_s‖‖u‖).
- The relevant ‖Δ‖ is the *proposed* displacement D before projection. `M − (MQ)Qᵀ` cancels the protected component,
  with relative error ε‖M‖. The rounding of W ← fl(W + d) also grows with ‖W‖, and ‖W‖ keeps growing while Adam
  pushes along null directions that do not reduce the loss.
- Checked on a single protected site with two protected inputs at distance 5e-11 apart and a new input 1e-9 outside
  their span:

  | Adam commits | protected drift (relative) |
  |---|---|
  | 100 | 2.2e-11 |
  | 1,000 | 2.2e-10 |
  | 5,000 | **1.1e-9** |

  Drift grows linearly with the number of commits, and the new input's residual stays at 1.000: no learning at all.
- One SGD step: relative drift 4.6e-14 / 2.3e-11 / 1.0e-7 / 6.3e-5 / 3.9e-3 at lr 1 / 1e3 / 1e6 / 1e9 / 1e12. The
  "any step size" of Thm A1 and Cor A1.1 holds only in exact arithmetic.
- This regime (new inputs that look old, the Thm A3 duality) is exactly where H3's learners spend their late life:
  F1/F2 report saturation by task 25–30.
- H3's 2000-commit test (6.5e-16 → 4.8e-15) used random new data, mostly in the null space, so it did not exercise
  this regime.
- The rank decision adds a second, formal gap. `Protector.add` drops directions with singular value
  ≤ 1e-10·max‖H‖ (`nsp.py:136-138`), so the bound becomes |Δu| ≤ ‖Δ‖·(tol·‖H‖_max + O(ε)‖u‖). In B2 this term was
  dominated by the cancellation error (p1 and p2 drifted equally), so the drift is due to floating point rather than
  to the tolerance.
- Consequence: §7's "≥ 3 orders of margin … architectural property" must be restated. Dense projection gives a
  drift that grows with the number and size of commits. It needs monitoring and, when it nears tolerance, a refresh:
  re-projecting the stored protected outputs, or switching to slot protection.

**O2. Discontinuous sites turn tolerance drift into O(1) jumps** [EMP-ours B3].
- Cor A1.2 lists "argmax routing with a projected router", top-k and k-WTA as compatible. In exact arithmetic they
  are.
- In floating point the router logits of a protected probe drift by ~1e-16 per commit. A probe whose top-1 margin is
  smaller than the accumulated drift switches expert: an O(1) output change.
- Measured, top-1 router site, 20 trials per margin, Adam 1e-2:

  | relative margin | trials with an expert switch |
  |---|---|
  | ≈ 2e-16 | 17/20 |
  | ≈ 1.4e-16 | 20/20 |
  | ≈ 2.9e-16 | 19/20 |
  | 1e-15 | 9/20 |
  | 1e-14 | 0/20 |
  | 1e-12 | 0/20 |

  All switches happened at the first update.
- Natural margins this small are rare: H2 measured P(top-k margin < 1e-9) = 0 in 5×10⁴. So the practical risk is
  small, but the *guarantee* is conditional.
- A protected discontinuous site needs a stored margin certificate (margin > projected drift bound) or slot/bitwise
  protection. H3's k-WTA slot mode satisfies this: it is bitwise.

**O3. Write paths outside the committed optimiser step: EMA (and, by the same argument, weight averaging, merging,
quantised deployment copies)** [EMP-ours B1].
- Setup: Adam with committed projection on the live weights, plus a Polyak EMA (β = 0.99) used for deployment.
- Results after 5 more tasks:
  - live weights on protected probes: ≤ 3.4e-14;
  - **EMA copy**: 0.024–0.033 relative drift.
- Mechanism:
  - The EMA increment (1−β)(W − W_ema) contains displacement committed *before* protection, never projected.
  - The EMA copy's hidden activations differ from those of the live net, so the protector built from live
    activations does not annihilate the EMA copy's site inputs.
- Repair, verified: give the deployed copy its own protector (built from its own activations) and project its
  increment. Drift ≤ 2.1e-15.
- H3 tested BatchNorm running statistics (0.72) but no other secondary write path. §18 requires that "optimizer
  weight decay, momentum, EMA updates or normalization buffers cannot modify protected state indirectly". EMA is a
  live leak unless it is projected.

**O4. The closure of the *learning operator* is not persisted or verified** [EMP-ours B4, B5; CODE learners.py].
- For H3 the protected computation has two closures:
  - (a) what the forward pass reads: weights, keys, context id, router state, activation and k-WTA semantics, frozen
    normalisation, dtype, kernel and batch protocol;
  - (b) what keeps *future* commits admissible: the protector basis Q or frozen mask, the projection mode, the
    optimiser code, and every write path.

  H3's restart test (`exp_restart.py`) checks (a) in the same environment only.
- (b) is unchecked:
  - `H3Learner.load_state_dict` accepts a state in a learner built with `proj="grad"` (or `wd=0.05` plus `grad`)
    without complaint. Two more tasks then move the anchors by 0.29 (`nsp-probe`) and 0.056 (`kns-ridge`). Control
    with the same configuration: 4.9e-15.
  - Binding keys are regenerated from `seed + 101` through `torch.Generator` and are neither stored nor hashed
    (`nsp.py:28-44`, `learners.py:state_dict`). Loading with seed + 1 changes the keyed anchors by **1.11
    immediately**, silently. A torch RNG-stream change would have the same effect.
  - `RoutedNSPLearner.state_dict()` returns only `{"W", "planes"}`, and `load_state_dict` loads only `W`: the
    per-expert protectors are lost, and the saved `planes` are never compared with the regenerated ones. After a
    restart, protector ranks are 0; two more tasks move the audited probes by **0.28**. Without the restart: 1.4e-15.
    This is the variant behind the 7.5× capacity claim (C-H3-3). Its exactness does not survive a restart.
- State is pickled without a checksum (`exp_restart.py`). No environment fingerprint is recorded, although C6 is a
  stated condition.

**O5. The plasticity cost is to a large extent operator-induced, not only duality-induced** [EMP-ours
`_plasticity.json`, §18 monitors].
- H3's stream learners use `proj="disp"`, the default (`exp_streams.py:build`). With Adam, the moments are fed
  unprojected gradients. The second moment v is then inflated by gradient components in the protected span, and the
  preconditioned step points largely back into that span, where the commit projection deletes it.
- Measured at hidden sites, class-incremental Gaussians, 3 seeds:

  | operator | proposed displacement energy kept, task 1 | task 10 | task 19 | committed ÷ proposed norm, task 19 |
  |---|---|---|---|---|
  | disp | 34–45% | 9–23% | 4–9% | 0.20–0.31 |
  | both | 97–99% | 90–91% | 82–84% | ≈ 0.91 |

- Exactness is unchanged under `both`: ≤ 1.3e-15, against ≤ 2.6e-14 for `disp`.
- Outcomes, 20 tasks, 3 seeds:

  | metric | disp | both | grad (not exact) |
  |---|---|---|---|
  | task-1 just-trained accuracy | 0.29 / 0.38 / 0.45 | 0.94 / 1.00 / 0.88 | — |
  | first-half just-trained mean | 0.17 | 0.73 | — |
  | second-half just-trained mean | 0.00 | 0.26 | — |
  | final accuracy | 0.089 | 0.480 | 0.245 |
  | anchor drift | 2.6e-14 | 1.3e-15 | up to 1.1 |

- Permuted digits, 12 tasks, seed 0:

  | metric | disp | both |
  |---|---|---|
  | final accuracy | 0.47 | 0.75 |
  | second-half just-trained | 0.30 | 0.88 |

- H3 §4.3 and C-H3-4 attribute the 0–4-task collapse of `nsp-probe` on cig and perm to the A3 duality. At task 1 the
  new-task residual at the hidden sites was still 0.49–0.67 (cig) and the `both` operator learned the task to
  0.88–1.00, while `disp` reached 0.29–0.45. The early collapse is the operator's.
- The duality does bind later, for every operator. The raw new-task gradient energy outside the protected span at the
  hidden sites falls to 4–9% (task 10) and 1.6–2.5% (task 19), with nullity still 157 and 67 of 257. `both` also
  declines (second half 0.26).
- H3 measured `both` only in the E1 exactness table, never in the streams. Its plasticity conclusions and its
  capacity tables (E6 used `Opt(..., proj="disp")`) should be re-run with `both`.

**O6. Finite protected samples vs the task distribution: exactness on anchors is not retention of the task**
[THM: RET-G Thm 2a, H3 Thm A3; EMP-ours].
- For a dense site, the inputs whose outputs are exactly protected form D^lin = {x : ĥ_{l−1}(x) ∈ span U_{l−1} ∀l}.
  For m anchors and widths > m, this is a lower-dimensional set: probability zero under any continuous task
  distribution.
- Exact protection of a task *distribution* on a dense site is therefore equivalent to freezing that site on the
  distribution's span. That is precisely what saturation does: input-site nullity is 0 after 4 tasks at 10
  anchors/task (d_in = 32), after which the input site is frozen for everyone (committed/proposed = 0).
- Measured forgetting next to anchor exactness:
  - permuted digits: `nsp10-both` worst-task forgetting 0.33, mean 0.18; `nsp2-disp` worst 0.67;
  - cig, 20 tasks: `nsp2-disp` worst 0.49–0.59.

  Anchors stay exact (≤ 5e-15) in every case.
- H3 reports this honestly (F3: 13–35 points worst-task). The proposal should not present a per-anchor tolerance as
  a retention guarantee for the capability. Anchors certify the stored computation, nothing else.

**O7. Exact anchors + router: end-to-end retention is the router's, and nothing protects the router, but empirically
it held for the anchors** [EMP-ours `_router_s{0,1,2}.json`; Prop C1].
- `audit_report` evaluates anchors with their **stored** context (`learners.py:audit_report`), i.e. oracle routing.
  The end-to-end prediction a user gets uses `route()`: an exact cumulative ridge on random features, re-solved by
  `cho_solve` after every update. That solve is thread-count sensitive (RET-G).
- I therefore re-ran H3's `kns-ridge-m2` on 100-task cig (3 seeds) and checked all anchors end-to-end every 10 tasks.

  **Result (supports H3):**
  - 0 of 200 anchors misrouted at any checkpoint and 0 route changes between checkpoints, in every seed;
  - end-to-end anchor drift ≤ 3.7e-15 (stored-context drift ≤ 3.0e-15);
  - test routing accuracy 0.970 / 0.973 / 0.978, final accuracy 0.888 / 0.897 / 0.889, worst-task drop versus
    just-trained 0.12–0.14. This reproduces H3's 0.974 / 0.891 / 0.13.
- So on this stream the anchors are end-to-end retained. They are training points of the router, which an exact joint
  ridge fits well.
- The caveat is structural, not empirical:
  - nothing in the design guarantees router decisions on anchors (Prop C1; RET-G Thm 4b);
  - 2.2–3.0% of *test* inputs are misrouted, and each misroute is a full O(1) error;
  - the drift grows steadily with tasks (≈ 5e-16 at 10 tasks → ≈ 3e-15 at 100), consistent with O1.

  A frozen-acceptance-region router (RET-G Thm 4d) or a protected router site would turn the observation into a
  guarantee.

**O8. Environment and protocol conditions are declared (C5, C6) but not recorded.**
- Slot bitwise identity depends on batch shape: H3 saw ≤ 3.6e-16 when its audit changed batch shape.
- Torch MLPs change bits with the thread count (RET-G DETERMINISM: `th_mlp_f32_256` differs at 2 threads).
- H3 records neither batch shape nor thread count nor ISA in its state. A restart in a different environment
  produces a silent tolerance-level change, not a refusal.
- Using `clr.verify` (environment fingerprint, protocol hash) would make these fail closed or downgrade.

## 3. Counterexamples and executable checks

| check | target claim | result | supports / refutes |
|---|---|---|---|
| `R2-PROT_on_H3_breakers.py` B1 | §18 "EMA cannot modify protected state" (operator covers all writes) | live ≤ 3.4e-14; EMA copy 0.024–0.033; projected EMA increment ≤ 2.1e-15 | refutes for unprojected EMA; repair supports |
| … B2 | Thm A1 "any step size"; §7 "≥ 3 orders of margin, architectural" | SGD 1 step: drift ∝ lr (1e-7 at 1e6); Adam: drift grows linearly with futile commits, 1.1e-9 at 5,000 commits, 0 progress | **refutes outside exact arithmetic** |
| … B3 | Cor A1.2 "argmax routing with projected router compatible" | expert switch at the first update for relative margins ≤ 1e-15 (9–20/20); none at ≥ 1e-14 | refutes without a margin certificate |
| … B4 | persistence / restart exactness (C-H3-1, restart.json) | silent load into `proj=grad`: 0.29 / 0.056 after 2 tasks; key seed + 1: 1.11 immediately; control 4.9e-15 | **refutes "closure verified on restart"** |
| … B5 | RoutedNSP exact capacity (C-H3-3) across restarts | protectors not persisted; ranks 0 after load; 0.28 vs 1.4e-15 | **refutes** (bug) |
| `R2-PROT_on_H3_plasticity.py` | §18 monitors; H3 attribution of collapse to A3 (C-H3-4); exactness of `both` | see O5: `both` keeps 82–98% of displacement energy vs 4–45% for `disp`, same exactness | supports A1/A2; **refutes the attribution** |
| … same run | anchors ≠ task (§5.2) | anchors ≤ 5e-15 while worst-task forgetting is 0.33–0.59 | supports H3 F3 / §5.2 |
| `R2-PROT_on_H3_router.py` | end-to-end anchor retention with the ridge router (Prop C1) | 0/200 anchors misrouted over 100 tasks × 3 seeds; e2e drift ≤ 3.7e-15; test routing 0.970–0.978 | **supports** H3 (empirically; not guaranteed) |

**C1 (mathematical, Thm A1 in floating point).**
- Let P = {p₁, p₂} on one site and let the new input be x = p₁ + γe with e ⊥ span(P) up to the rank tolerance.
- Every Adam commit proposes D ≈ −lr·sign-like(r·xᵀ), almost parallel to p₁. The projection returns d = D − DQQᵀ
  with an error component along Q of size ≈ ε‖D‖, and W ← fl(W + d) rounds with error ≈ ε‖W‖.
- ‖W‖ grows linearly in the number of commits T, because Adam's step along the null direction e is O(lr)
  independent of γ. The protected outputs therefore drift by roughly Σ_t ε(‖D_t‖ + ‖W_t‖)‖u‖, unbounded in T, while
  the fit of x changes only by ~γ·lr per step.
- Measured in B2.

**C2 (the duality in numbers).** Fraction of the new-task raw gradient energy outside the protected span at hidden
sites, measured on every learner including the unconstrained one:
- cig (10 anchors/task): 17–41% (task 1), 4–9% (task 10), 1.6–2.5% (task 19);
- perm: 33–59% (task 1), 9–21% (task 5), 4–10% (task 11).

With nullity still 157–247 of 257, this is H3's Thm A3 duality, confirmed independently. Plasticity is bounded by
residual energy, not by nullity.

**C3 (router, 100-task cig, kns-ridge-m2, 3 seeds).**
- Anchors end-to-end: 0/200 misrouted, 0 route changes, drift ≤ 3.7e-15.
- Test routing 0.970–0.978; final accuracy 0.888–0.897; worst-task drop 0.12–0.14.
- This **supports** H3's empirical claim and reproduces its numbers. The guarantee gap is that router decisions are
  not protected (O7).

## 4. Most decisive experiment (pre-registrable)

**Operator-closure stress test at saturation, against simple baselines at matched bytes.**

Learners:
- (i) H3 `nsp-disp` as published;
- (ii) `nsp-both` with an EMA-projected deployment copy;
- (iii) `slot` (k-WTA, bitwise);
- (iv) `kns-both-ridge`;
- (v) analytic random-feature ridge with a materialised readout, guarded by `clr.verify`;
- (vi) MLP + reservoir replay.

Stream: E-B task-agnostic, ≥ 1,000 tasks, designed so that later tasks' inputs increasingly lie near earlier spans
(duality regime).

Pre-registered endpoints:
- **(A) integrity**: anchor drift curve against the number of commits up to 10⁵ commits.
  - Failure: any relative drift > 1e-9, or any argmax or route switch of an anchor end-to-end.
  - Plus a red team of 300 mutations per class (projection mode, protector state, key seed or RNG, EMA path,
    thread count, batch shape, dtype, file tamper). Failure: any silent serve with changed anchors.
- **(D) plasticity**: feasible-update fraction and new-task residual per site; just-trained score relative to a fresh
  learner.
- **(C) retention**: worst-task held-out forgetting (§11 C).

Success for an H3 design:
- (A) passes for (ii)–(iv);
- (D) late-phase just-trained score ≥ 0.8 × fresh until nullity < 10%;
- (C) worst-task forgetting ≤ (vi) at matched persistent bytes.

Predictions:
- (i) fails (A) through B4/B5 and passes (A) on drift only up to some number of commits;
- (ii) and (iii) pass (A);
- (C) remains the open question.

## 5. What is genuinely complementary (what I would adopt)

- **Committed-displacement projection as the §18 operator**, in the `both` form: project the gradient before the
  moment update, and project the commit. Same exactness, 3–5× the plasticity of `disp` (O5). Monitor exactly what
  §18 lists; `LogOpt` in the plasticity script is a minimal implementation:
  - remaining nullity per site;
  - new-task residual energy per site;
  - gradient energy removed;
  - proposed vs committed displacement;
  - cumulative drift.
- **Slot (axis-aligned, k-WTA) protection** wherever bitwise identity or discontinuous sites are needed. It is the
  only H3 mode that passes B3-type failures by construction.
- **Parameter-free routing to multiply the exact budget (A4)**, once its protectors are persisted (B5).
- **Project every write path.** The deployed or EMA copy gets its own protector built from its own activations
  (B1 repair). The same applies to averaging, merging and quantisation.
- **A checksummed manifest of the operator closure:** Q or frozen masks, projection mode, optimiser configuration,
  key seeds *and* key bytes (or their hash), router state, environment fingerprint and batch protocol
  (`clr.verify.save_state` + `numerical_env`). Load must refuse a configuration mismatch.
- **Drift-triggered refresh for dense projection.** When the monitored anchor drift approaches tolerance, re-solve the
  protected outputs by a small constrained correction (H3's A6 head-repair machinery), or migrate the site to slot
  mode.

## 6. The 17 questions of DIRECTIVE Part 5 §10

1. **What exactly is preserved?** Every intermediate activation and output on the finite protected set P (anchors
   or all training inputs).
   - Exact arithmetic: exactly [THM-ours H3].
   - float64 dense: to a drift that grows with commits (O1).
   - Slot mode: bitwise under a pinned protocol.

   For keyed models, the stored computation *given the context*; end-to-end, only as far as routing is stable (O7).
2. **What may change?** Anything in the annihilator of the protected site inputs, per site. Keys, router statistics
   and unprotected parameters. Secondary copies (EMA) change unless projected (O3).
3. **Mathematical guarantees.** A1 (exact arithmetic), A2 (counterexample), A3 (bound), A4 (budget), A7 (growth),
   B1/B2 (superposition, outside my lens).
4. **Numerical approximations.** Dense projection: tolerance, accumulating. Rank tolerance 1e-10. Float32 1e-4
   (H3). Discontinuous sites need margins (O2).
5. **Privileged routing?** Oracle context is used in the audit (`audit_report`) and in `psp-oracle`. The `-ridge`
   variants infer the context from the input, so no task id is needed, but they rely on a learner-side context
   counter at training time (boundaries known).
6. **Unseen examples?** Protected only through residual geometry (A3). On a dense site the exactly protected set has
   measure zero. Worst-task forgetting 0.33–0.59 alongside exact anchors (O6).
7. **Contradictory evidence?** Without keys: same input, different target is unlearnable (the pigeonhole of RET-G
   Thm 4e). With keys: storable as a new context, but the router must separate it, which is impossible for identical
   inputs without context.
8. **Mechanism changes and returns?** A new key or context. A returning regime is recognised only if the router
   routes it back to the old context; nothing protects that decision (O7).
9. **Saturation?**
   - Input site saturates after ~4 tasks at 10 anchors/task (d_in = 32); hidden sites are bound by the duality
     long before nullity (C2).
   - Commits in the saturated regime are futile and accumulate drift (O1).
   - Remedies (A7 growth, routing) are not built in the stream learners.
10. **Noisy observations?** Anchors are protected regardless of correctness: no verification step in `end_task`
    (unlike H2's `verified`). Noisy labels are frozen into the anchors.
11. **1,000 / 10,000 task shifts?** Not tested beyond 100 tasks. Dense drift grows with commits (O1). Budget forces
    growth linear in the protected count (A7). Router statistics are O(D²) and not retention-safe.
12. **Shared representations must change?** Only in the annihilator. Evolve-and-repair (A6) failed at 120–620 probes
    (H3 F6).
13. **Persistent memory complexity?** Weights + Σ_s (d_s+1)·rank_s for the bases (bounded by Σ(d_s+1)² once
    saturated) + router O(D·(D+K)) (10.5 MB dominates kns) [EMP-src H3 §5].
14. **Active computation?** Forward unchanged. Training adds O(d_out·d_in·rank) per commit per site, ≈ 2.3× forward
    + backward at saturation; `both` doubles the projections. The router adds O(D·in + D·K) per query.
15. **Beats simple replay?** Perm: `kns-ridge-m2` 0.741 vs replay 0.585 at matched bytes (H3). On comp, replay is
    best (0.853). Unkeyed exact learners lose to replay everywhere (H3 §4.3).
16. **Novel combinations?** No. Keys destroy compositional transfer (held-out comp −0.89 for kns, H3).
17. **Truly learns neural parameters?** Yes: gradient-trained MLP weights under a constraint. The exactness is a
    property of the learning operator on those parameters, not of an external memory.

## 7. Proposed KB entries

Claims:

- [C-R2PROT-6] Committed-displacement projection does not cover secondary write paths. With Adam + committed
  projection on the live weights, a deployed EMA copy (β = 0.99) drifted 0.024–0.033 relative on protected probes
  over 5 tasks, while the live weights stayed ≤ 3.4e-14. Projecting the EMA increment with a protector built from
  the EMA copy's own activations: ≤ 2.1e-15 — [EMP-ours] reviews/R2/checks/R2-PROT_on_H3_breakers.json (B1)
- [C-R2PROT-7] Dense null-space protection in float64 is not step-size or horizon independent.
  - Protected drift grows linearly with lr for one SGD commit: 1e-7 at lr 1e6.
  - It also grows linearly with the number of futile Adam commits on a new input just outside the protected span:
    1.1e-9 relative after 5,000 commits, with zero learning progress. That exceeds H3's 1e-9 failure threshold.

  — [EMP-ours] R2-PROT_on_H3_breakers.json (B2)
- [C-R2PROT-8] Argmax/top-1 routing on a projected router is retention-compatible in floating point only with a
  margin certificate. Probes with relative router margin ≤ 1e-15 switched expert at the first projected Adam update
  in 9–20 of 20 trials; margins ≥ 1e-14 did not switch in 200 steps — [EMP-ours] R2-PROT_on_H3_breakers.json (B3)
- [C-R2PROT-9] H3 learner persistence does not cover the learning operator's closure:
  - a saved state loads silently into `proj="grad"`, with 0.29 anchor drift after 2 tasks;
  - binding keys are regenerated from the seed, neither stored nor hashed (seed + 1 ⇒ 1.11 drift on load);
  - `RoutedNSPLearner` persists no protectors (0.28 drift after a restart and 2 tasks, vs 1.4e-15).

  — [EMP-ours] R2-PROT_on_H3_breakers.json (B4, B5)
- [C-R2PROT-10] With Adam, projecting gradient *and* committed displacement (`both`) is as exact as committed-only
  projection (`disp`) — ≤ 1.3e-15 vs ≤ 2.6e-14 — and far more plastic:

  | metric (cig, 20 tasks, 3 seeds, unless stated) | disp | both |
  |---|---|---|
  | displacement energy kept at hidden sites | 4–45% | 82–99% |
  | task-1 just-trained accuracy | 0.29–0.45 | 0.88–1.00 |
  | final accuracy | 0.089 | 0.480 |
  | final accuracy, perm (12 tasks) | 0.47 | 0.75 |

  — [EMP-ours] R2-PROT_on_H3_plasticity.json
- [C-R2PROT-11] For every operator, including unconstrained Adam, the fraction of new-task gradient energy outside
  the span of 10 anchors/task at hidden sites fell to 4–9% (task 10) and 1.6–2.5% (task 19) on cig, with 157 and 67
  of 257 null dimensions still free: plasticity is bounded by residual energy, not nullity (independent confirmation
  of H3 Thm A3 / C-H3-4's mechanism) — [EMP-ours] R2-PROT_on_H3_plasticity.json

- [C-R2PROT-12] (supporting H3) `kns-ridge-m2` on 100-task class-incremental Gaussians, 3 seeds. Over all 200
  anchors and 10 checkpoints:
  - 0 anchors misrouted and 0 route changes;
  - end-to-end anchor drift ≤ 3.7e-15, growing with tasks from ≈ 5e-16 to ≈ 3e-15;
  - test routing 0.970–0.978, final accuracy 0.888–0.897, worst-task drop 0.12–0.14 — reproduces H3 C-H3-10.

  End-to-end anchor retention is empirical: router decisions are not protected — [EMP-ours]
  reviews/R2/checks/R2-PROT_on_H3_router_s{0,1,2}.json

Open questions:

- [Q-R2PROT-3] Can dense projection be given a horizon-free floating-point guarantee? Candidates: periodic exact
  re-imposition of protected outputs, compensated (Kahan) weight updates, or integer or fixed-point protected sites.
  Or must long-horizon bitwise protection be axis-aligned (slot)?
- [Q-R2PROT-4] What is the plasticity of `both` vs `disp` at H3's 100-task scale and in its capacity experiment (E6)?
  Do H3's capacity numbers (≈ width+1, ≈ 0.35 × width at 512) change?

Disagreements:

- [D-R2PROT-2] H3 (C-H3-4, §4.3): "without keys, exact protection lost plasticity within 0–4 tasks because of the
  plasticity–retention duality" vs R2-PROT: at task 1 the new-task residual was still 0.49–0.67 at the hidden sites
  (cig). Projecting gradients as well as commits (`both`) learned task 1 to 0.88–1.00 where `disp` reached 0.29–0.45,
  with equal exactness. The early collapse is mostly caused by Adam's moments under commit-only projection. The
  duality binds later (C-R2PROT-11) — status: open; resolve by rerunning H3 streams with `both`.
- [D-R2PROT-3] H3 §7: "dense projection: measured drift ≤ 8e-13 … ≥ 3 orders of margin, an architectural property"
  vs R2-PROT: drift grows with the number and size of commits, especially in the saturated duality regime (B2: 1e-9
  after 5,000 futile commits on one site). The margin is empirical and horizon-dependent — status: open.
