# R2-CAUSAL on X3 (VFML) — Round 2 cross-examination (session 2)

Reviewer: R2-CAUSAL. Lens: discovering mechanisms without privileged structure, change detection, causal
identification vs predictive association, reuse of mechanisms across tasks, planning with accumulated mechanisms.
I authored no proposal. Target: `proposals/X3/PROPOSAL.md` and `proposals/X3/proto/` (commit `2d9815f6c`; read-only;
code imported unchanged, no bytecode written into its directory; X3's saved seed-0 v2 library was *loaded*, never
modified).
- Checks: `reviews/R2/checks/R2-CAUSAL_on_X3_*.py`, with outputs `.out` / `.json` next to them.
- Each ran sequentially under `taskset -c 50` with 1 thread, ≤ 15 CPU-min each. From ~22:35 UTC the coordinator moved this
  reviewer to CPU 49, so the library audit ran on 49. From ~22:07 another reviewer's job shared CPU 50, which doubled
  wall-clock time but did not change CPU time.
- Tags: [EMP-ours] = from my checks; [EMP-ours X3] = from X3's own result files.

STATUS: complete (all X3 checks finished; per-seed data in the JSON files).

---

## 0. Verdict

**The strongest mechanism-and-change design of the two I reviewed. Its causal claims rest on the world's
construction, and its version count is exact only for abrupt, noise-stationary regimes.**

Supported by my checks:
- The zero-shot planning result reproduces exactly: returns and version counts identical in seeds 0 and 1.
- **A substantial part survives removing the privileged identification window and boundary.** With X3's own
  online inference running while acting, scores are 0.851 (seed 0) and 0.582 (seed 1), against 0.965 / 0.836 with
  the window (§3.1).
- Parent sets are genuinely discovered within the given search space: 18 of 18 MAP sets are correct in seed 0,
  21 of 27 in seed 1, where all errors are in fragment versions.
- Abrupt changes are detected in 2 steps, and recurring versions are re-identified in 1 step without duplicates.
  Heavy-tailed noise does not cause false spawns (§3.3).

Top objections:
1. **"Causal" is earned by MechWorld's construction**: no hidden common causes, exogenous OU actions, overlap. On
   IMPL-W's world with one hidden common cause and the agent's own state-dependent policy:
   - 2–3 of 6 variables acquire spurious parents;
   - do-R² falls 0.14–0.21 below predictive R² (to 0.03–0.41 for the confounded children);
   - the stationary hidden process spawns 1–2 spurious versions.

   T6's planning guarantee then does not apply (§3.2).
2. **The version-allocation null (T4) excludes observation-reliability changes and drift.**
   - A noise-scale jump with an unchanged mechanism spawns a duplicate version in 3 of 3 seeds.
   - Drift is versioned as a chain of 2–4 never-recurring versions, with 3–10× the tracking error of a plain
     forgetting RLS (§3.3).
3. **The evaluation reports only the privileged protocol.**
   - The clean window with a known boundary is worth 0.11–0.25 of normalised return.
   - Without it, P4's 0.8 target fails on seed 1 (0.58).
   - Short or unexciting windows lose 0.15–0.30 (§3.1).
   - The FQI comparison does not charge the window.

Also, through the lens of mechanism counting: seed 0's headline "exactly 18 of 18" hides a wrong merge of two
clearly distinguishable mechanisms plus a duplicate (17 of 18 recovered, §3.4). A count is not a recovery metric.

---

## 1. Central claims and guarantees, restated with their exact assumptions

| id | X3's claim | exact conditions | status after this review |
|---|---|---|---|
| T1 | Streaming commits to a version reproduce the batch NIG posterior on the multiset of committed transitions, independent of order. | Conjugacy plus a fixed feature bank. Exact in real arithmetic; equal up to summation error in floating point (measured 2.5e-15). **It holds per version, given the assignment of transitions to versions.** The assignment (fixed-lag commits, change-point splits, merges) is path-dependent. X3 says so itself: additivity breaks under "contamination" and wrong merges. | Not contested (THEORY-R2 / R2-NUM) |
| T2 | Context-conditional retention: an untouched version gives the same predictor. End-to-end error ≤ error at t1 + P(identification ≠ v)·L_max. | Deterministic numerics. **The end-to-end bound inherits whatever information the identification step receives.** In every reported end-to-end number this is a clean 30-transition window from the target context (§2 O1). | True as stated; the bound is only as good as the identification protocol |
| T3 | Factored identification bound: misidentification ≤ Σ_j (M_j − 1)·e^{−η} once the window carries accumulated Bhattacharyya evidence ≥ η. | A5: library predictives equal the true conditionals. Inputs are predictable. X3 states that misspecification adds an unbounded term. The bound needs a window whose inputs *excite* the differences between versions (F9). | Holds under its assumptions. Whether X3's protocol satisfies them is the question in §3.1 |
| T4 | Time-uniform false-spawn control: P(a spawn while the window comes from the active version) ≤ e^{−τ_new} per start time, and E[#false spawns] ≤ N·e^{−τ}. | **Bayesian** well-specification: the active version's posterior predictive must be the true conditional law of the next observation. This holds under the prior-predictive measure, i.e. when parameters *and noise variance* are drawn from the learner's prior. For a fixed true parameter the posterior predictive is not the true law, so the ratio q/p_cur is not a martingale in general [THM-ours, reviewer's reading of App. A; referred to THEORY-R2]. That is stronger than A5 as worded in §2.1 ("each version's conditional lies in the model class"). The null excludes drift, noise-level change and heavy tails, which are all "data not from the active version's predictive". | True within its null [THM-ours X3; Ville]. Outside the null: §3.3 |
| T5 | Growth ≤ Σ_j M_j^visited + J·N·e^{−τ} + duplicates − merges. Any task-level mixture needs ≥ #distinct contexts. | A5, A6, and the T4 null. The count of "mechanisms" is then the count of distinguishable versions *for the given factorisation and noise prior*. | Exactly 18 of 18 in the well-specified world [EMP-ours X3]. Prior-dependent under misspecification (dev record: 36 modules for 17 with a weak prior) |
| T6 | Objective-agnostic planning: \|V − V̂\| ≤ γR_max Σ_j ε_j/(1−γ)² for every reward. | ε_j uniform in TV over the state–action pairs that the policies visit. The planner's own interventions must stay where the model is right (F6). | Correct (simulation lemma). It applies only if each mechanism is correct *under intervention*: §3.2 |
| E2 | Zero-shot planning on an unseen mechanism combination × an unseen objective: 0.93 ± 0.05 (score A), 0.98 (median), at checkpoint 100. | A 30-transition identification window from the target context with a known boundary, collected by an exploratory OU policy (not the planner). Fully observed, correctly factored state. In-degree bound = true in-degree. All target versions already in the library. 6 tasks per seed. | Reproduced exactly (seeds 0 and 1). Without any window or boundary, using X3's own online inference while acting: **0.851 (seed 0, 16 tasks) / 0.582 (seed 1, 14 tasks)**, against 0.965 / 0.836 with the window. Without identification: 0.26 / 0.19 (§3.1) |
| P1–P3 | Growth tracks mechanisms, not contexts. Retention is better than every baseline. Composition: NMSE on unseen combinations ≈ NMSE on past contexts. | The same identification protocol. The variables are given. | Not contested on X3's world; the identification dependence applies |
| "causal" | The modules are "causal mechanisms" `s'_j = f_j(pa_j, a, ε)`. | A predictive conditional selected by evidence. It is causal only under causal sufficiency (A1: no hidden common causes), exogenous actions, and positivity / overlap of the parent configurations the planner will use. X3's world satisfies all three by construction. | §3.2 |

---

## 2. Strongest objections (lens)

**O1. Every end-to-end number (retention, composition, planning) passes through a privileged identification protocol.**
`run_main.CtxData` gives the learner, for each evaluated context, 30 transitions that come only from that context
(the learner knows where the boundary is), collected by a fresh OU exploration policy from a random start.
`MechLibrary.identify` then makes a single batch MAP decision per variable, and the planner keeps that assignment
fixed for the whole episode [CODE proposals/X3/proto/run_main.py:41-55 (CtxData), 166, 195-196 (identification + CEM); fml.py:435-470 (identify / predict / adapted_predictor) @2d9815f6c].
- This identification step is not the online latent-cause inference used during training (gate, change point,
  fixed-lag commit). It receives segmentation that the agent would not have when acting.
- The window is generated by an exploratory policy, not by the agent that has to act.
- The window is not charged to the learner in the comparison with "FQI-per-task (3000 labelled transitions)". That
  comparison is therefore not a data-matched zero-shot comparison. X3 says FQI is not data-matched; it does not say
  that its own learner received a privileged window.
- X3's own roadmap lists this protocol as an adversarial target (§7.1).
- It is the lens question "what information made the 0.93 possible". §3.1 removes the information step by step.
- **Outcome (§3.1): the objection is partly answered in X3's favour.** With no window and no boundary, X3's own
  online inference while acting keeps 0.85 of 0.97 (seed 0) and 0.58 of 0.84 (seed 1). The privileged window is
  therefore worth 0.11–0.25, more on the fragmented library. What remains objectionable: the paper reports only the
  privileged protocol, P4 fails without it on seed 1, and the FQI comparison does not charge the window.

**O2. The modules are called "causal mechanisms", but they are selected by predictive evidence, and causality is
only guaranteed by the world's construction.**
- MechWorld has no hidden common causes (A1 = causal sufficiency).
- Its actions come from an exogenous OU process, so action effects are randomised.
- Its exploration covers the parent configurations the planner later uses.
- Under those conditions the per-variable conditional p(s'_j | s_P, a) equals the interventional one once P contains
  the true parents.
- X3 lists F2 (hidden variable), F4 (confounded / collinear parents) and F6 (off-support composition). The only
  partial-observability stress test hides a *parent* (s4), which produces fragmentation. It does not test a hidden
  *common cause* or a state-dependent behaviour policy. Either makes evidence select non-causal parents, and the
  planner then intervenes through them (§3.2).
- Directive §15: "An observational correlation must not be called a verified causal mechanism without justified
  identification assumptions." The proposal should state A1 + exogenous actions + overlap as *the identification
  assumptions*, and should report interventional accuracy separately from predictive accuracy.

**O3. Parent sets are discovered, but the search space is given.**
- VFML does select parent sets: it runs BMA over all 21 state subsets of size ≤ 2 with a ½/½ size prior. §3.1
  measures how well the MAP sets of the saved library match the truth.
- The in-degree bound k = 2 equals the true maximum in-degree of the world: self plus one cross parent.
- Both action dimensions are always inputs, so action parents are never discovered.
- The variables themselves (the factorisation) are given (F13).
- In directive §15's ladder this is close to Level 4: parents unknown, mechanism identity unknown, context
  unobserved and inferred. It is weakened by the in-degree bound being set to the true value, by actions always being
  inputs, and by the variables being given and fully observed.
- §3.1 finds the discovery itself exact: 18 of 18 MAP parent sets are correct.

**O4. Mechanism versioning uses a criterion whose null hypothesis excludes most real non-stationarity.**
- T4 controls false spawns only when the data come from the active, Bayesian-well-specified version.
- Drift, noise-level change, heteroscedasticity and heavy tails all lie outside that null. X3 says so for F1 and F8.
- X3 tested drift only at one slow rate (v0 → v1 → v0 over 5,000 steps). The noise-level case is listed (F8) but not
  run.
- §3.3 measures all three, together with recurrence detection delay, in X3's own well-specified generator.

**O5. The "number of mechanisms" depends on hyper-parameters under misspecification.**
- In the well-specified T4 world the count is exact (18 of 18).
- In MechWorld (tanh mechanisms) the count went from 36 modules for 17 true mechanisms (weak noise prior) to 21
  (a0 = 20, b0 = 0.05), tuned on the dev seed. X3 itself calls this a "misspecification patch, not a guarantee"
  [EMP-ours X3, Appendix B].
- The final 23.3 ± 3.9 for 18 (1.29×) therefore reports the prior as much as the world. The lens question "is the
  learned count close to the true count" has two answers: yes in-class, and "tunable" out of class.

**O6. The planning comparison measures the wrong thing for the transfer claim.**
- The 0.93 compares VFML (with the privileged window) against learners that cannot condition on context at all
  (JointRidge, MLP+replay fine-tuned for 20 steps, TML).
- The informative comparisons are missing: (a) the same VFML with *online* identification from the planner's own
  transitions; (b) an oracle-version upper bound; (c) a "recent-window" model fitted only on the identification
  window plus the library prior.
- (a) and (b) are in §3.1. With 6 tasks per seed (18 in total), the ±0.05 across seeds says little about the task
  distribution.

**O7. Hidden-variable failure is a confounding failure in disguise.** X3 reads the hidden-s₄ result (var-5 version
counts ~3× truth) as fragmentation. Through the causal lens, the same mechanism (a non-observed cause) also biases the
*parent sets* of the observed variables that the hidden variable influences. So predictions under the planner's
interventions are wrong, not merely over-fragmented (§3.2).

---

## 3. Counterexamples and executable checks

Each check reuses X3's code unchanged. Checks where X3 is supported are reported as such.

### 3.1 What makes the zero-shot planning score possible? (`R2-CAUSAL_on_X3_planning.py`, per seed)

Library and tasks:
- Library: X3's own saved seed-0 v2 library (`fml_s0_v2.npz`, 18 versions, state after 100 segments). It is loaded
  read-only; version → true mechanism comes from X3's saved provenance.
- Tasks: (a) X3's exact six checkpoint-100 tasks (same rng seeds, start states and CEM noise), as a reproduction;
  (b) 24 fresh unseen (combination, objective) tasks from an independent rng.
- CEM settings, the oracle (true mean model, same budget), random actions and common random numbers are exactly X3's.

Only the *identification information* is varied:

| protocol | information the agent gets about the new world before / while acting |
|---|---|
| window30 | X3's protocol: 30 clean exploratory transitions from the target context; identify once |
| window10 / window5 | the first 10 / 5 of those transitions |
| passive30 | 30 clean transitions from the target context, but with the actions held at 0 |
| stale | nothing: the versions active at the end of training (silent world change) |
| online_start | no window. The agent knows an episode started. It re-identifies before every step from its own episode transitions |
| online_slide | no window and no boundary knowledge: it identifies from the last 30 transitions, which initially come from the previous world |
| oracle_ids | the true versions (upper bound) |

**Reproduction.** On X3's six tasks the window30 protocol reproduces X3's reported FML returns *exactly*: −10.31,
−38.85, −7.51, −18.20, −6.94, −20.40. Score A is 0.971, which is X3's seed-0 value [EMP-ours].

**Results** (score A = Σ(R − R_rand)/Σ(R_oracle − R_rand); B = median per-task score; id-acc = fraction of
variables whose identified version's majority mechanism is the target's) [EMP-ours]:
- **Seed 0**: X3's saved library, 18 versions; X3's 6 tasks + 10 fresh = 16 tasks.
- **Seed 1**: the library was retrained with X3's exact `run_main` data protocol. It reproduces X3's seed-1 run
  exactly: 27 versions ([3,5,3,5,6,5]), and the six planning returns are identical to X3's. 6 + 8 fresh = 14 tasks.

| protocol | seed 0: X3 tasks A | seed 0: pooled 16, A / B | seed 1: X3 tasks A | seed 1: pooled 14, A / B | id-acc s0 / s1 |
|---|---|---|---|---|---|
| window30 (X3's protocol) | 0.971 | **0.965 / 0.970** | 0.862 | **0.836 / 0.975** | 0.94 / 0.94 |
| oracle_ids (majority-mechanism version) | 0.971 | 0.965 / 0.970 | 0.772 | 0.753 / 0.789 | 0.94* / 1.00 |
| online_start (no window, known episode start, own transitions) | 0.940 | **0.927 / 0.945** | 0.674 | **0.682 / 0.574** | 0.91 / 0.89 |
| **online_observe** (no window, **no boundary**; X3's own online inference — `observe()` with gate, change point, spawn/switch — on a copy of the library while acting) | 0.816 | **0.851 / 0.848** | 0.555 | **0.582 / 0.588** | 0.83 / 0.81 |
| passive30 (window without action excitation) | 0.971 | 0.813 / 0.969 | 0.330 | 0.536 / 0.541 | 0.93 / 0.91 |
| window5 | 0.971 | 0.783 / 0.956 | 0.409 | 0.544 / 0.806 | 0.91 / 0.96 |
| online_slide (no boundary; evaluation-time `identify` on the last 30 transitions, no change point) | 0.128 | 0.292 / 0.531 | 0.759 | 0.518 / 0.150 | 0.50 / 0.71 |
| stale (no identification at all) | 0.064 | **0.257 / 0.122** | 0.295 | **0.193 / −0.070** | 0.33 / 0.32 |

Notes on the table:
- \*Below 1 because the seed-0 library has no separate version for one true mechanism (§3.4).
- The seed-0 online_observe row comes from the supplement script `R2-CAUSAL_on_X3_planning_online.py`, run on
  identical tasks and random numbers. Seed 1 ran it inside the main script.
- Spurious versions created while acting: 1 in 16 episodes (seed 0), 1 in 14 (seed 1).
- In seed 1, oracle_ids is *below* window30. With a fragmented library, the "true" version under majority mapping
  is not always the best predictor; `identify` picks the version that fits.

Parent-set recovery (MAP parent set of each version vs the true parents of its majority mechanism; search space:
all state subsets of size ≤ 2):
- **18 of 18** versions in seed 0, each with posterior weight ≈ 1.0;
- **21 of 27** in seed 1. All 6 errors are surplus fragment versions (of mechanism 2 of variables 1, 3 and 4) whose
  MAP set misses a parent or includes a wrong one.

[EMP-ours]

Reading. What made 0.84–0.97 possible, and what survives its removal:
1. **Some change-point-aware identification is indispensable.** Without identification (stale) the score is
   0.19–0.26. The accumulated mechanisms transfer only through per-world identification.
2. **Removing all privileged information keeps 0.58–0.85.** That means no window, no boundary, and only X3's own
   online inference while acting. This is 70–88% of the window protocol: 0.85 on the clean seed-0 library (18
   versions), 0.58 on the fragmented seed-1 library (27 versions).
   - So the clean exploratory window with a known boundary is worth 0.11–0.25 of normalised return.
   - The worth grows with library fragmentation: more near-duplicate candidates make online identification from
     non-exciting planner data harder.
   - Knowing the episode start alone recovers part of the gap: 0.93 / 0.68.
3. **The window's length and excitation matter.** Five transitions give 0.78 / 0.54 and an unexcited (zero-action)
   window 0.81 / 0.54, against 0.97 / 0.84. Identification needs inputs that excite the differences between
   versions (T3, F9). X3's 30-step OU window supplies that by design.
4. **X3's training-time inference beats the boundary-less evaluation path.** Evaluation-time `identify()` has no
   change point, so a window still containing the previous world's transitions mostly keeps the old versions
   (0.29 / 0.52). X3's training-time inference is change-point aware, detecting a switch within 1–2 steps in §3.3,
   and does better: 0.85 / 0.58.
5. **Net answer to the lens question.** P4 ("≥ 0.8 of oracle on unseen combinations and objectives") holds *only
   with* the privileged window. Without it, it holds on seed 0 (0.85) and fails on seed 1 (0.58). The transfer is
   real, but its size depends on identification data the agent must earn. Caveats:
   - the world has no confounding (§3.2);
   - every target version is already in the library. With a genuinely new version, `identify` has no "new" option,
     and the online learner must spawn and learn the version from scratch.
6. **Parent sets really are discovered** within the given search space (k = 2, actions always inputs, variables
   given and fully observed). Errors appear only in fragment versions.

### 3.2 Causal mechanism or predictive association? (`R2-CAUSAL_on_X3_confounder.py`)

World:
- IMPL-W's independently written causal world (`src/clr/worlds.py`): 6 observed variables, 2 actions, and one hidden
  AR(1) variable h (ρ = 0.95) that drives two observed children.
- Every true observed parent set has size ≤ 2 (X3's bound). Only smooth mechanism types are used.
- **Stationary mechanisms**: 1 true version per variable.
- 2,000 sequential transitions; X3's FML and JointRidge unchanged; 2 seeds.
- R² is of next-state prediction. "do_marginal" permutes each observed column independently, keeping marginal
  support while breaking correlations. "do_uniform" is IMPL-W's do() law. Sensitivity share = the fraction of the
  model's finite-difference sensitivity placed on non-parents.

| world / data regime | learner | versions (truth 6) | vars with a spurious MAP parent | non-parent sensitivity share | R² obs | R² do_marginal | R² do_uniform | do_uniform R², hidden children |
|---|---|---|---|---|---|---|---|---|
| no hidden, X3's OU exploration | FML | 6, 6 | 0, 0 | 0.00, 0.00 | 0.998, 0.995 | 0.995, 0.990 | 0.997, 0.986 | – |
| hidden h, X3's OU exploration | FML | 6, **7** | 1, 1 | 0.050, 0.036 | 0.990, 0.976 | 0.936, 0.890 | 0.950, 0.906 | 0.859, 0.752 |
| hidden h, state-feedback behaviour policy | FML | 6, 6 | **3, 2** | **0.169, 0.127** | 0.820, 0.920 | **0.613, 0.734** | **0.651, 0.781** | **0.025, 0.409** |
| hidden h, interventional data (do on states, p = 0.5) | FML | **7, 8** | 0, 0 | 0.00, 0.00 | 0.974, 0.934 | 0.971, 0.926 | 0.965, 0.910 | 0.900, 0.743 |
| hidden h, behaviour policy | JointRidge | 6, 6 | 3, 2 | 0.170, 0.126 | 0.819, 0.925 | 0.612, 0.741 | 0.649, 0.784 | 0.018, 0.419 |

[EMP-ours; per-seed values listed as seed 0, seed 1. All rows and per-variable MAP parent sets are in the JSON.]

Reading:
1. **X3 is supported in its own conditions.** Without a hidden common cause, its evidence-selected parent sets are
   exactly causal (0 spurious edges, do-R² 0.99, version count exact).
2. **A hidden common cause with X3's exogenous exploration.** The predictive parent set of a confounded child picks
   up its sibling (1 spurious edge per seed). The hidden children lose 0.1–0.2 R² under intervention.
3. **Data from a state-dependent behaviour policy.** This is how an acting agent such as CAM collects data.
   - 2–3 of 6 variables acquire spurious parents.
   - 13–17% of the model's sensitivity is on non-parents.
   - R² under intervention falls 0.14–0.21 below predictive R². For the confounded children it falls to 0.03–0.41.
   - The planner would act through these edges.
   - The same learner trained on interventional data has no spurious edges.
   - JointRidge behaves identically, so this is a property of evidence-based structure selection on observational
     data, not of versioning.
4. **The stationary hidden process is partly read as mechanism change.** FML allocates 1–2 extra versions, all on
   the hidden children (seed 0 var 1; seed 1 vars 0 and 2), although no mechanism ever changes. JointRidge, which
   cannot spawn, keeps 6.

Conclusion:
- "Causal mechanism" is justified only under causal sufficiency, exogenous (randomised) actions and overlap. These
  are exactly MechWorld's properties.
- For an agent learning from its own state-dependent policy, VFML learns predictive associations. Its T6 planning
  bound then does not apply, because ε_j must hold *under the planner's interventions*.
- Interventional data (or invariance tests across contexts, X3 F4) are required before a version is called causal.

### 3.3 Change detection outside T4's null (`R2-CAUSAL_on_X3_change_detection.py`)

Setup:
- X3's own well-specified generator from `check_T4.py`: i.i.d. inputs, versions as random linear functions of the
  learner's feature map, a matched NIG prior.
- J = 4. Only variable 0 is manipulated. 3,000 steps, 3 seeds.
- FML with the v2 rule. RLS with forgetting 0.98 (ForgetRidge) as the tracking reference.

| scenario | true versions of var0 | FML versions of var0 | FML events | NMSE var0 in window | ForgetRidge NMSE |
|---|---|---|---|---|---|
| abrupt A → B → A | 2 | **2, 2, 2** | spawn B after **2 steps**; switch back to archived A after **1 step**; no duplicates | 0.32–0.66 in the first 100 steps after the switch to B; 0.04–0.05 after the return to A | – |
| drift A → B over 500 steps | a continuum (2 end points) | 5, 4, 4 | a chain of 3–4 spawns | during drift 0.09–0.14 | 0.02–0.05 |
| drift over 2,000 steps | continuum | 5, 3, 5 | a chain of 2–4 spawns | during drift 0.03–0.06 | 0.003–0.007 |
| noise σ × 3 on var0 for 1,000 steps (mechanism unchanged) | 1 | **2, 2, 2** | a "noise version" spawned 11–32 steps after the jump; switch back after the jump ends (seed 1: 5 switches) | 0.01–0.06 during | – |
| Student-t₃ noise, same variance | 1 | **1, 1, 1** | none | 0.008–0.011 | – |

[EMP-ours; untouched variables kept exactly 1 version in every run]

Reading:
1. **Supported.** In its own null-plus-abrupt-change regime, X3's change-point-aware rule is excellent: 2-step
   detection, 1-step re-identification of a recurring version, no duplicates. It is also robust to heavy-tailed
   noise. This **supports** T3/T4 and the v2 fix, and it is the strongest change-detection behaviour of all six
   proposals for exact recurrence.
2. **A reliability change creates a mechanism version** in 3 of 3 seeds. The version is a duplicate of the same
   mean function with a different noise scale. It stays in the library (in this run it was not merged, since the
   noise statistics differ), and it is then a candidate in every future identification. Directive §15 step 1
   (observation reliability) is missing here as in X2.
3. **Drift is versioned as a chain.** That adds 2–4 versions per drift episode, versions that will never recur
   (X3's F1/F11 "useless growth"). Tracking error is 3–10× that of a plain forgetting RLS. X3's own drift stress test
   (a slow v0 → v1 → v0 over 5,000 steps) did not reveal this; faster drift does.
4. **Implication for the lens question "learned mechanism count vs true count".** The count is exact only when the
   non-stationarity is a finite set of abrupt, noise-stationary regimes. Each noise episode or drift episode adds
   versions.

### 3.4 Does "learned count = true count" mean the mechanisms were recovered? (`R2-CAUSAL_on_X3_library_audit.py`)

X3's P1 evidence for its final rule is that seed 0 ends with "exactly the number of true mechanisms (18 / 18)". This
audit reads X3's *own* saved provenance for that run (`fml_s0_v2_prov.json`: the transition ids committed to each
final version) together with the deterministic stream.

| variable | final versions | true mechanisms held (transition counts) | recovered as a separate version |
|---|---|---|---|
| 0, 1, 2, 4 | 3 each | one mechanism per version, purity ≥ 0.99 | 3 / 3 each |
| 3 | **2** | version 3:1 holds mechanism 0 (3,400 transitions) **and** mechanism 1 (4,070): purity 0.545 | 2 / 3 |
| 5 | **4** | versions 5:0 (439) and 5:1 (2,451) both hold mechanism 0 | 3 / 3 plus 1 duplicate |

[EMP-ours, from X3's artifacts.]

Distinguishability on the inputs the agent actually visited (NMSE between the two true conditional means):
- the merged pair (variable 3, mechanisms 0 and 1): **0.155**;
- pairs that VFML *did* separate correctly: 0.079 (variable 0, mechanisms 0/1) and 0.077 (variable 1, mechanisms
  0/1).

So the merge is not a Bayes-justified merge of locally indistinguishable versions (X3 F5). It is an
identification / merge error.

Reading:
- The "18 of 18" is a *coincidence of errors*: one wrongly merged pair and one duplicate cancel in the count.
- 17 of 18 mechanisms have their own version. The merged version averages two mechanisms of variable 3 that are
  *more* different than pairs VFML separates elsewhere (X3's T7 failure mode, inside its own library).
- X3's reported purity (0.944 mean) is a transition-weighted average, and it hides this.
- The lens question "is the learned mechanism count close to the true count" must therefore be answered with a
  per-variable assignment metric (ARI / contingency table), not a count. That applies to every proposal, including
  X2 (§3.1 of R2-CAUSAL_on_X2: a count of 3.17 for 3 with purity 0.82).

---

## 4. Most decisive discriminating experiment (pre-registrable)

**"Act-to-identify": closed-loop continual control with online identification, confounded behaviour data and
mixed non-stationarity (E-B4 + E-B6 + E-B10 + §22).**

World (generated by BENCH or IMPL-W, not by X3):
- A factored causal world with per-variable recurring mechanism versions (M ∈ {2, 3}) under sparse shifts at random
  times, mixed with drift episodes and noise-scale episodes.
- One hidden AR(1) common cause.
- The agent's own state-dependent policy produces most of its data: no exploratory identification windows, and no
  boundaries announced.

Protocol:
- After every shift, a new objective (unseen goal × unseen combination) is posed at once.
- The agent must plan from its first step, identifying online from its own transitions.
- Planning budget is identical for all learners (CEM H = 8, pop 128, 3 iterations).

Learners:
- VFML as specified, and VFML with oracle version ids (upper bound);
- TML;
- X2 ForkLACE on a quantised view;
- RLS with forgetting and a sliding-window ridge (analytic recency baselines);
- MLP world model + reservoir replay with online fine-tuning;
- OA (Losse-FTL, IMPL-W's reproduction).

Pre-registered metrics:
- end-to-end normalised return per episode and its time course after each shift;
- identification accuracy vs steps since the shift;
- world-model NMSE observational vs under do() (IMPL-W `interventional_error`);
- versions per variable vs true versions, and versions created by drift and noise episodes;
- return on recurring vs first-seen combinations.

Success criterion for VFML, on ≥ 2 of 3 seeds:
- online end-to-end score ≥ 0.85 × its oracle-ids score;
- ≥ best baseline + 0.15 on recurring combinations;
- versions ≤ 1.5 × true count;
- do-R² ≥ 0.9 × the do-R² of the same learner trained on interventional data.

Refutation:
- below any of these on recurring combinations;
- or a sliding-window ridge within 0.05 of VFML (which would mean that versioning is not what produces the
  transfer).
---

## 5. What is genuinely worth adopting

- **Per-variable latent causes with exact closed-form Bayes factors.** The unit of growth is (variable, version),
  not task or joint context. The growth separation from TML (Σ_j M_j vs ∏_j M_j) is real and theoretically clean
  (T5).
- **Change-point-aware decisions.** X3 found that comparing a sharp old hypothesis with a flexible new one is biased
  towards spawning under segmentation error, and fixed it with an exact change point. I consider this the most
  transferable methodological finding of Round 1 for any growth trigger. X2's block rule has the same weakness
  (R2-CAUSAL_on_X2 §3.1, misaligned case).
- **Time-uniform error control (e-values / Ville) for allocation.** It is the right *type* of guarantee for
  "require repeated evidence or calibrated posterior confidence" (DIRECTIVE §15), once its null is widened
  (§3.3).
- **Reversible merges through an archive.**
- **Storing the world model as the source of truth and treating policies, values and successor features as caches**
  (T8).
- **Honest stress-test reporting**, including its own two implementation flaws found by the T4 check.

What should change before adoption:
- report identification *online* (no window) next to the window protocol;
- add an observation-reliability / noise-scale hypothesis and a drift hypothesis to the decision;
- test hidden common causes and state-dependent behaviour policies;
- state A1 + exogenous actions + overlap as the identification assumptions behind the word "causal".

---

## 6. The 17 questions of DIRECTIVE Part 5 §10

1. **What exactly is preserved?**
   - Per (variable, version, parent set): the NIG sufficient statistics G = Σφφᵀ, h = Σφy, Σy², n.
   - The immutable seeded feature bank (asserted bit-equal on load).
   - The archive of merged-away versions.
   - An untouched version gives a bit-identical predictor (T2) [EMP-ours X3: fresh-process diff 0.0].
2. **What is allowed to change?**
   - The statistics of the version that is currently identified (commits).
   - The set of versions: spawn, or merge into the archive.
   - The active assignment (identification).
   - BMA weights over parent sets inside a version, by evidence.
3. **Which guarantees are mathematical?** T1, T2 (conditional), T3 (under A5), T4 (under Bayesian
   well-specification), T5/T5b, T6 (simulation lemma), T7, T8. These are [THM-ours X3]; THEORY-R2 checks the proofs.
4. **Which are numerical approximations?**
   - T1 holds in floating point only up to summation error (2.5e-15 measured).
   - Cholesky solves of 37×37 systems, with a 1e-8 jitter fallback.
   - The hand-set noise prior (a0 = 20, b0 = 0.05) is a calibration choice, not an approximation, but every count
     result depends on it under misspecification.
5. **Which claims rely on privileged routing?**
   - All end-to-end evaluations (retention, unseen combinations, planning) use `identify()` on a clean,
     boundary-aligned, exploratory 30-transition window from the target context.
   - Without the window: 0.93 / 0.68 with a known episode start, and 0.85 / 0.58 with no boundary using X3's own
     online inference (seeds 0 / 1, §3.1) [EMP-ours].
   - Training itself uses no labels. The `truth` argument only feeds the evaluator's purity counts.
6. **What happens on unseen examples?**
   - Unseen combinations of known versions: NMSE 0.028 vs 0.025 on past contexts [EMP-ours X3].
   - Unseen *inputs* off the parent support (F6): the predictive variance grows, but nothing bounds the error.
   - Unseen *versions* cannot be identified at evaluation time: `identify` has no "new" option.
7. **What happens under contradictory evidence?** A change-point-aware decision: spawn a new version, switch to a
   known one, or stay. Confident contradiction that no known version explains spawns a new version (τ_new = 10 nats).
8. **What happens when a mechanism changes and later returns?**
   - The v2 rule switches back to the archived version without duplicating it in the well-specified world
     (0 duplicates) [EMP-ours X3].
   - Detection delay after the return: 1 step, re-identifying the archived version. Detection of a new version: 2
     steps (§3.3) [EMP-ours].
9. **What happens when representations saturate?** Features are fixed (32 RFF). Misspecification produces
   *fragmentation*, i.e. extra versions (dev seed: 36 for 17 with a weak prior), rather than saturation.
10. **What happens under noisy observations?**
    - Stationary Gaussian noise of known scale (the T4 world): 0 false spawns [EMP-ours X3].
    - Student-t₃ noise: 0 false spawns [EMP-ours].
    - A noise-scale jump with an unchanged mechanism spawns a duplicate "noise version" (3 of 3 seeds) [EMP-ours, §3.3].
11. **What happens after 1,000 or 10,000 task shifts?**
    - Untested: X3 ran 100 shifts.
    - Per-step compute is independent of the number of tasks but linear in the number of versions tested (top-3 + new).
    - Growth beyond the true count was +3 to +5 per 50 shifts in 2 of 3 seeds [EMP-ours X3]. If that is linear, it
      becomes ~60–100 surplus versions after 1,000 shifts [HYP, extrapolation].
12. **What happens when shared representations need to change?**
    - Variables and features are immutable.
    - New features are new hypotheses whose statistics start empty unless the log is replayed (exact backfill).
    - Learned features, i.e. versioned migration (H2), are untested.
13. **Real persistent-memory complexity:**
    - nP · (F² + F + 2) floats per version: 29.6 k for 21 parent sets and F = 37.
    - Times Σ_j M_j versions, plus the archive.
    - nP = C(J, ≤ k) grows polynomially in J with exponent k, and F² is quadratic in the feature count (R2-CAP).
14. **Active computation complexity:**
    - O(J · nP · F²) per step for commits and the gate.
    - Tests: O(J · (K_test + 1) · nP · F³), and the exact change point multiplies this by the window length.
    - Planning: H · pop · iters · J · nP · F per decision.
15. **Can it outperform simple replay?**
    - On X3's world with the privileged window: yes. Past-context NMSE 0.025 vs 0.188 for MLP+replay; planning 0.93 vs
      0.45 [EMP-ours X3].
    - MLP+replay was not given context inference, so the comparison tests "versioning vs no versioning" more than
      "VFML vs the best replay learner".
    - IMPL-W found small-replay MLP world models competitive with the online-world-model baseline on its world
      [EMP-ours IMPL-W, results/worlds/REPORT.md].
16. **Can it generalise to novel combinations?**
    - Of known versions: yes, by construction of per-variable identification [EMP-ours X3].
    - Of known mechanisms placed in new *input* regions (F6), or with new parents: unproven.
17. **Does it truly learn neural parameters?**
    - It learns posterior means of linear read-outs over frozen random features: a two-layer network with a fixed
      hidden layer.
    - These parameters are persistent and do drive prediction and planning. They are not gradient-learned
      representations.

---

## 7. Proposed KB entries

See `reviews/R2/R2-CAUSAL_KB_ENTRIES.md`. The X3-related entries are C-R2CAUSAL-6 … 9, Q-R2CAUSAL-1, 3, 4 and
D-R2CAUSAL-2 … 4.
