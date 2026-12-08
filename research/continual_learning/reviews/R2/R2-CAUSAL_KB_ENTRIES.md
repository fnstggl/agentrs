# R2-CAUSAL — proposed KB entries (for the coordinator to merge; format kb/SCHEMA.md)

Evidence pointers are relative to `research/continual_learning/`. All [EMP-ours] entries are single-reviewer results
on CPU 50, 1 thread, and still need an independent rerun.

## kb/claims.md

- [C-R2CAUSAL-1] X2 ForkLACE on a hidden 3-version-per-variable recurring stream (E-B4 style; d = 4, 60 tasks, versions
  partially overlapping):
  - aligned switches, noise 0.1: 3.17 contexts per affected output (truth 3), purity 0.82, recurrence accuracy 0.82
    in the first 20 samples;
  - misaligned switches: 4.67 contexts, 0.83 duplicates, recurrence 0.76;
  - noise 0.3: 4.17 contexts, never-changing outputs fork to 2–5 contexts, recurrence 0.70.

  X2's 0.973 recall (Exp B) holds only for total, block-aligned, two-version switches.
  — [EMP-ours] reviews/R2/checks/R2-CAUSAL_on_X2_recurring.{py,json,out}
- [C-R2CAUSAL-2] X2's greedy "MAP group + one variable" promotion cannot find synergistic mechanisms: for
  y = (sum of 4 inputs) mod 3 with full-support inputs, lace and lace_p stay at chance (0.335, 0 promotions; the MAP
  group is empty), while an order-4 dictionary on the same data reaches 1.000. For a derived count variable,
  LACE / lace_p reach 0.707 / 0.756 against 1.000 for order-1 one-hot ridge.
  — [EMP-ours] reviews/R2/checks/R2-CAUSAL_on_X2_structure_limits.{py,json,out}
- [C-R2CAUSAL-3] (supports X2) With a correlated proxy of a true parent (copy prob ρ = 0.8 / 0.95), LACE's Dirichlet
  evidence selects the true parents in 7 of 7 affected outputs × 3 seeds (do-accuracy 1.000). With a perfect proxy
  (ρ = 1, unidentifiable) do-accuracy drops to 0.76–0.80. Ten decorrelated tasks correct the structure
  retroactively (do-accuracy 1.000), and ForkLACE does not fork on the input-distribution shift.
  — [EMP-ours] reviews/R2/checks/R2-CAUSAL_on_X2_confound.{py,json,out}

- [C-R2CAUSAL-4] X2 ForkLACE treats observation-reliability changes as mechanism changes and averages partial
  changes. Stationary mechanisms with a noise jump 0.02 → 0.35 give 2–4 contexts on every output (truth 1) and
  accuracy 0.963 vs 1.000 for static. One corrupted block every 4th task gives 2–6 contexts. A change of 15% of one
  output's cells is not versioned: changed-cell accuracy 0.28 for fork, 0.29 for static, 0.91 for γ = 0.95 decay.
  For a 40% partial change and for gradual drift, decay also beats fork (var0 0.953 vs 0.868; 0.920 vs 0.795).
  — [EMP-ours] reviews/R2/checks/R2-CAUSAL_on_X2_change_detection.{py,json,out}
- [C-R2CAUSAL-5] On the same multiset of blocks in forward, reversed and shuffled order, plain LACE's counts are
  bitwise identical. ForkLACE's partition into contexts differs in 9 of 24 (output × order) comparisons (spurious
  1–3-block contexts), while the two true regimes are recovered in every order. X2's T1 does not extend to the
  forking learner's mechanisms.
  — [EMP-ours] reviews/R2/checks/R2-CAUSAL_on_X2_order.{py,json,out}
- [C-R2CAUSAL-6] X3 VFML (and JointRidge) on IMPL-W's causal world with one hidden AR(1) common cause, stationary
  mechanisms, 2,000 transitions, 2 seeds:
  - without the confounder: 0 spurious parent edges and do-R² ≈ 0.99, which supports X3 in its own conditions;
  - with the confounder and X3's exogenous OU exploration: 1 spurious edge per seed; the confounded children lose
    0.1–0.2 do-R²;
  - with a state-dependent behaviour policy (an acting agent's own data): 2–3 of 6 variables get spurious parents,
    13–17% of model sensitivity sits on non-parents, and do-R² is 0.14–0.21 below predictive R² (confounded
    children 0.03–0.41);
  - interventional data remove all spurious edges;
  - the stationary hidden process also produced 1–2 spurious versions, all on the confounded children.
  — [EMP-ours] reviews/R2/checks/R2-CAUSAL_on_X3_confounder.{py,json,out}
- [C-R2CAUSAL-7] X3 VFML change detection in X3's own well-specified generator (J = 4, 3 seeds):
  - abrupt A → B → A: detected in 2 steps, re-identified in 1 step, exactly 2 versions (supports X3 T3/T4 and the
    v2 rule);
  - Student-t₃ noise: no false spawns (supports X3);
  - a noise-scale jump (σ × 3) with an unchanged mechanism spawns a duplicate "noise version" in 3 of 3 seeds;
  - linear drift A → B over 500 or 2,000 steps is versioned as a chain of 2–4 extra versions, with tracking NMSE 3–10×
    that of RLS with forgetting 0.98.
  — [EMP-ours] reviews/R2/checks/R2-CAUSAL_on_X3_change_detection.{py,json,out}
- [C-R2CAUSAL-8] X3's zero-shot planning result reproduces exactly: seed 0 from the saved library, seed 1 by
  retraining with X3's protocol (same 27 versions, identical returns). Only the identification information was
  changed; score A, seed 0 (16 tasks) / seed 1 (14 tasks):
  - X3 protocol (clean 30-transition exploratory window): 0.965 / 0.836;
  - no window, known episode start, own transitions: 0.927 / 0.682;
  - no window and no boundary, with X3's own online inference (`observe`) running while acting: 0.851 / 0.582;
  - 5-transition window: 0.783 / 0.544;
  - zero-action window: 0.813 / 0.536;
  - no identification: 0.257 / 0.193.

  The window is worth 0.11–0.25. P4 (≥ 0.8) holds without it on seed 0 only. MAP parent sets are correct for
  18/18 versions (seed 0) and 21/27 (seed 1; all errors in fragment versions).
  — [EMP-ours] reviews/R2/checks/R2-CAUSAL_on_X3_planning{,_online}.py, *_s0/_s1.{json,out}
- [C-R2CAUSAL-9] X3's headline "exactly 18 of 18 versions for 18 true mechanisms" (seed 0, rule v2) is a cancellation
  of errors. X3's own provenance shows:
  - version 3:1 holds two mechanisms of variable 3 (3,400 + 4,070 transitions, purity 0.545);
  - variable 5 has a duplicate version;
  - only 17 of 18 mechanisms have their own version;
  - the merged pair differs by NMSE 0.155 on the visited inputs, more than pairs VFML separated correctly
    (0.077–0.079).

  A count is not a mechanism-recovery metric; per-variable contingency or ARI is needed.
  — [EMP-ours] reviews/R2/checks/R2-CAUSAL_on_X3_library_audit.{py,json,out}

## kb/open_questions.md

- [Q-R2CAUSAL-1] What is the right null hypothesis for mechanism versioning, i.e. what counts as "the mechanism
  changed"? It must exclude:
  - observation-reliability change (noise level, bursts);
  - slow drift;
  - shift of the input distribution;
  - partial changes confined to a subset of cells or inputs.

  The test must still detect genuine regime changes within a bounded delay. Both X2 (per-block fork vs an empty
  model) and X3 (Ville-bounded spawn under Bayesian well-specification) currently treat at least one of these as a
  new mechanism (see C-R2CAUSAL-4/7).
- [Q-R2CAUSAL-2] How should a learner with bounded-order structure search find synergistic (parity-like)
  mechanisms and derived variables? Options: non-greedy search with a budget, additive readouts, learned frozen
  encoders with backfill. And at what ledger cost?

- [Q-R2CAUSAL-3] How should an acting agent obtain identification-quality data (excitation, X3 F9/H5) without a
  privileged exploratory window, and at what cost in return? On X3's world a 5-step or zero-action window loses
  0.15–0.30 of normalised return, and online identification from the planner's own actions loses 0.04–0.25
  (C-R2CAUSAL-8).
- [Q-R2CAUSAL-4] Which identification assumptions must a learned mechanism version satisfy before it may be called
  causal and planned through? Candidates: interventional data, exogenous action noise, invariance of the version
  across environments, absence of hidden common causes. How can an agent test them online? Evidence-selected
  parents are causal in X3's unconfounded world, but not under the agent's own state-dependent policy with a hidden
  common cause (C-R2CAUSAL-6).

## kb/disagreements.md

- [D-R2CAUSAL-1] X2 §7.1: "a commutative, integer-exact fold makes order invariance automatic" vs R2-CAUSAL: this is
  true only for a fixed partition of evidence. ForkLACE's partition (its contexts, i.e. its believed mechanisms) is
  a greedy online decision and is not order-invariant (see C-R2CAUSAL-5) — open
- [D-R2CAUSAL-2] X3: the library holds "causal mechanisms" and its planning bound (T6) holds for every objective vs
  R2-CAUSAL: the modules are evidence-selected predictive conditionals. They are causal only under causal
  sufficiency, exogenous actions and overlap (MechWorld's construction). With a hidden common cause and the agent's
  own state-dependent policy, 2–3 of 6 variables get spurious parents and do-R² falls 0.14–0.21 below predictive
  R², so T6's ε_j (which must hold under the planner's interventions) is not small (C-R2CAUSAL-6) — open
- [D-R2CAUSAL-3] X3 T4/T5: allocation is controlled and the learned count tracks Σ_j M_j vs R2-CAUSAL: the T4 null
  excludes reliability changes and drift. A noise-scale jump spawns a duplicate version (3/3 seeds), and drift is
  versioned as a chain of 2–4 never-recurring versions (C-R2CAUSAL-7). A count equal to the true count is therefore
  evidence of recovery only when non-stationarity consists of abrupt, noise-stationary regimes — open
- [D-R2CAUSAL-4] X3 §6.6–6.7: P1 supported, seed 0 ends with exactly the true number of mechanisms vs R2-CAUSAL: that
  run's library merges two distinguishable mechanisms and duplicates another (C-R2CAUSAL-9). P4 (≥ 0.8 of oracle)
  holds without the privileged identification window on seed 0 (0.85) but not on seed 1 (0.58) (C-R2CAUSAL-8) — open
