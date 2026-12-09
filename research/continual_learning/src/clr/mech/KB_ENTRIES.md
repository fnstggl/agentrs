# RES-E proposed KB lines (format kb/SCHEMA.md; the coordinator merges them)

All [EMP-ours] lines: dev seeds 0-2 only (no sealed seeds), single team, not independently rerun; raw files under
`results/RES-E/<EXP>/`, tables `results/RES-E/TABLES.md` (generated), report `results/RES-E/REPORT.md`.

## kb/claims.md

- [C-RESE-1] Label-free mechanism versioning (clr.mech.MechLearner) with robust scoring — predictive dof capped at 4,
  change DETECTION on per-row log-LR capped at 4 nats (supermartingale-preserving clip = repeated evidence) and the
  CHOICE among explanations on unclipped evidence, plus a §15 step-1 reliability test — made at most 0.33 false
  spawns per 3000-row run (mean over 3 seeds) in each of 6 no-change scenarios (Gaussian noise at and above the prior
  scale, Student-t(3), Student-t(2.5), heteroscedastic, rough misspecified mechanism); the same code without
  robustness made 2.5 and X3's VFML prototype (end-to-end, published hyper-parameters) 10.2 spawns per run under
  heavy tails, X3 up to 20 under Gaussian noise 4x its tuned prior — [EMP-ours] experiments/RES-E-CAL,
  results/RES-E/CAL (TABLES.md §CAL)
- [C-RESE-2] A noise-scale jump (sd x10 on one output, mechanism unchanged) was classified as an observation-
  reliability event with no version allocated in 3/3 seeds (X3: 3.3 spawns/run); a linear drift between two
  mechanisms produced revisions inside ONE lineage per output in 3/3 seeds (no-robustness variant: 4.3 spawns, 5.7
  lineages; X3: 6.3 spawns); abrupt A->B->A changes were detected in a median 13.3 rows and A was re-activated (no
  duplicate) in 3/3 seeds — [EMP-ours] RES-E-CAL
- [C-RESE-3] Design lesson (tuning seed 100, then confirmed on dev seeds): when per-row evidence is clipped, every
  alternative to a wrong active version saturates the cap, so the clipped score cannot CHOOSE between "new version"
  and "re-use version k"; choosing on clipped scores produced systematic incorrect reuse on E-B4 (purity 0.80, ARI
  0.68 on tuning seed 100), choosing on unclipped evidence after a clipped detection gave purity 1.000 / ARI 0.999 on
  dev seeds; and comparing a noise-scale explanation with a mechanism change must also use unclipped evidence —
  [EMP-ours] tuning record src/clr/mech/PROGRESS.md; dev results RES-E-EB4, RES-E-EB6
- [C-RESE-4] On E-B6 (A->B->C->A->B silent switches; also sparse shifts, 12 phases, heavy-tailed training noise, noisy
  cue) the label-free learner allocated exactly the true number of (output, mechanism) versions in 15/15 runs
  (purity >= 0.999, zero duplicates / incorrect reuse / false discoveries; all 152 silent changes detected within 32
  rows, median 16 = one event) and had the lowest end-to-end prequential MSE (calib 0.067 vs X3 0.195, discounted ridge 0.148, MLP+replay
  0.326, cumulative ridge 0.691; privileged per-regime ridge 0.038) — [EMP-ours] RES-E-EB6
- [C-RESE-5] "Savings" (1 - first-window error after a recurrence / first-window error at first appearance) is a
  misleading recurrence metric across learners: X3 has higher savings than the mechanism learner on E-B6 (0.56 vs
  0.28) only because it learns new regimes more slowly; its absolute first-window error on recurrences is higher
  (0.299 vs 0.191) — [EMP-ours] RES-E-EB6
- [C-RESE-6] On E-B4 (K hidden mechanisms composed across tasks and slots, identities never shown), the learner told
  only the PUBLIC typed layout (slot inputs x_j, cue_j) allocated exactly K versions in 3/3 seeds (K = 6; 10.3 for
  K = 10 in the 200-task preset), purity 1.000, and reached 0.892 / 0.900 / 0.879 R^2 on trained assignments / novel
  compositions / novel slots vs the public-information Bayes predictor 0.943 / 0.951 / 0.947 and vs 0.58-0.62 /
  0.09-0.11 / -0.25..-0.29 for cumulative ridge and MLP+replay; X3 end-to-end fragmented into 128 versions and
  scored < 0. Without the typed layout the learner still discovered which cue belongs to which output, but could not
  transfer a mechanism to a new slot (novel-slot 0.085) — [EMP-ours] RES-E-EB4
- [C-RESE-7] Discovery is not routing: on E-B4 no_cue the learner recovered all K = 6 mechanisms with purity ~1.0 yet
  scored -0.645 on trained assignments (Bayes prior mixture -0.039), because with no per-query evidence it predicts
  with the currently active version (optimal for the next stream sample, E-B6) — the query-time prior over versions
  is a modelling choice the data cannot settle (ROUTING_IMPOSSIBILITY Thm R1) — [EMP-ours] RES-E-EB4
- [C-RESE-8] E-B10 offline proxy, levels reported separately (final R^2 over trained variants, 3 seeds): L1 (privileged:
  declared parents + ids) labelled upper bound 0.934, label-free mech 0.876, MLP+replay 0.891, cumulative ridge 0.856;
  L2 (declared parents, identity only from history) mech 0.569 vs 0.368 / 0.293 (ridge / replay), 25.7 versions for
  25.7 true (variable, mechanism) pairs, ARI 0.985; L3 (unknown parents, exact codes) mech 0.782 BELOW 0.854 / 0.869;
  L4 (noisy codes, hidden confounders) mech 0.612 vs 0.552 / 0.580; L5 (delay, noise, no context, sparse shifts) mech
  0.644 vs 0.549 / 0.498; X3 end-to-end 0.19-0.43 at every level — [EMP-ours] RES-E-EB10 (TABLES.md, REPORT.md §2)
- [C-RESE-9] The E-B10 L3 deficit is a context-ASSOCIATION failure of this learner: it picked the correct context
  chunk for only 0.28 of (variable, run) pairs at L3 (0.44 at L4; E-B9 0.61 with noisy codes, 0.28 with exact codes)
  although an evaluator-side check shows the training pool identifies the true chunk uniquely for 11/18 E-B10 L3
  variables and 18/18 E-B9 variables (results/RES-E/ctx_identifiability.json) — so it is mainly algorithmic
  (over-segmented versions make every chunk look version-constant; exact codes + variance floor make the test pick
  arbitrarily), not a data limit — [EMP-ours] RES-E-EB10, RES-E-EB9
- [C-RESE-10] Learned parent sets vs true parents (E-B10): precision of all learned edges >= 0.93 at every level; edges
  LABELLED causal under A1-A6 + checks C1-C4 (clr.mech.identify) had precision >= 0.985 at every level while their
  recall fell from 0.88 (L1) to 0.42 (L5) as the residual-independence check flagged hidden confounding / delayed
  effects — i.e. the labelling is conservative, not a proof of causal identification — [EMP-ours] RES-E-EB10
- [C-RESE-11] E-B9 (novel compositions, sealed evaluation worlds; noisy codes): zero-shot novel_sealed R^2 mech 0.524
  (per seed 0.345 / 0.682 / 0.546) vs cumulative ridge 0.227, MLP+replay 0.293, X3 end-to-end 0.320, privileged
  oracle-factored 0.969; trained variants mech 0.672 < ridge 0.742 < MLP 0.800. Few-shot (2 public adaptation
  events): cumulative mech copy 0.756 vs fresh mech 0.842 (negative transfer with context); WITHOUT context the
  cumulative copy reached 0.951 after one 20-row event vs 0.825 fresh and 0.361 for cumulative ridge (positive transfer
  by re-activating stored versions) — [EMP-ours] RES-E-EB9
- [C-RESE-12] Interactive E-B10 (seed 0 only, 8 tasks per level, identical CEM budget pop 80 x horizon 8 x iters 3),
  normalised final return mech / ridge WM / MLP+replay WM: L1 0.812 / 0.704 / 0.660; L2 0.727 / 0.241 / 0.247; L3
  0.628 / 0.664 / 0.757; L4 0.680 / 0.823 / 0.990; L5 -0.173 / 0.050 / 0.377 (random -0.144). The label-free library
  helps where the variant is identifiable only from the agent's own action-outcome evidence (L2) and loses where a
  fixed per-task context vector lets a monolithic model condition on the task (L3-L4); at L5 (delayed actions,
  non-Markov [o, a]) its online identification fails — [EMP-ours, 1 seed] RES-E-EB10 control
- [C-RESE-13] Under the independent evaluator clr.evalx (task_free, separate learner process, canaries, mixed and
  single-sample queries) the E-B4 mechanism learner reproduced the in-process final scores to 1.1e-16, raised no
  leakage/canary/audit flag, and a save -> SIGKILL -> fresh process -> load cycle was bitwise exact on 4240 outputs;
  the evaluator flagged plasticity_below_fresh and forgetting_above_L3 — [EMP-ours] RES-E-EVALX,
  results/RES-E/EVALX/crosscheck_summary.json

## kb/open_questions.md

- [Q-RESE-1] Which query-time prior over mechanism versions should a label-free learner use when a query carries no
  evidence about its regime: the stream's current version (right for E-B6 prequential prediction) or the usage
  mixture (Bayes for E-B4 no_cue)? Both are evaluated by current benchmarks; no single learner can be optimal for both
  without knowing the query distribution.
- [Q-RESE-2] How should a label-free learner learn the context-to-variable association (which public context chunk
  announces which variable's mechanism) robustly when its own version segmentation is imperfect? The likelihood-ratio
  test used here fails even when the data identify the association (C-RESE-9); candidates: test the reverse direction
  (chunk -> version predictability), merge versions that share a chunk value before testing, or test on held-out
  compositions. When the variant pool is small the association can also be genuinely unidentifiable (E-B10: 7/18
  variables).
- [Q-RESE-3] Can mechanism SHARING across variables (a mechanism learned on one variable re-used on another) be
  discovered without a declared typed layout (parent-slot alignment), e.g. by permutation-invariant parent encodings?

## kb/disagreements.md

- [D-RESE-1] R2-CAUSAL (X3 well-specified world: Student-t(3) noise of the same variance -> no false spawns) vs
  R2-ROUTE / THEORY-R2 (heavy tails break T4): RES-E-CAL reconciles both — X3's false spawns under heavy tails appear
  when the noise scale is comparable to or larger than its tuned noise prior / approximation error (10.2 spawns per
  3000 rows with sd 0.2; also 20 with Gaussian sd 0.2), not when the noise is small relative to them — reconciled
  (scale-dependent), [EMP-ours] RES-E-CAL
