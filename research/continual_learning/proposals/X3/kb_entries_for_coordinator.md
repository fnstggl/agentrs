# ARCH-X3 entries for kb/ (for the coordinator to append)

This round's instruction was to write only in `proposals/X3/` and not to read `kb/claims.md`, so these lines are not
appended yet. Format follows `kb/SCHEMA.md`.

## claims
- [C-X3-1] Within a mechanism version, VFML's streaming updates are exactly the batch NIG posterior on the committed transitions: additive sufficient statistics, independent of order and batching — [THM-ours] proposals/X3/PROPOSAL.md App. A T1; numerical check proposals/X3/proto/results/fml_s0_v2_persistence_check.json [EMP-ours]
- [C-X3-2] Context-conditional retention invariant: a mechanism version that receives no commits or merges predicts identically (bitwise, with fixed numerics) at any later time; end-to-end retention error ≤ old error + P(misidentification)·L_max — [THM-ours] PROPOSAL.md T2
- [C-X3-3] Factored identification: misidentification probability ≤ Σ_j (M_j−1)·e^{−η} given per-alternative accumulated Bhattacharyya evidence η, independent of whether the joint mechanism combination was seen before (requires correct version predictives) — [THM-ours] PROPOSAL.md T3
- [C-X3-4] Under Bayesian well-specification, spawning a new version when the change-point Bayes factor of a fresh model against the active version exceeds e^τ has false-spawn probability ≤ e^{−τ} per start time and ≤ N·e^{−τ} expected false spawns over N steps (Ville) — [THM-ours] PROPOSAL.md T4; well-specified empirical check proposals/X3/proto/results/check_T4_v2.json [EMP-ours]
- [C-X3-5] Averaging lemma: a single (perfect-memory) least-squares learner trained on two mechanism regimes converges to their weighted average and keeps error (1−π)²‖f1−f2‖² on regime 1; exact equivalence to joint training on all history is therefore the wrong target under mechanism shift — [THM-ours] PROPOSAL.md T7
- [C-X3-6] Successor features / values are densely invalidated by a single mechanism change (every feature downstream of it changes) and should be derived caches, not the canonical store — [THM-ours] PROPOSAL.md T8
- [C-X3-7] Lower bound: re-predicting Σ_j M_j adversarially chosen mechanism versions to accuracy ε needs ≥ Σ_j M_j log2 P_ε bits; per-mechanism versioning is order-optimal in module count, while task-level mixtures need up to ∏_j M_j modules — [THM-ours] PROPOSAL.md T5/T5b
- [C-X3-8] In the toy MechWorld (6 variables x 3 recurring mechanism versions, 100 sparse task shifts, 3 seeds), VFML (rule v2) retains old contexts (median past-context model NMSE 0.025 vs 0.188 MLP+replay, 0.285 exact JointRidge, 0.377 ForgetRidge, 0.080 task-level mixture) — [EMP-ours] proposals/X3/proto/results/main_tables_v2.md
- [C-X3-9] VFML predicts never-visited combinations of known mechanism versions as well as visited ones (unseen-combo NMSE 0.028 vs past 0.025), while a task-level mixture with the same model class does not (0.297 vs 0.080) — [EMP-ours] main_tables_v2.md
- [C-X3-10] Module growth tracks mechanisms, not tasks: VFML v2 ends with 23.3 ± 3.9 modules (exactly 18 = true count on seed 0) vs 83.3 ± 8.7 for the task-level mixture after 90–92 distinct contexts; residual growth in 2/3 seeds is misspecification-driven — [EMP-ours] main_tables_v2.md, main_curves_v2.png
- [C-X3-11] In a well-specified world (versions drawn from the learner's own model class), VFML v2 allocates exactly one version per mechanism (18/18, 0 duplicate and 0 null spawns for tau in {3,6,10}, 3 seeds) — [EMP-ours] proposals/X3/proto/results/check_T4_v2.json
- [C-X3-12] Expansion tests that compare a sharp old hypothesis with a flexible new one are biased towards growth under change-point (segmentation) error; whole-window tests produced ~55 duplicate versions per run and a step-2 change-point grid ~10-12; exact change-point maximisation removed them — [EMP-ours] PROPOSAL.md 6.3 (check_T4_v1_partial.log, aborted_v2_grid2/)
- [C-X3-13] Zero-shot planning through composed mechanisms (30 unlabelled transitions of the new world) reaches 0.93 ± 0.05 of oracle-MPC return on unseen objective x unseen mechanism-combination tasks at the end of the stream, vs 0.62 for a model-free FQI learner given 3000 reward-labelled transitions of the test task and 0.45 for an MLP world model with replay — [EMP-ours] main_tables_v2.md (18 tasks per checkpoint; 0.73 ± 0.20 at checkpoint 25)
- [C-X3-14] VFML's learned state survives a process restart bit-exactly (max prediction difference 0.0 in a fresh process) and its incremental statistics equal batch statistics to 2.5e-15 relative error — [EMP-ours] proposals/X3/proto/results/fml_s0_v2_persistence_check.json
- [C-X3-15] Predicted failures observed: with a hidden parent, the child's version count explodes (10.7 vs 3 true, v2; 19 in v1) and purity falls to 0.87; with 2-step temporal coarse-graining, unseen-combination error rises ~10x (0.266 vs 0.028); a slow continuous drift did NOT cause runaway growth — [EMP-ours] proposals/X3/proto/results/stress_tables_v2.md, stress_tables_v1.md

## open questions
- [Q-X3-1] How should a library choose between "drift" and "new version" for mechanisms that change continuously? (The prototype's slow-drift stress test did not trigger runaway growth; faster drift is untested.)
- [Q-X3-2] Can latent parents be inferred from version co-switching statistics, before version counts explode under partial observability (hidden stress test)?
- [Q-X3-3] Which robust (tempered or "safe") likelihood makes spawn and merge tests calibrated when the model is misspecified? The prototype needed a hand-set noise prior to stop fragmentation.
- [Q-X3-4] What are the in-degree and recurrence statistics of CAM's real effect data? These decide whether mechanism versioning applies.

## disagreements
- [D-X3-1] Directive Architecture A/D target "equivalence to joint training on all historical samples" vs X3: under mechanism shift that target is provably wrong (T7); the target should be joint training *within each inferred latent cause* — open
- [D-X3-2] SF/GPI as the knowledge store for objective transfer vs X3: SFs are densely invalidated by mechanism shifts (T8); store mechanisms, derive SFs as caches — open
