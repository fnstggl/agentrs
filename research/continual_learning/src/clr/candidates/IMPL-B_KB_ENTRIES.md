# IMPL-B proposed KB entries (format kb/SCHEMA.md; the coordinator merges)

## claims (kb/claims.md)

- [C-IMPLB-1] CRISP-lite (`clr.candidates.crisp`) with every Round-4 flag at its prototype value reproduces the
  designers' CRISP-0c (`reviews/R3/SYN-WILD/checks/crisp0b.py`, sealed, seal_revert) and ADV-EMP's EV-pool-t100
  (`reviews/R4/checks/ADV-EMP_on_CRISP_poolrule.py`) bitwise: A, B, W and λ identical after every batch on E-B7 calib
  dev seed 3 (200 batches, 6 local blocks, seal at batch 121), E-B7 calib dev seed 6 and E-B3 calib dev seed 6
  (tensor, 120 batches, 0 blocks) — so Round-5 differences between CRISP-lite and the Round-3/4 numbers come from the
  named Round-4 flags, not from the port — [EMP-ours] tests/test_candidates_b.py::test_crisp_*_bitwise (short E-B7
  stream) + IMPL-B scratch runs (in-process, read-only imports of the prototypes).
- [C-IMPLB-2] In this environment (numpy 2.5.4, OpenBLAS, 1 thread) a BLAS product F @ W of the same rows differs in
  the last bits depending on the batch it is computed in (single row vs 2-65-row batches, D from 5 to 1,290), while a
  numpy element-wise multiply + sum over the feature axis is bitwise row-invariant; with BLAS inference an evaluator
  that re-queries in different mixed batches cannot observe bitwise retention even where the function is provably
  unchanged. CRISP-lite's inference uses the row-wise kernels (single vs mixed bitwise in every smoke row) — [EMP-ours]
  IMPL-B scratch check + test_crisp_determinism_no_task_ids_batch_invariance_bytes.
- [C-IMPLB-3] Development observation, not an evaluation: the Round-4 exclusion margin (historical region boxes
  inflated 1.5× in half-width before a new local gate excludes them) removed ADV-EMP's gap counterexample on two dev
  seeds (E-B7, r2 = 1.1, crisp-design: phase-1 forgetting max 0.329 / 0.123 with the prototype flags vs 0.0002 /
  0.0006 with the Round-4 flags; 100% of fresh phase-1 inputs bitwise unchanged) at a cost in phase-2 acquisition
  (0.656 / 0.740 → 0.536 / 0.631; on calib 0.677 / 0.660 → 0.606 / 0.582) — [EMP-ours] in-process, dev seeds 0-1,
  single implementer, crisp/README.md §6.
- [C-IMPLB-4] certgate with an exact RF-ridge base (256 ReLU features, any λ ∈ {1e-3, 1, 10}) makes no admission on
  E-B7 calib dev seed 0 and loses phase 1 (final R² −1.0 / −1.0 / −0.72) while reaching phase-2 0.75-0.77: the RF base
  absorbs the new relation, no prequential residual triggers, and RES-G's Case-1 box-certified features never enter.
  The certified-feature mechanism acts only when the base cannot represent the new relation (RES-G's affine base:
  phase-1 0.956, one exact:case1 admission) — [EMP-ours] in-process, dev seed 0, certgate/README.md §5.
- [C-IMPLB-5] RES-G's `ExpansionLearner.resources()` self-report (75,130 bytes on E-B7 calib dev seed 0) is 13% below
  the evaluator's measurement of its saved state (86,452: evidence-ledger ids / digests and JSON leaves); inside evalx's
  under-report tolerance (16 KiB), so not flagged. certgate reports the evaluator-rule number — [EMP-ours] smoke
  certgate/smoke/eb7-calib-certgate.json, certgate/README.md §2.

- [C-IMPLB-6] Equal saved-state digests do not imply bitwise-equal outputs after a reload: CRISP-lite's first E-B3
  smoke cell (k = 2) passed the evaluator's state-digest check but failed its output check (Fortran-ordered weights
  from scipy `solve_triangular` in the live process, C-ordered after `load_state`; numpy reductions round differently
  on the two layouts). Fixed by normalising every weight to C order; a k = 1 stream cannot reveal it. The evaluator's
  two-part persistence check (digest AND outputs) is what caught it — [EMP-ours] smoke/superseded_pre_layout_fix/,
  test_crisp_fresh_process_save_load_two_outputs.

## open questions (kb/open_questions.md)

- [Q-IMPLB-1] (EVAL) BC.2 per capability: should the evaluator call the learners' `diagnostics(x)` with each old
  capability's fresh inputs at every row (CRISP-lite returns per input: box grade, in_gate, unchanged_since_seal;
  certgate: in evicted-history box)? `clr.evalx` currently never calls `diagnostics`; CRISP-lite's own per-row monitor
  pools all queried inputs (it cannot tell which belong to an old capability).
- [Q-IMPLB-2] Is there an exclusion geometry that removes the gap counterexample without the phase-2 cost of the 0.5
  margin (C-IMPLB-3) — a smaller margin, a coverage envelope per capability, or gating new blocks only on the new
  data's support (ADV-EMP O2's other candidates)? The margin is a named Round-4 change and is not in the R5 grid.
- [Q-IMPLB-3] Does a richer shared family (concat RF, in the R5 grid) rescue CRISP on E-B7 overlap, where the affine
  family cannot fit the phase-1 sub-box trends (DESIGN §8.2 item 5)? Smoke, dev seed 0, affine family: crisp-design
  phase-1 −0.48 / phase-2 0.32 with evalx flags no_acquisition and plasticity_below_fresh; crisp-posthoc100 0.06 / 0.57.

## disagreements (kb/disagreements.md)

- [D-IMPLB-1] certgate's base: the brief says "an exact RF-ridge base"; RES-G's E-B7 arm (the configuration the brief
  points to) uses the affine declared map, and with an RF base the certificate mechanism is inert on E-B7 (C-IMPLB-4).
  IMPL-B put base ∈ {affine, rf} into the 8-configuration grid (R5-DEC-2: per-family choices inside the 8, selected on
  dev seeds) instead of fixing either — open for the coordinator / EVAL-P5.
- [D-IMPLB-2] DESIGN §6 builds CRISP on Component B (`LinearEvidence`: evidence ids, de-duplication, retraction);
  IMPL-B built CRISP-lite on plain float64 statistics like the prototype, so the port is bitwise-checkable against
  CRISP-0c and stores no per-event ledger (G6) — at the price of no evidence-level de-duplication or retraction.
  Status: open (no Round-5 family replays or retracts evidence).
