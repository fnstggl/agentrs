# Round 5 coordinator decisions (append-only)

- [R5-DEC-1] Tuning budget (Q-IMPLA-1): every arm — baselines and candidates alike — gets exactly 8 hyper-parameter
  configurations, searched on dev seeds only (tuning seeds disjoint from sealed seeds), selection rule declared in the
  manifest before any sealed run. Arms that list 4 configurations plus an extension use the 8 listed; arms with fewer
  than 8 meaningful settings are padded with declared variants, never with sealed-seed information.
- [R5-DEC-2] Query mode and other per-family choices (Q-IMPLA-2): treated like every other hyper-parameter — part of the
  8-configuration grid and selected per family on dev seeds under the same rule for all arms. The selected
  configuration per arm and family is reported; no choice may use family identity at test time beyond what the
  evaluator's Setting grants.
- [R5-DEC-3] Routability prior (D-IMPLA-1 vs ADV-MATH): VCEN is run as delivered by IMPL-A (cross-fitted margin with
  query-mode-corrected priors), plus the routability-off ablation; the disagreement is recorded in kb/disagreements.md
  and resolved by the data, not by the coordinator.
- [R5-DEC-4] Mechanism-first arm: RES-E's MechLearner (with and without the public typed layout) stands in for VMWM's
  change core this phase.
- [R5-DEC-5] certgate base (D-IMPLB-1): `base` ∈ {affine, rf} is an ordinary hyper-parameter inside certgate's 8
  configurations (an RF-ridge base absorbs E-B7's new relation so nothing is ever admitted). Accepted, consistent with
  R5-DEC-2.
- [R5-DEC-6] Per-capability certificate coverage (Q-IMPLB-1): EVAL-P5 may call a learner's `diagnostics(x)` with each
  old capability's fresh inputs at every row, as a read-only purity-checked probe (state digests before/after); the
  capability grouping stays evaluator-side (the learner receives only an unlabeled batch). Results are reported as the
  BC.2 coverage metric; any learner state change during the probe fails the cell.
- [R5-DEC-7] CRISP state (0.7-32 MB, no budget knob) exceeds the 1 MiB screening budget: CRISP runs only on E-B7 and
  E-B3 (not E-B12) and is reported on the bytes-vs-retention Pareto frontier with its measured bytes, never as
  byte-matched.
