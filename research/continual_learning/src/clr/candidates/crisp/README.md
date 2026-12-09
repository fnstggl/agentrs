# CRISP-lite — `clr.candidates.crisp` (IMPL-B, Phase 5 / Round 5)

Implementer: IMPL-B (session 2). IMPL-B designed nothing here and scores nothing: EVAL-P5 registers, runs and scores
every arm through `clr.evalx`. Design: `reviews/R3/SYN-WILD/DESIGN.md` (SYN-WILD). Round-4 reviews:
`reviews/R4/ADV-EMP_on_CRISP.md`, `reviews/R4/ADV-CAM_on_CRISP.md`; verdict (`reviews/R4/SUMMARY.md`): proceed only on
E-B7 / E-B3. Every claim below carries an evidence tag (README rule 5); numbers are [EMP-ours: IMPL-B], dev seeds,
single implementer, not an evaluation.

## 1. What is implemented

The operator is **CRISP-0c** — the sealed variant whose E-B7 result held (DESIGN §8.3-8.4): SYN-WILD's prototype
`reviews/R3/SYN-WILD/checks/crisp0b.py` with `mode="sealed", seal_revert=True` [CODE reviews/R3/SYN-WILD/checks/crisp0b.py:34-238@a687526b7].
Per batch: assign points to the region ledger (join / conflict / outside), accumulate exact float64 sufficient
statistics, choose λ by exact log evidence every 8 batches, pool-then-certify, grow a Case-1 local block, seal the
global blocks at the first growth (their weights reverted to the batch start), re-certify the recipient regions.

Two arms differ only in the **pool-vs-isolate decision** (D-SYNWILD-1, unsolved by the design):

| arm | factory | rule |
|---|---|---|
| `crisp-design` | `clr.candidates.crisp:build_design` | the design's rule (DESIGN §1.3 steps 3-5 = CRISP-0c): certificates bind from the first batch (pooled update → certificate check on every certified non-recipient region → anchoring with doubling weights, 13 steps → pinning); grow iff ≥ 4 batch points lie outside every historical region and their misfit both before (prequential) and after the update exceeds 4× the median region-local noise |
| `crisp-posthoc100` | `clr.candidates.crisp:build_posthoc100` | **POST HOC.** ADV-EMP's "EV-pool-t100" [CODE reviews/R4/checks/ADV-EMP_on_CRISP_poolrule.py:66-205@24d3176c5]: no certificate constraint before the first growth (pure pooling = W0), grow iff ≥ 4 outside points and the exact log Bayes factor of the model expanded by the candidate block exceeds **100 nats** — a threshold ADV-EMP read off its dev-seed-6 logs, i.e. chosen after seeing data (ADV-EMP O1). The label "post-hoc" is carried in the factory name, `resources()["rule"]` ("posthoc100 (POST-HOC threshold)"), `diagnostics()["posthoc"] = True`, and READY |

`clr.candidates.crisp:build(public_spec, arm=...)` is the generic factory. Both arms take the same hyper-parameters.

**Port fidelity** [EMP-ours, tests `test_crisp_design_equals_crisp0c_prototype_bitwise`,
`test_crisp_posthoc100_equals_adv_emp_ev_t100_bitwise`]: with every Round-4 flag at its prototype value
(`excl_margin=0, tau_rule="cap", split_calibration=False, eps_abs=0, sig2_abs=1e-12, predict_mode="blas",
solver="prototype"`), A, B, W and λ are **bitwise identical** to the prototypes after every batch — CRISP-0c on E-B7
calib dev seed 3 (200 batches, 6 local blocks, seal at batch 121) and EV-t100 on E-B7 calib dev seed 6 (200 batches)
and E-B3 calib dev seed 6 (tensor, 120 batches, 0 blocks = W0, as ADV-EMP reported) (in-process, the prototypes
imported read-only; scratch scripts, not in the repo; the unit tests repeat it on a short E-B7 stream).

## 2. Round-4 changes (all ON by default; flag, prototype value in brackets)

| source | change | implementation |
|---|---|---|
| ADV-EMP O2 change 1 (gate geometry: "protection is exactly as wide as the boxes") | a new local gate excludes every historical region box **inflated** by (1 + margin) in half-width, so the 1.5× gate dilation stops a margin short of old regions | `excl_margin=0.5` [0]; `_excluded()`; test `test_crisp_inflated_exclusion_boxes` |
| ADV-EMP O2 item 2 / change 2 (G2 invariant false under the τ cap) | a new region's τ = max(1, score of every creating point), never capped, so no creating point lies outside its own box; slack joins still cap τ at `tau_max` = 3 but never shrink a box | `tau_rule="cover"` ["cap"]; test `test_crisp_case1_exactness_and_region_invariant` (every observed row inside a box; A equals a recomputation over a test-only archive; every new block exactly 0 on every earlier row) — the Case-1 recomputation test ADV-EMP asked to add to the library suite |
| ADV-EMP change 2 (G4 split calibration) | centre and scale from the first half (arrival order) of the creating points; τ covers all of them (the held-out half included) | `split_calibration=True` [False]. G4's m/(m+1) bound still needs exchangeability and a score fixed independently of the calibration points; with ≤ 16 creating points per region m ≤ 8, so coverage is MEASURED (monitor), not certified |
| ADV-EMP change 3 (pool-vs-isolate) | the two arms above; the 100-nat rule labelled post hoc; nothing re-tuned by IMPL-B | `rule=` |
| ADV-EMP change 1, BC.2 metric + gap world | per-input box / gate classification (`diagnostics(x)`, for the evaluator's own per-capability BC.2) and a per-row coverage monitor; the E-B7 r2 = 1.1 ("gap") world run as a standing smoke test | §4 below; `smoke_evalx.py` |
| ADV-CAM O1 (silence certifies ε ≈ 0) | absolute band floor ε_k ≥ `eps_abs`, region-noise floor σ_k² ≥ `sig2_abs` | `eps_abs=1e-3` [0], `sig2_abs=1e-8` [1e-12] (target units of E-B7 / E-B3, whose targets are O(1) and noise std 0.02) |
| ADV-CAM O4 (re-certification writes its own validator's reference) | **lineage monitor**: each region keeps its version-0 reference on its version-0 audit points; at every re-certification and every evaluation row the drift of the deployed function against it is measured (`lineage_drift_ratio_max`, `lineage_alarms` = re-certifications with drift > `lineage_tol` × the version-0 band). A monitor only — it blocks nothing (blocking would change the design's operator) | `lineage_tol=1.0`; `resources()["monitor"]`, `log["lineage_alarms"]` |
| ADV-CAM O1 (kind) | regression only; classification raises (Gaussian bands do not carry over to binary outcomes) | `kind` check |
| ADV-EMP O3 (compute) | `max_local=24` local blocks for both rules (A7.3's registered bound; ADV-EMP's guard for EV-pool on E-B7); refused growths counted in `log["would_grow_capped"]` | the design rule had no cap (prototype runs reached ≤ 13 blocks) |
| R2-PROT / DESIGN §1.4 (bitwise needs batch-invariant kernels) | inference with row-wise reductions: single-sample and mixed-batch outputs are bitwise identical (BLAS gemm is not: measured, `test_crisp_determinism_no_task_ids_batch_invariance_bytes`), so the evaluator can observe sealed-region bitwise identity across different query batches | `predict_mode="rowwise"` ["blas"] |

Not applicable at this scope (CAM path rejected as specified; E-B7 / E-B3 only): ADV-CAM changes 1 (region
coordinates = φ_v), 3 (W5 onset path), 4 (projected goal, block-sparse solves, R-tree, id-list specs), 6 (Stage F
row); ADV-EMP change 4 (W4 region merging, incremental certificate checks, E-B8 B8.2 re-test) — not implemented;
the region ledger therefore still grows with batches (ADV-EMP O3: 1.2-1.4 regions per shift on E-B8).

## 3. Deviations from the design (DESIGN §1.3, §6) other than the Round-4 changes

1. **Package path** `src/clr/candidates/crisp/` (DESIGN §6 said `src/clr/crisp/`): IMPL-B's write scope.
2. **Not built on Component B** (`clr.components.evidence.LinearEvidence`, DESIGN §6): plain float64 statistics
   exactly as the prototype, so the port is bitwise-checkable against it and no per-event evidence ledger (O(N) ids and
   digests) is stored — G6 (no raw rows) holds; there are no evidence ids, de-duplication or retraction.
3. **Sealed operator only** (the brief: "operator CRISP-0c, the sealed variant"); no banded arm. Before the seal the
   design rule is banded (certificates bind); after it the global blocks are pinned and local blocks are banded.
4. **W3 / W4 / W5 not implemented** (dormant in-region reservoirs, MDL consolidation, latent-cause coordinate);
   ADV-EMP: "keep banded mode and W3-W5 for later". No QP constrained solve: anchoring + pinning as CRISP-0.
5. **Global family fixed per configuration** (no run-time evidence selection between families): `family` ∈
   {affine, concat} is a hyper-parameter of the 8-configuration grid (R5-DEC-2: per-family choices are ordinary
   hyper-parameters selected on dev seeds); `tensor` (descriptor ⊗ RF from the public `x_layout`) is a separate
   **schema-conditional** arm (E-B3 only), as VCEN's schema arms (R5 PLAN). λ is still chosen by exact log evidence
   over the prototype's grid {1e-4, 1e-2, 1, 100}.
6. **Certificate grades**: closed form for regions whose active blocks are all affine (exact sup bound), otherwise the
   sampled grade on 32 seeded audit points — a monitor (DESIGN G3), not a certificate. No interval / LP grade.
7. **Solver**: `solver="triangular"` (scipy `solve_triangular` on the Cholesky factor) instead of the prototype's
   `np.linalg.solve` on the factor (an LU of a triangular matrix): the same mathematics, different rounding,
   2.3× faster on E-B7 calib (12.5 s → 5.4 s in-process, dev seed 0) [EMP-ours]; on dev seed 0 (E-B7 calib, E-B3
   calib tensor) every decision and score agreed to 3 decimals. `solver="prototype"` is kept and used by the
   equivalence tests.
8. **No `predict_uncertainty`** (optional extension; the evaluator does not use it).
9. Kept prototype quirks (documented, not "fixed", to stay faithful): region target moments `sy, syy` sum over
   outputs when k > 1; `noise_ref() or sigma2(...)` falls back to σ² when the median region noise is exactly 0.0.

## 4. Certificates are BOX certificates; what is reported

A certificate states what holds on a **box of input space**, never that a capability (its input distribution) is
retained (ADV-EMP O2: on E-B7 with r2 = 1.1, 0.4-0.9% of fresh phase-1 inputs fell inside a phase-2 gate although
every certificate held). Grades (`resources()["box_certificates"]`, `diagnostics()`):
- `sealed-bitwise-box`: sealed and no local block active on the region's current box ⇒ the deployed function on the
  whole box equals the pinned global blocks' (DESIGN G1; bitwise under the same kernels);
- `closed-form-box`: every active block affine ⇒ exact sup over the box of |f − f_ref| ≤ ε_k (relative to the last
  certification);
- `sampled-monitor-box`: otherwise — checked on the stored audit points only (also where anchoring acts).

Input-level statement (exact, independent of boxes): after the seal, an input on which no local gate is active has
output = pinned global blocks' output, **bitwise unchanged since the start of the seal batch**
(`unchanged_since_seal`; test `test_crisp_sealed_outputs_outside_gates_unchanged`). Whether it stays so in the future
depends on later gates; inputs inside historical boxes are excluded from every later gate (plus the margin).

`diagnostics(x)` (callable by the evaluator through `learner_proc`'s `diagnostics` op with its own inputs) returns per
input: `grade`, `in_box`, `in_gate`, `unchanged_since_seal` — so the evaluator can compute BC.2 (coverage of each old
capability's fresh inputs) per capability; IMPL-B cannot, the learner does not know which query belongs to which
capability. `resources()["monitor"]`, logged by the evaluator at every evaluation row: fractions of the queries
received since the previous row that are in a certified box (by grade), in a local gate, in both, and unchanged since
the seal; the audit-point band ratio and the lineage drift ratio. Scope: all splits pooled (incl. unseen-region and
novel inputs), duplicates included; a monitor, not a certificate; it is not persistent state and resets each row.

`integrity_manifest()`: before the seal nothing is pinned (no unit); after it the unit `sealed_global_blocks` (block
specs + weights of every global block) — the evaluator recomputes its digest from the saved state every row.

## 5. State, persistence, bytes

**Defect found by the evaluator and fixed (2026-12-09 ~01:20 UTC).** The first E-B3 smoke cell (concat, k = 2) failed
the evaluator's kill-and-restart check with equal state digests but outputs not bitwise: scipy's `solve_triangular`
returns Fortran-ordered weights, a reloaded state is C-ordered, and the same numbers reduce with different rounding on
the two layouts (k = 1, i.e. every E-B7 cell, is layout-free). Fix: every solve returns C order and `rowdot` forces C
order; regression test `test_crisp_fresh_process_save_load_two_outputs` (k = 2, concat and tensor). Superseded smoke
files: `smoke/superseded_pre_layout_fix/` (with a note). Lesson for every learner: equal state bytes do not imply
bitwise-equal outputs unless the in-memory layout after a reload equals the layout before it.

`state_dict()` holds everything that determines future behaviour: configuration, every block's persisted parameters
(random features are drawn once with the prototype's sha256-seeded generator and stored, never regenerated), the
statistics (A as its upper triangle when exactly symmetric — it is, by construction — else full), B, Σy², n, the
deployed weights per block, λ, D_eff, the seal flag and batch, the full region ledger (boxes, moments, region noise,
certificates with reference outputs and affine reference weights, lineage references), the batch counter and the log.
Audit points are regenerated from (seed, region id, version) — deterministic, no RNG state. Tests: in-process
load-and-continue digest equality; save → fresh interpreter → load → predict → continue → predict, bitwise
(`test_crisp_fresh_process_save_load`, both arms, split after the seal). `resources()["persistent_bytes"]` uses the
evaluator's measurement rule on `state_dict()` (equal by test); no raw row is stored (`raw_rows_stored: 0`).
CRISP-lite has no byte-budget knob: bytes grow with local blocks (D_l² per block) and regions.

## 6. Dev-seed development observations (not an evaluation)

[EMP-ours: IMPL-B, in-process unless "smoke"; dev seeds 0-1; E-B7 calib / gap (r2 = 1.1); `crisp-design`]
| flags | world | phase-1 forgetting max (s0 / s1) | fresh phase-1 inputs bitwise unchanged | phase-2 R² (s0 / s1) |
|---|---|---|---|---|
| prototype values (= CRISP-0c) | calib | 0.0002 / 0.0006 | 100% / 100% | 0.677 / 0.660 |
| Round-4 defaults | calib | 0.0002 / 0.0006 | 100% / 100% | 0.606 / 0.582 |
| prototype values (= CRISP-0c) | gap | **0.329 / 0.123** | 99.9% / 99.6% | 0.656 / 0.740 |
| Round-4 defaults | gap | **0.0002 / 0.0006** | 100% / 100% | 0.536 / 0.631 |
| Round-4 without the margin | gap | 0.012 / 1.97 | 99.9% / 99.5% | 0.572 / 0.768 |

Reading (development only): the exclusion margin is what removes ADV-EMP's gap counterexample on these two seeds; it
costs phase-2 acquisition (0.05-0.12 R² here), as do the other Round-4 flags to a smaller degree. The margin is a
named Round-4 change and is therefore NOT in the tuning grid. Smoke runs through the evaluator: `smoke/*.json`,
`smoke/smoke.log` (§7).

## 7. Tests and smoke runs

`tests/test_candidates_b.py` (CRISP part): prototype equivalence (both rules, bitwise), Case-1 exactness + region
invariant (3 configurations incl. E-B3 concat), sealed invariance, inflated exclusion boxes, determinism, task ids /
`end_task` ignored (state digest unchanged), batch invariance, bytes = evaluator measurement, state_dict completeness
(in-process, incl. tensor), fresh-process continuation (both arms), integrity manifest = evaluator recomputation,
refusal of classification / tensor without layout, and one end-to-end `clr.evalx` run per arm.
Smoke: `PYTHONPATH=src taskset -c 98-99 ... python -m clr.candidates.crisp.smoke_evalx` (dev seed 0; E-B7 calib, gap,
overlap; E-B3 calib, concat and tensor) — results in `smoke/`, table in `../IMPL-B_PROGRESS.md`. All 10 crisp cells ran
without failure; every kill-and-restart (mid, final) digest-equal and bitwise; single = mixed bitwise at every row;
purity held; byte self-report = evaluator measurement; on E-B7 the sealed-global-blocks unit unchanged at every check.

## 8. Known limitations (for EVAL-P5 and the reviewers)

- The pool-vs-isolate rule is still the open core (D-SYNWILD-1); the post-hoc rule is a one-shot global switch: after
  the seal every later relation is isolated in local blocks, which generalise only as fresh learners on their gates.
- Bytes on E-B7 calib 0.7-4.5 MB (dev), above the R5 screening budget of 1 MiB; no budget knob.
- Certificate work is O(regions) per batch and the ledger grows with batches; E-B8-scale streams are out of scope.
- The sampled grade is a monitor; only sealed-bitwise and closed-form boxes are certificates, and only for boxes.
- Sealing at the first growth can happen inside phase 1 when the global family misfits old data: smoke E-B7 overlap,
  affine family, crisp-design sealed at batch 11 (evalx flags no_acquisition, plasticity_below_fresh) — the failure
  DESIGN §8.2 item 5 describes; the concat family is in the grid for this reason.
- Heaviest grid point (concat, D_local 256): up to 9 local blocks, D = 2,826, 32 MB state, ≤ 11 s per event on E-B7
  (dev seed 2, in-process).
