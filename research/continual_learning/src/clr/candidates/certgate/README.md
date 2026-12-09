# certgate — `clr.candidates.certgate` (IMPL-B, Phase 5 / Round 5)

Implementer: IMPL-B (session 2); designed nothing here and scores nothing (EVAL-P5 runs and scores every arm through
`clr.evalx`). Source arm: RES-G's **certified gated features** (`certzero`) from its E-B7 run
(`experiments/RES-G-EB7/manifest.json`, `results/RES-G-EB7/`, `results/RES-G/eb7/RESULTS_TABLES.md`,
`src/clr/components/NOTES.md` §4). Evidence tags per README rule 5; numbers are [EMP-ours: IMPL-B], dev seeds, not an
evaluation.

## 1. What it is (reused, not re-implemented)

`CertGateLearner` is a thin subclass of `clr.components.learners.ExpansionLearner` with `variant="certzero"`
[CODE src/clr/components/learners.py:52-318@8ec966797]; every learning decision and number is RES-G's code:
- an **exact float64 ridge base** (Component B `LinearEvidence` over the registry features, = joint ridge on the
  current features within float64 tolerance, RES-G H-G7b);
- task-free growth: every `check_every` (160) samples a Component-A admission transaction (`AdmissionTransaction`,
  DIRECTIVE §13 steps 1-7) over seeded random-feature candidates GATED to be exactly zero on the box enclosing every
  row that has left the 320-row window (support certificate `zero_on_box`), the window rows backfilled exactly from
  their raw values — **Case 1** (label `exact:case1-certified-zero+window-backfill`); old-capability gate on a
  128-row probe reservoir; at most 4 admissions.
- Factory: `clr.candidates.certgate:build(public_spec, seed, base=..., **ExpansionLearner kwargs)`.

Check [EMP-ours, test `test_certgate_affine_is_resg_certzero_bitwise`]: with `base="affine"` predictions are bitwise
equal to `clr.components.learners.build(variant="certzero")` on E-B7 calib dev seed 0 (one admission, phase-1 final
0.956, phase-2 0.691, RES-G's self-reported bytes 75,130 = RES-G-EB7 seed 0).

## 2. What IMPL-B added (no change to RES-G's decisions or numerics)

1. **`base`** ∈ {`"affine"`, `"rf"`}: `"affine"` = RES-G-EB7's configuration (the declared initial map [x, 1] only);
   `"rf"` = the affine map plus a dense seeded ReLU random-feature family of `base_width` (default 256) present from
   t = 0 — an **exact RF-ridge base** (the brief's wording). Per R5-DEC-2 the base is an ordinary hyper-parameter of
   the 8-configuration grid (READY), selected per family on dev seeds; no family identity is used.
2. **Time-free provenance** of the base families (RES-G's `affine_family` stamps `time.time()` into a provenance
   string; family ids never depended on it). Two constructions with one seed give bitwise-identical `state_dict`s.
3. **`resources()["persistent_bytes"]`** = the evaluator's measurement rule (`clr.evalx.accounting`) applied to
   `state_dict()`; RES-G's own count is kept as `persistent_bytes_self` / `bytes_breakdown_self`. On E-B7 calib dev
   seed 0: measured 86,452 vs RES-G's 75,130 (the evidence ledger's ids / digests and JSON leaves) [EMP-ours].
4. **`diagnostics(x=None)`**: admitted families with their box certificates; for given inputs, the fraction inside the
   evicted-history box (`inputs_in_evicted_history_box`) and a per-input mask.
5. `observe` / `predict` ignore `task_id`; `end_task` is a no-op (tested: state digest unchanged).
6. `regenerable_bytes: 0` (every parameter is in the state).
7. Not changed: RES-G's inference uses BLAS products, so single-sample and mixed-batch outputs agree within tolerance
   but not bitwise (evalx smoke: no `batch_dependence` flag; `single_vs_mixed` not bitwise). Making it batch-invariant
   would change RES-G's numerics; certgate declares no bitwise-protected unit, so nothing depends on it.

## 3. What the certificate is — and is not

A **box certificate**: each admitted family is exactly 0 (by construction of its gate) on ONE box — the per-coordinate
envelope of every row that has left the window at admission time — so the zero-filled cross-statistics with that
history are exact and the window rows are backfilled exactly (Case 1 of DIRECTIVE §13). It says where the NEW features
are silent. It is **not** a capability certificate: the shared base is refit on all data at every event and moves; on
E-B7 "zero" phase 1 is retained because the exact refit lets the gated features carry the phase-2 relation outside the
history box (RES-G: phase-1 forgetting 0.017 ± 0.056, n = 3 dev seeds), while in "overlap" mode RES-G measured
phase-1 forgetting 1.17 ± 0.38 [EMP-src: RES-G, results/RES-G/eb7/RESULTS_TABLES.md]. No protected unit is declared
to the evaluator (nothing is frozen). One envelope box quickly covers most of a stream's support (E-B3: all blobs), so
gated candidates can only add capacity outside everything seen so far.

## 4. Stored data and bytes (honest accounting)

Raw rows ARE stored: the 320-row window (exact backfill) and the 128-row probe reservoir (old-capability gate), plus
the evidence ledger (one id + digest per event, O(N)). All are in `state_dict()` and in the measured bytes.

## 5. Dev observations with the RF base (not an evaluation)

[EMP-ours: IMPL-B, in-process, dev seed 0] E-B7 calib, `base="rf"` (256 features, λ ∈ {1e-3, 1, 10}): phase-1 final
R² −1.0 / −1.0 / −0.72, phase-2 0.75-0.77, **0 admissions** — the RF base absorbs the phase-2 relation, the prequential
residual never triggers an admission, and certgate reduces to exact RF ridge (which forgets phase 1, RG Thm 3). The
certified-feature mechanism only acts when the base cannot represent the new relation; hence `base` is in the grid.
E-B3 calib, `base="rf"`, λ = 1, 256 / 512 features: trained-task final 0.757 / 0.830, novel 0.695 / 0.722, 1 / 0
admissions.

## 6. Tests, smoke

`tests/test_candidates_b.py` (certgate part): RES-G equivalence (bitwise), certificates falsified 0 times on 512
samples, RF base = joint ridge, determinism + task ids ignored + bytes = evaluator measurement (both bases), in-process
state_dict completeness, fresh-process save/load/continue bitwise (both bases), end-to-end `clr.evalx` run.
Smoke through the evaluator (dev seed 0; E-B7 calib / gap / overlap with `base="affine"`, E-B3 calib with
`base="rf"`): `python -m clr.candidates.crisp.smoke_evalx certgate` → `smoke/*.json`.
