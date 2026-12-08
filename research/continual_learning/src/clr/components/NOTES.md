# clr.components — research notes (RES-G, workstream G "analytic and sparse learning", session 2)

Author: RES-G (CPU 48, 1 thread). Scope: shared components every candidate architecture can use (DIRECTIVE Part 5
§13 Component A, §14 Component B, §19 Component G) and the studies of them (solvers, E-B7, Component G probe).
Evidence tags as in README §5. "[EMP-ours]" here = run by RES-G, single team, dev seeds, not independently rerun.
Nothing here is a sealed result.

## 1. What was built (code, tests)

| module | component | what it guarantees, exactly |
|---|---|---|
| `exact_sum.py` | B (bitwise mode) | Every float64 is M 2^E with integer M; sums of products are k 2^-s with integers. `ExactAccumulator` keeps (k, s) as Python ints, so the statistic is a function of the MULTISET of evidence: bitwise identical under any order, chunking, merge tree and add/retract history [THM-ours, elementary; tested]. Reads are correctly rounded. `canonical_cholesky` / `canonical_solve_chol` / `canonical_matmul` use only single IEEE operations + `math.fsum` (exactly rounded, order-free): deterministic functions of the input bits, independent of BLAS/LAPACK build, thread count and batching. `exact_matmul`: correctly rounded EXACT dot products. |
| `evidence.py` | B | `LinearEvidence`: the §14 interface; float64 reference accumulation (tolerance) or exact accumulation (bitwise); evidence-id ledger (replay = no-op; same id + different content = conflict; retraction tombstones the id; `correct` = new version); staged transactions (`propose_update` never changes live predictions; `rollback_update` leaves the committed state bitwise untouched); `merge` (overlap counted once, only if a contribution is retained, otherwise `MergeConflict`); conjugate NIG posterior (natural parameters Λ_n = λI + S, η_n = λ m0 + B, a_n, b_n — all additive), Student-t predictive, `mismatch` (PIT/KS + standardised residual test), `sealing_ready`; persisted W (never re-solved on load; `verify_weights` reports the tolerance difference); `expanded` / `pruned` for admission and exact sub-block pruning; `dependency_manifest`. |
| `registry.py` | A | `FeatureFamily`: immutable content hash over kind, version, input schema, output dim, support certificate, gate, dependencies and the BYTES of persisted parameters (no seed regeneration: R2-NUM on X1 O6 / H1 N4c). `FeatureRegistry`: append-only canonical order, dependency closure, tombstones for retired ids (R2-NUM on X1 O4), retirement only with a `MigrationRecord`, checksummed manifest, checksummed pickle-free save/load that refuses a family whose recomputed hash differs. `HistoryEnvelope` (exact min/max semilattice; retraction never shrinks it, so certificates stay sound), `WindowBuffer` (recent raw rows + envelope of EVICTED rows), `FullArchive`, `ReservoirArchive`. |
| `admission.py` | A | `AdmissionTransaction.run`: the 7 steps of §13 with one JSON record per attempt. Case 1 (provably zero on history): certificate = gate construction (`box_ramp`: output forced to +0.0 on a box) checked against the full-history envelope, or against the envelope of rows that left the window with the window rows backfilled exactly. Case 2: exact backfill from a complete archive (archive consistency checked against the stored old block: bitwise in exact mode), or an explicitly LABELLED approximation (reservoir Horvitz-Thompson, optional PSD repair of the Schur complement, error proxy measured on the known old block), or uncertified zero-fill only when the policy allows it (label `approximate:zero-filled-UNCERTIFIED`). Approximations taint the evidence permanently. Non-PD expansions are rejected. Reject / isolate leave registry and evidence digests unchanged (recorded). |
| `solvers.py` | B (study) | Cholesky, sparse direct (SuperLU), Jacobi-PCG with a true-residual check that RAISES `SolverNotConverged`, block-diagonal with omitted-covariance norms, truncated eigendecomposition, Nyström, Potter square-root RLS, Woodbury (innovation / W = P B; per-sample SM / block; ± re-symmetrisation), incremental QR, Frequent Directions; each labelled exact / exact-to-tol / approximate; long-double-refined reference. |
| `learners.py` | E-B7 | `ExpansionLearner` with 8 reconstruction variants (fixed, zerofill, certzero, backfill, approx, residual, residual_gated, joint); task-free; prequential residual test (step 1); evaluator-compatible (`build`). |
| `sparse_memory.py` | G | `RoutedAnalyticMemory` (H1 routed blocks, canonical batch-invariant routing, lazily allocated cells, persisted W), `HashMapMemory`, `KNNMemory`, `DenseRFRidge`, MLP + replay — each sized from one byte budget by a documented rule. |

Tests: `tests/test_components.py` (27 tests; components A/B, solvers, learner persistence). Among them: bitwise order
and chunk invariance of S, B, W and predictions in exact mode; bitwise batch invariance of predictions; replay
cannot double count; retraction + correction bitwise equal to never-added (exact mode) vs ≤ 1e-12 (float64); merge
associativity bitwise; overlap without retained contributions raises; NIG posterior against closed forms;
tampered state refused; fresh-process load bitwise with a different OpenBLAS thread setting (exact/canonical mode);
Case-1 certified zero blocks equal archive backfill bitwise and leave old predictions bitwise unchanged; window
Case-1 + backfill equals full backfill (≤ 1e-10); tombstones block re-admission; exact sub-block pruning; PCG raises.

## 2. Component A/B design decisions (and why)

- **Two accumulation tiers, never conflated.** float64 BLAS accumulation is the reference (exact in arithmetic,
  tolerance in floating point). The exact integer tier is the protected tier: it turns R2-NUM's "bitwise only under
  canonical order + exactly rounded accumulation + cold solve + canonical dot" [EMP-src R2-NUM on X1 O1] into an
  exact abelian GROUP, so retraction and merge are bitwise too (R2-NUM noted an exactly rounded sum cannot be
  un-added and proposed fixed-point integers over a declared quantisation; the integer representation of the float64
  binary expansion needs no quantisation at all) [THM-ours]. Price: Python big-int arithmetic (≈ 0.06 s for 200
  rows at d = 16 measured in development; O(d^2) interpreter operations per row) — a protected / audit tier.
- **W is persisted** with the statistics in every component (§14; RET-G thread-count finding; R2-NUM on H1 N4b).
- **Frequency weights.** `weight` multiplies a row's contribution (w = how many times it counts); NIG a_n uses Σw/2.
  Precision weights would need a different a_n; not implemented.
- **Uncertainty for admission.** Step 1 of admission uses the NIG predictive one-sided: only residuals LARGER than the
  posterior expects count as "systematic" (over-dispersion of the in-sample predictive is not a trigger). In the
  learners the test is prequential (residual of each event computed before it is observed), so it is out of sample.
- **Case-1 certificates without the archive.** A history envelope is exact, tiny, mergeable and order-invariant
  (a max/min semilattice; Theorem 1 of X1 is about (R^m, +) states and does not cover it — R2-NUM on X1 O2(d)). With a
  gate whose output is exactly +0.0 on a box, "zero on every historical input" is a checked implication
  (envelope ⊆ box), not a hope. The window variant extends this to the realistic situation where the new structure
  is detected only after some of it has already been observed: rows still in the window are backfilled exactly.
- **Dev usefulness on the residual.** Refitting the expanded model on a 160-row dev window measured the size of the
  dev set (133 features on 120 training rows per fold gave negative gains); step 3 now measures the out-of-fold
  fraction of the committed mechanism's residual explained by [candidate, 1].
- **Approximate backfill is guarded twice.** PD check (an inexact expansion can be indefinite: R2-NUM on X1 O5) and
  the old-capability gate. Measured consequences in §4.

## 3. Solver study (results/RES-G/solvers/; manifest experiments/RES-G-SOLVERS, registered; float64)

Full tables: `results/RES-G/solvers/SUMMARY.md` (per condition group, max over seeds; raw rows `rows.jsonl`).
Reference: QR of the augmented system + 4 rounds of iterative refinement with long-double residuals (final
long-double relative residual ≤ ~1e-17 where printed). All [EMP-ours], dev seeds.

| label | solver | worst relW at λ ≥ 1e-2 (all dense conditions) | E-B1 λ = 1e-6 relW (calib d 64 / full d 256) | notes |
|---|---|---|---|---|
| exact | incremental QR | 5.2e-13 | 1.8e-11 / 5.0e-11 | never forms S; most accurate with Potter; O((d+m)d^2) per chunk |
| exact | Potter square-root RLS | 5.3e-13 | 1.8e-11 / 5.0e-11 | per-sample O(d^2); P PSD by construction |
| exact | Woodbury innovation (block or SM, ± sym) | ≤ 1e-11 | 1.8e-11 / 5.0e-11 | float64: symmetrisation irrelevant here (sym err ≤ 7e-16) |
| exact | Cholesky on accumulated S | 2.0e-10 | 9.5e-9 / 3.1e-8 | normal-equation squaring of κ |
| exact | sparse direct (SuperLU) | ≈ Cholesky | 7.8e-9 / 2.8e-8 | on WTA features (density 0.32) 6e-15, half Cholesky's bytes |
| exact | Woodbury W = P B (± sym) | 1.0e-9 | 1.6e-8 / 3.9e-8 | least accurate exact recursion: no self-correction |
| exact-to-tol | Jacobi-PCG, rtol 1e-10 | 9.2e-6 (synth κ 1e10, λ 1e-2) | **1.1e-3 / 7.5e-4** | true residual ≤ 4.6e-11 every time; W error grows like κ·rtol; the a-posteriori bound ‖R‖_F/λ (absolute) was 2.6e-3 at E-B1 λ 1e-6 (not compared with the absolute error here; R2-NUM found it valid but loose); never returned unconverged (non-convergence raises: unit test) |
| approximate | block-diagonal (16) | 1.1 … 5.6 | 1.7 / 3.0 | omitted ‖S_off‖_F/‖S‖_F 0.67-0.91 on dense data; **exact (2.9e-15, omitted 0) on the routed map** |
| approximate | truncated eig / Nyström (d/4) | 2e2 … 4e3 | up to 1.5e7 | (I − VVᵀ)B/λ amplifies by 1/λ (H1 T5); low-energy directions destroyed (E-B1 calib low-E R2 −3039 / −9473 vs reference 1.000) |
| approximate | Frequent Directions (ℓ = d/4) | 0.73-0.86 | 0.77 / 0.74 | shift δ makes it a shrunken (Hebbian-like) solution; bounded but useless for memorisation |

Hypotheses (pre-registered in the manifest): S1 (exact solvers ≤ 1e-8 at λ ≥ 1e-2) **not refuted** (worst 1e-9);
QR / Potter / innovation forms most accurate at λ = 1e-6 — **not refuted**. S2 (P B form least accurate exact
recursion) **not refuted** (it is on par with Cholesky on normal equations, ~3 orders worse than the innovation form).
S3 **not refuted**: PCG never returned above tolerance; its W error reached 1.1e-3 at a true residual of 3.4e-11
(E-B1 calib, λ = 1e-6, κ(A) = 2e8) — "exact-to-tolerance" in the residual is not small error in W. S4 **not
refuted**. E-B1's late low-energy directions (variance 1e-6, λ = 1e-6) are recovered by every exact solver
(low-energy unit-probe R2 = 1.000, same as the reference) and lost by every approximate one; at λ = 1e-2 nobody
recovers them (reference 0.008) — the shrinkage, not the solver, decides [EMP-ours].
Float32: not repeated — E-A1b [EMP-ours, other team, results/E-A1b/RESULTS.md] found the float32 inverse form fails
mainly through loss of symmetry/PD at small λ (ρ = E‖z‖²/λ ≥ 1e6: un-symmetrised block Woodbury fails, symmetrised
survives with 1e-3…1e0 error, per-sample SM without symmetrisation 1e-1…2e1), is fine at λ ≥ 1e-2 (~1e-6), and that
Potter and the information (Cholesky-factor) form are the robust float32 routes; float64 Potter 1.7e-14 at every λ
over 2e5 samples. Our float64 rows agree in direction (Potter / innovation ≫ P B).
Memory: QR and the packed forms need d(d+1)/2 + dm numbers; P-form and S-form need d^2 + dm (as implemented);
sparse direct stores nnz(S) (WTA: 0.32 d^2 + indices).

## 4. E-B7 feature expansion (manifest experiments/RES-G-EB7, registered; clr.evalx; dev seeds 0-2)

Tables: `results/RES-G/eb7/RESULTS_TABLES.md` (mean ± 95% t half-width, n = 3), per-seed values
`results/RES-G/eb7/analysis.json`, raw cells `results/RES-G-EB7/`. Task-free, sealed split (fresh samples) scored;
phase-1 forgetting = mean over the 12 phase-1 capabilities of max(0, best since learned − final). R2 is floored at
−1, so forgetting ≤ 2. Hyper-parameters chosen on tuning seed 100 only (`results/RES-G/eb7_tuning.json`).
Metrics re-derived with the current evalx (`remetric`, metrics.recomputed.json) after EVAL-HARDEN's update.

history_mode "zero" (new relationship exactly zero on all phase-1 inputs):

| arm | phase-1 forgetting (per seed) | phase-1 final R2 | phase-2 final R2 | max bytes | label of admissions |
|---|---|---|---|---|---|
| fixed (affine) | 0.12, 0.52, 0.12 | 0.72 | 0.03 | 28 k | — |
| zerofill | 1.96, 1.96, 1.99 | −1.00 | 0.74 | 182 k | approximate:zero-filled-UNCERTIFIED |
| **certzero** | **0.01, 0.04, 0.00** | **0.95** | **0.76** | **75 k** | exact:case1-certified-zero+window-backfill |
| backfill (dense, archive) | 0.90, 1.74, 0.46 | −0.06 | 0.75 | 336 k | exact:case2-backfill |
| joint retraining | identical to backfill (max rel. output diff ≤ 7.2e-12, not bitwise) | | | 336 k | |
| approx (reservoir 256, gated) | = fixed (never passed the old-capability gate) | 0.72 | 0.03 | 43 k | — |
| approx-ungated | 1.57, 1.96, 1.54 | −0.72 | 0.66 | 85 k | approximate:reservoir(256/2080)+psd-repair |
| residual (dense module) | 1.96, 1.96, 1.85 | −0.95 | 0.75 | 171 k | isolated-module |
| residual_gated | 1.82, 0.00, 0.00 | 0.36 | 0.76 | 171 k | isolated-module |
| MLP + replay (256) | 1.94, 1.92, 1.38 | −0.80 | 0.70 | 215 k | — |

history_mode "overlap" (relationship weakly present in phase 1): no arm keeps phase 1 (best mean forgetting:
residual_gated 0.48 ± 0.75, fixed 0.51, backfill / joint 0.55; certzero 1.17); best phase-2: backfill / joint 0.80.

Hypotheses: H-G7a (certzero keeps phase 1 ≤ 0.02, phase 2 ≥ 0.7, ≤ ½ backfill bytes) **not refuted** (0.017 mean,
but seed 1 = 0.043 and the CI ±0.056 is wide: n = 3 dev seeds). H-G7b **not refuted** (≤ 7.2e-12 relative; backfill
forgets 0.46-1.74 on every seed). H-G7c **not refuted**. H-G7d **refuted as worded**: the gated reservoir arm
committed once (overlap, seed 2, event 10) — while the reservoir still held the complete history (160/160 rows), i.e.
an approximation-labelled admission that was exact in that instance; otherwise it never passed the gate, and
ungated it forgot more than exact backfill (1.69 vs 1.03). H-G7e **refuted** for residual_gated (seed 0: 1.82):
the step-1 test flagged the phase-2 residual at event 130 but no candidate passed the dev gate, so the next clean
checkpoint of the protected base was taken AFTER phase-2 rows had dragged the affine weights; freezing locked that
damage in (seeds 1-2: 0.000). The declared protected unit (base W) was unchanged at every evaluation row on every
seed (evaluator-recomputed digests); the cells carry `integrity_false_report` because the learner self-reported
`digest: None` — a learner reporting bug fixed in code after the run (`learners.py::integrity_manifest`).
H-G7f **not refuted**.

Additional development observations [EMP-ours, seed 100 in-process, `experiments/RES-G-EB7/tune.py` logs]:
- Every reservoir (256 of ≈ 2,080 rows) backfill produced an INDEFINITE expanded statistic (Cholesky failure) on
  every attempt; the PSD repair (lift the Schur-complement eigenvalues below λ to λ) made it solvable, after which the
  old-capability gate rejected every attempt. This reproduces X1's §6.2 / R2-NUM O5 failure in a second code base.
- Between the onset of phase 2 (event 120) and the admission (event 130 / 140) every arm's phase-1 scores drop
  (shared affine weights are dragged); exact arms whose statistics are refit after the admission (certzero) recover
  completely (0.557 → 0.978 on capability phase1_0, seed 100), protected arms that freeze a checkpoint cannot.

## 5. Component G probe (manifest experiments/RES-G-G, registered + 2 deviations; clr.evalx; dev seeds 0-1)

Tables: `results/RES-G/g/RESULTS_TABLES.md`, per-seed `results/RES-G/g/analysis.json`, raw `results/RES-G-G/`.
E-B12 accounting (max persistent bytes over evaluation rows, everything persisted: router / feature / projection
weights included). Budget-sizing rules fixed before the run (`sparse_memory.py` docstring); tuning on seed 100 at
256 KiB (`results/RES-G/g/tuning.json`). Over-budget cells are EXCLUDED at that budget: hashmap EB2-16K (16,456 B),
EB4-16K (16,408 B), EB4-64K (65,560 B) — my capacity rule forgot 8·m bytes of running-mean state.
Persistence (kill → fresh process → load) bitwise in all 80 cells; no batch-dependence flag; 0 router hazards.

E-B2 recall (2,000 random key → class facts, d_key 32, 10 classes; sealed = fresh noisy queries, protected = the
clean stored keys; accuracy, mean of 2 seeds):

| budget | routed analytic (bytes used) | plain hash map | kNN (float32 reservoir) | dense RF ridge | MLP + replay |
|---|---|---|---|---|---|
| 16 KiB | 0.15 (1 cell, D 16) | excluded (+72 B) | 0.16 | 0.16 | 0.15 |
| 64 KiB | 0.24 (8 cells, D 128) | **0.61** sealed / 0.96 protected, **using 22 KB** | 0.33 | 0.24 | 0.24 |
| 256 KiB | 0.64 / 0.77 protected (240 KB, 64 cells, 55 saturated) | 0.61 / 0.96 (22 KB) | **0.79** | 0.34 | 0.39 |
| 1 MiB | 0.76 / 0.98 protected (897 KB, 242 cells) | 0.61 / 0.96 (22 KB) | **1.00** (516 KB, all rows) | 0.58 (D 460) | 0.50 |

E-B4 generalisation (hidden recurring tanh mechanisms; fresh-sample R2; novel compositions in brackets): routed
0.05 / −0.11 / −0.45 at 64 KiB / 256 KiB / 1 MiB (novel ≤ −0.40) — the worst learned memory; dense RF ridge
0.22 / 0.45 / 0.57; MLP + replay 0.42 / 0.56 / 0.63; kNN 0.30 / 0.51 / 0.51; hash map ≤ −0.26. No memory generalised
to novel compositions (all novel finals < 0).

Hypotheses: G1 **not refuted** (hash map or kNN ≥ routed at every admissible budget; routed > dense RF ridge at
256 KiB and 1 MiB, tied at 64 KiB: 0.243 vs 0.235). G2 **not refuted** (routed far below RF ridge and replay at
≥ 256 KiB; it gets WORSE with budget because more cells = less data per cell: H1's "routing fragments data").
G3 **not refuted**: interference across cells is zero by construction (only the written cell's arrays change), but
forgetting is not: 55 of 64 cells saturated (effective rank = b) at 256 KiB, forgetting mean 0.14; at 1 MiB, 18 of
242 saturated, forgetting 0.04.

Collisions / capacity: the hash map stored 1,926 distinct signatures for 2,000 facts (66 overwrite collisions at 16
signature bits) in 22 KB and answered clean keys at 0.96; the routed analytic memory needed ~0.9 MB for 0.98 on clean
keys — about 40× the bytes for the same protected recall, and both are far above the 830 B information content
(2,000 · log2 10 bits). Effective rank of the routed memory = Σ_cells rank(S_cell) = 1,002 / 1,024 at 256 KiB: its
capacity is its feature count D (one stored real per readout parameter per output, H1 T3), and a cell holds ~b facts.

## 6. Reading of the results (RES-G's view; to be challenged)

1. **Exactness and retention are different axes, again — now on an expansion benchmark.** Exact backfill is joint
   training to 7e-12, and joint training on shared dense features is what forgets phase 1 [EMP-ours, E-B7]. The
   retention came from *support locality with a certificate* (Case 1), which also made the archive unnecessary
   (75 k vs 336 k bytes). Component A should therefore prefer families whose activation support is certified against
   history over families that need backfill; backfill is the fallback for structure that genuinely overlaps history,
   where (overlap mode) no arm retained phase 1.
2. **Exact statistics buy recoverability.** Every arm is dragged while the new structure is unrepresented; exact
   evidence that is re-solved after admission recovers (certzero), a frozen protected checkpoint does not
   (residual_gated seed 0). Protection should freeze only states certified clean by the same detector that triggers
   admission — and the detector is then the weakest link. Recommended fix (not run): advance the protected
   checkpoint only at checks with NO systematic residual.
3. **Approximate backfill is not a cheaper exact backfill.** Reservoir estimates made the expanded statistic
   indefinite every time; after repair the gate rejected them; ungated they caused more forgetting than exact
   backfill. Keep "approximate" as a label that permanently taints the evidence (implemented).
4. **Solver choice matters only at small λ, and iterative tolerance is not W accuracy.** For heads with λ ≥ 1e-2 any
   exact float64 route is within 1e-8; at λ = 1e-6 (needed to learn E-B1's late low-energy directions) use QR,
   Potter or the innovation form (5e-11), not Cholesky on S or W = P B (1e-8) and not PCG (1e-3 at residual 4e-11).
   Approximate solvers (block-diagonal unless the support factorises, truncation, Nyström, sketches) destroyed the
   low-energy directions in every case.
5. **Component G as posed does not pay.** At equal bytes the routed analytic memory loses recall to a plain hash map
   (40× fewer bytes for the same clean-key recall) and to kNN, and loses generalisation to dense RF ridge and MLP +
   replay; its one real property is structural non-interference between cells (bitwise, H1 T7) — useful as a
   *protected store*, not as a capacity or generalisation mechanism. This matches H1's own verdict ("structure, not
   dimension, is the lever").
6. **Bitwise tier.** The exact integer accumulator + canonical solve + exact dot give a state that is a function of
   the evidence multiset only, independent of order, batching, merges, retractions and thread count (tested on one
   platform). Two small closure items found on the way: persisted W must be C-contiguous (layout changed the last
   bits after reload), and the router's dot product must be canonical (implemented).

What I could not do: sealed seeds (not briefed); independent rerun (by design another team's job); sparse
co-activation (k-of-D WTA with sparse statistics) as a second Component-G candidate (only in the solver study);
continuous retention monitoring after admission (Q-RESG-2); certzero variants that re-gate families (Q-RESG-1).
Compute used: about 1.3 CPU-hours on CPU 48 (E-B7 ≈ 30 min, G ≈ 30 min + 2 aborted attempts ≈ 2 min, solvers
≈ 3 min, tuning ≈ 3 min, tests/smoke ≈ 10 min).
