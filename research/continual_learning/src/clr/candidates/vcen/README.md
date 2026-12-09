# clr.candidates.vcen — VCEN V0+ and V1 (implemented by IMPL-A; designed by SYN-VCEN; scored by EVAL-P5)

IMPL-A designed neither architecture and does not score it. This package implements the Round-3 design
`reviews/R3/SYN-VCEN/DESIGN.md` (§1, §1.3 operator, §1.4 rungs V0+ and V1, §6.2) **as amended** by its own §9 (A1-A3)
and by Round 4 (`reviews/R4/ADV-MATH_on_VCEN.md`, `reviews/R4/ADV-FAIR_on_VCEN.md`), as an evalx learner. V2-V6 are
not built (R4 verdicts: "proceed with V0+ and V1 only"). Evidence tags as in README rule 5; every number here is
[EMP-ours, dev seed, implementer smoke check, unregistered] and is not a result.

## Factories (evalx `factory(public_spec, **kwargs)`)

| factory | rung | arm |
|---|---|---|
| `clr.candidates.vcen:build_v0p` | V0+ | **main, schema-free** (refuses a `layout` kwarg) |
| `clr.candidates.vcen:build_v1` | V1 | **main, schema-free** (refuses a `layout` kwarg) |
| `clr.candidates.vcen:build_v0p_schema` | V0+ | **SCHEMA-CONDITIONAL** (needs `layout` = the family's `public_info["x_layout"]`) |
| `clr.candidates.vcen:build_v1_schema` | V1 | **SCHEMA-CONDITIONAL** |

The schema-conditional arms use privileged generator structure (ADV-FAIR on VCEN O1): their L4 numbers are
schema-conditional and must be reported as such, with the descriptor-removed controls.

Main kwargs (defaults): `D_rf=256` (ReLU RF width), `rf_scale=1.0`, `a0=1.0`, `b0=1e-2` (NIG noise prior),
`query_mode="independent"|"stream"` (DESIGN §1.3a deployment property; chosen per family by EVAL-P5; ADV-MATH O9 /
ADV-FAIR O1(d) ask for mode-swap diagnostic arms), `accumulation="float64"|"exact"` (canonical mode),
`routability="corrected"|"off"` (`off` = ADV-MATH §5's "rule disabled" ablation arm), `hazard=1/64` (per event),
`beta=0.5`, `tau=10`, `m_p=2`, `L_f=2`, `R_new=8`, `top_k=3`, `eps_r=0.2`, `theta_u=1.0`, `prior_growth=2.0`,
`blocked_keep=16`, `seed`. Schema-conditional only: `layout`, `D_rf_tensor=64`.

## What is built (module map)

| design item | code | reuse |
|---|---|---|
| registry R_0 (DESIGN §1.2, §1.4 V0+): schema-free `[x,1]` + ReLU RF of all columns; declared: affine/RF of the mechanism block, `phi_rf'(x) (x) [e,1]` tensor family, per-slot block families | `substrate.build_registry` | RES-G `FeatureRegistry`, `FeatureFamily`, `affine_family`, `random_family` (3 new family kinds in `VFamily`: `cols_affine`, `cols_relu_rf`, `tensor`) |
| NIG evidence per version, per-family priors Lambda0 = diag(lambda_f), exact type-II ML (9-point grid [1e-10, 1e2], <= 3 sweeps of coordinate ascent) | `substrate.log_marginal`, `select_prior`; `version.FamilyPriorEvidence` | RES-G `LinearEvidence` (ledger, staging, float64/EXACT accumulation, persisted W) |
| canonical (exactly rounded) mode | `accumulation="exact"` | RES-G `ExactLSStats`, `canonical_cholesky`, `canonical_solve_chol`, `canonical_matmul` |
| versions + NIW cue models + sealed snapshots | `version.Version`, `CueNIW` | — |
| V1 operator: sticky HMM over {versions, new}, fixed-lag smoothed commit, belief carried across library changes, stream / independent query prior | `assign.SlotEngine` = subclass of RES-F `clr.routing.routers.Engine` (mode "bayes"): `logT`, `_forward`, `filtered`, `_commit_oldest`, `usage_logprior`, `query_logpost` are RES-F's code, unchanged | RES-F label-free Bayesian router |
| learner, factories, persistence, integrity manifest, diagnostics | `learner.VCENLearner` | `clr.verify` |

## Deviations from the design, and why (each one)

1. **Event-level HMM steps on RES-F's engine.** RES-F's Engine steps per row; VCEN's design decides per event.
   `SlotEngine` keeps RES-F's filter / smoother / carry-over code and makes one window entry per event whose
   log-likelihood vector is the sum over the event's rows. Consequence: units are literally the design's (h = 1/64
   per event, L_f = 2 events, m_p = 2 events; ADV-MATH O1.4 asked for explicit units), and all rows of an event go
   to one version (bench training events are regime-pure).
2. **Transition prior.** RES-F's `logT`: stay 1 - h, switch to each other existing version h(1 - beta)/(K - 1) (uniform,
   not usage-weighted pi(u) as DESIGN step 2 writes), new h beta; new -> new 1 - h. Kept to reuse RES-F unchanged.
3. **"new" = BOCPD run-length mixture (A1)** over `R_new = 8` candidate starts (r = 0 is the prior predictive),
   uniform log-mean-exp, computed prequentially at the event's arrival and stored with the window entry — check 1b's
   construction, not run lengths up to R_max = 256 (cost: one Cholesky per candidate per event). Candidates use the
   current version's lambda_f and an empirical-Bayes noise prior centred on the median noise posterior of the slot
   (a = 2). Candidates' rows are kept as raw inputs (persisted, counted).
4. **A2 / A3.** The drift alternative is removed (A2). The reliability alternative (A3: ablation only) and step (6)
   re-split (V2) are **not built**. Step (5) "capacity" flags are recorded only (V3 admission not built).
5. **Rank growth (step 2) parameters** the design leaves open: theta_u = 1 (mean z^T Lambda_n^-1 z > 1: posterior
   variance of the mean exceeds the noise variance) and "inside the band" = >= 90% of rows inside the two-sided 99%
   Student-t band. Step (2) is applied before (3) and (4) (design order): it also overrides a recurrence target.
6. **Persistence m_p as lookahead.** "new dominates with BF >= e^tau over m_p consecutive committed events" is
   implemented on the fixed-lag window: the oldest event AND the next m_p - 1 window events must each favour new and
   their summed log-BF >= tau. The first event of a new regime is therefore not committed to the current version while
   persistence is checked (ADV-MATH O8: contamination during the detection delay).
7. **Routability = heuristic [HYP], corrected per ADV-MATH O1**, every decision logged (`route_log`, label "HYP
   heuristic (not a theorem)"):
   (i) labelled heuristic; (ii) misrouting bound sqrt(pi_other / pi_new) exp(-D_B) with the query mode's prior
   (independent: usage counts (n_group + 1)/(n_new + 1); stream: equal priors); (iii) D_B from a CROSS-FITTED held-out
   estimate: the candidate's cue rows are split into halves, each half's Gaussian (covariance shrunk toward the
   group's with strength d_c + 2) is scored on the other half against the group's NIW predictive; KL lower bound =
   mean - 1.645 SE; D_B = KL/4 (exact for equal-covariance Gaussians, a heuristic otherwise) — never the plug-in on
   the triggering window; (iv) (R-b) only in stream mode, in events: 1/h >= 10 log(1/eps_r) / D_B^pred per event,
   with D_B^pred cross-fitted the same way; (v) a blocked spawn commits the event to the current version, keeps its
   raw rows in a bounded buffer (`blocked_keep` = 16 events, version-tagged, counted) and counts a potential TX 2.8
   event; buffered events whose cue is better explained by a later candidate join it (raising its usage) and, if it
   spawns, are moved by EXACT retraction from the absorbing version (RES-G `LinearEvidence.retract`).
8. **Cue groups (ADV-MATH O2).** A version admitted only through (R-b) joins the cue group of its nearest version: both
   use the pooled NIW cue model, so cue evidence cannot route between versions whose cue laws were never shown to
   differ ("cue-law equality test before cue evidence is used").
9. **Inference view of the pending window (not in the design).** With L_f = 2, the last 2 events are uncommitted at any
   evaluation; on E-B4 (4 events per task) that is half of a just-trained task. Prediction adds each pending event
   provisionally to its filtered-MAP version (or to one provisional new version, which then receives the posterior
   mass of the "new" state). No state changes (cached until the next event; recomputed bit-identically after a reload).
   Otherwise the query posterior drops the "new" state. Top-k_r = 3 with exact zeros as designed.
10. **Prior epochs.** Type-II ML runs when a version's evidence weight has doubled since its last selection
    (`prior_growth = 2`) instead of at every solve epoch (54 Choleskys per selection); W is re-solved at every commit.
    Coordinate ascent always starts at lambda = 0.1, so the selected prior is a function of the statistics at the
    epoch only (G0+.2), not of the path.
11. **Snapshots** store (W_seal, lambda_vec) + `clr.verify.tree_digest`; each is declared in `integrity_manifest`
    (keys into the saved state, digests computed exactly as the evaluator recomputes them). No ClosureManifest
    environment items (the evaluator recomputes from the saved state). They are stored objects, not the served
    predictor (ADV-MATH O4); recoverability from them needs a selection budget (not claimed).
12. **Noise prior (a0, b0).** Not fixed by the design; ADV-MATH O7 shows b0 governs low-energy recovery. Default b0 =
    1e-2; the tuning grid includes 1e-6. Observed [EMP-ours, dev s0]: with b0 = 1e-6 small V1 versions select lambda
    -> 3e-6 and overfit (E-B4, routability off: final -0.86); E-B1 low-energy recovery needs b0 <= ~1e-6 (V0+
    unit-probe 1.000 at b0 = 1e-6).
13. **Schema-conditional arm uses only the layout string**: E-B9 `ctx` is the cue of every slot (not split per
    variable: ADV-FAIR O1(c)); the declared cue block is the slot cue, else `ctx`, else `e`. No history-block parsing
    (no V0+/V1-runnable family declares one; E-B10 needs the planner, not built). No cue-aware V0+ (B-RF-L is
    EVAL-P5's baseline, ADV-FAIR O2).
14. **Canonical mode scope.** `accumulation="exact"` makes statistics, W and predictions bitwise (order/chunk/batch
    invariant; tested). Routing hypotheses, BOCPD candidates and the cue models stay float64 LAPACK, and log/lgamma/exp
    are libm (ADV-MATH O6): V1 decisions are deterministic for a fixed environment, not BLAS-independent. Python big
    integers make it an audit mode (small D only).
15. **Evidence ids** are the event counter (`e<n>`), so repeated presentations count as for every other learner.
16. **`route()`** returns one integer per query (the evaluator's interface expects shape (n,)): per-slot MAP version
    uids encoded in mixed radix; `route_slots()` gives (n, n_slots).

## Guarantees implemented, with scope (see DESIGN §2 as narrowed by ADV-MATH §4)

G0.1 objective-level ridge/NIG optimum per version on its assigned multiset (float64 tolerance); G0+.1 bitwise in
canonical mode for statistics, W and predictions (tested: event-order permutation and single-vs-batch); G1.1 the
partition is order-dependent (any online partitioner); G1.2 evidence ids never counted twice, exact retraction
(bitwise in exact mode); G1.3 snapshot integrity (family A for a STORED object). Nothing per-task on fresh samples,
no correct routing, no correct allocation is claimed. Never "zero forgetting".

## Tests and dev smoke checks

`tests/test_candidates_a.py` (VCEN part): layouts parse; main factories refuse layouts; NIG log marginal = brute-force
multivariate-t (<= 1e-9); low-energy direction recovered (V0+, b0 = 1e-9); exact-mode bitwise order and batch
invariance; determinism and task ids / `end_task` ignored (state digest identical) and inference never mutates the
state; V1 versions an ABAB stream (2-3 versions, >= 1 recurrence) and keeps 1 version on a stationary one; fresh-process
save -> load -> predict -> continue bitwise (V1 and V0+); state_dict completeness (reloaded learner continues with an
identical state digest; other config refused); integrity digests equal the evaluator's recomputation and a 1-ulp
snapshot tamper changes them; one end-to-end `clr.evalx` run (separate learner process, kill/restart bitwise).

Smoke runs (dev seed 0, unregistered, `python -m clr.candidates.vcen.smoke`, outputs `smoke_out/*.json`, evaluator
with kill/restart at the final row; table `smoke_out/SUMMARY.md`) [EMP-ours, dev s0]: E-B4 calib V1 (schema-free,
independent) final 0.602, forgetting mean 0.061 / worst 0.156 vs V0+ 0.345 / 0.159 / 0.390; E-B6 calib V1 (stream)
current-regime 0.964 vs V0+ 0.357; restart bitwise in all four cells; state files 0.38-3.5 MB (V1 E-B4: 3.5 MB —
dense per-version statistics, DESIGN §3.3's byte warning). In-process re-checks of the routability rule and of E-B1:
`smoke_out/devcheck.log` (script `devcheck.sh`).
