# ADV-FAIR on VCEN (SYN-VCEN) — pre-registration, matched budgets, privileged information, baselines, leakage

Round 4 adversarial review, session 2. Reviewer ADV-FAIR (authored no design or proposal). CPU 52, 1 thread.
Design reviewed: `reviews/R3/SYN-VCEN/DESIGN.md`, frozen predictions `PREDICTIONS_FROZEN.md`, checks in
`reviews/R3/SYN-VCEN/checks/` (commit `63ce9cd1f`). Executable checks: `reviews/R4/checks/ADV-FAIR_on_VCEN_*` and the
shared E-B6 baseline `ADV-FAIR_on_REX_discount_eb6.*`. All runs are dev seeds 0–2 (tuning seed 100) through BENCH's
in-process harness `clr.bench.calibrate`, not the independent evaluator, not sealed seeds [EMP-ours, dev].

## 1. Restatement (faithful)

VCEN stores knowledge as **versioned local mechanisms**: per output slot, a library of exact Normal–Inverse-Gamma
linear models over an append-only, content-hashed feature registry; a six-step assignment operator (reliability /
rank growth / recurrence / new regime / capacity flag / re-split) routes each batch's evidence; query-time routing is a
conjugate posterior from cue/context/history columns and usage or a stream filter. The ladder V0 → V0+ (declared
schema registry incl. tensor and per-slot families, per-family type-II-ML priors) → V1 (versions + generative routing
+ sealed snapshots) → V2 (learned routing) → V3 (feature admission with exact backfill) → V4–V6 (protected residuals,
consolidation, renewable capacity). It predicts V0+ and V1 carry the gains, V2 is marginal, V4–V6 are not worth their
complexity, and — its "most uncomfortable prediction" — replay beats every VCEN rung at matched memory without a
declared schema (P12.2). Falsifiers: F1 (no advantage on 5 favoured tests), F2 (schema-matched replay B-RP-L matches
it), F3 (false spawns), F4 (leak), F5 (integrity).

## 2. Pre-registration audit

**Hash.** `sha256(PREDICTIONS_FROZEN.md)` = `99eeaa6b103b56f550c09119590afa8506cf48dd38f72e93589f946c5046c2d2` = stated =
git HEAD blob; DESIGN §5 is identical to the frozen file except a trailing separator line [EMP-ours,
`checks/ADV-FAIR_on_VCEN_prereg.{py,out,json}`]. One commit touches the file (`63ce9cd1f`, 23:09:48Z), the same one
that adds the checks and §9, so git gives no independent pre-data timestamp; mtimes are consistent (freeze
23:03:22Z, first check output 23:05:28Z). No bench family was run by the team before or after the freeze.

**Post-hoc amendments.** A1–A3 (§9, after the team's own synthetic checks) change the operator the predictions are
about: "new" must be a BOCPD run-length mixture, the drift alternative is removed from V1–V5, the reliability
alternative becomes an ablation. §5 is unchanged, so every V1+ prediction (P2.2, P4.3, P6.2, F3 …) now refers to a
four-way operator, not DIRECTIVE §15's six-way one. §6.1 adds `clr.mech` (appeared after the freeze). Both are
disclosed; Round 5 must record them as deviations in the manifests.

**Unfalsifiable, conditional or trivially satisfied predictions.**
- P1.3: refuted only by "≥ 2 versions **and** a loss > 0.01" — extra versions alone never refute "exactly 1 version".
- P4.8, first half ("B-RP-L closes ≥ 50% of the gap"): no refutation criterion.
- P5.4, declared half: conditional on BENCH adding an E-B5 layout (Q-SYNVCEN-1) that does not exist.
- NW2, NW3, NW4 (null effects of V4, V5, V6): those rungs are built only if gates G-V4/G-V5/G-V6 open, else "beyond a
  minimal prototype" never — the null predictions are then self-fulfilling. Report them as *untested* unless built.
- P6.3 (≤ 0.10 on other regimes): satisfied by any current-regime tracker (discounted ridge −0.72, REX-C −0.73).
- Negative predictions P2.3, P8.4, P12.2, P12.4, P12.5 are supported by any weak implementation; P4.7/P5.5 are leak
  controls. None may be tallied as VCEN successes.
- **Decision rule.** Support allows a lower bound down to θ − 0.02, refutation needs the upper bound below θ, with 5
  sealed seeds (t₄ = 2.776) and no power analysis; REX registers ≥ 10. F1 is judged on "the best VCEN rung" over up to
  5 rungs × 2 arms per test — a multiplicity that makes F1 almost unreachable. Fix the rung per test in advance.

## 3. Strongest objections (executable)

**O1 — The declared arm encodes the generators' function class, not just column roles (privileged structure).**
The `x_layout` strings only name blocks (`[x(4), e(6)]`, `[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]`,
`[s(6), a(2), ctx(18)]`). VCEN additionally uses: (a) the **bilinear** family φ_rf′(x) ⊗ [e, 1] on E-B3/E-B8, whose
targets are f = Σ c_m g_m(x) with e = Pc, P orthogonal, i.e. exactly eᵀP g(x) [CODE src/clr/bench/eb03_protected_gen.py:1-30,
eb08_long_horizon.py:1-30 @f651f7eba]; (b) the slot map x_j, cue_j → y_j of E-B4; (c) a per-variable 3-d split
of E-B9's ctx (code_dim = 3 is in `clr.worlds`, not in the layout), whose codes the generator itself calls "a
privileged cue: it identifies the mechanism exactly"; (d) the query mode (stream vs independent) per family, i.e. the
evaluator's query protocol. Static exact ridges given only that structure — no versions, no routing, no NIG, one λ
from a 3-point grid (`checks/ADV-FAIR_on_VCEN_declared_static.{py,out}`):
- **E-B8 h1000** (P8.1): plain tensor ridge, D′ = 64, 9.85 MB: final **0.925 ± 0.034** (P8.1 ≥ 0.90), acq_new_mech
  0.727 (≥ 0.60), acq_novel 0.896 (≥ 0.90), late 0.918 ≥ early 0.883; B-RF 0.792. P8.1 is met (one sub-claim at the
  margin) by the declared structure alone.
- **E-B4** (P4.1): per-slot static ridge on [x_j, cue_j] at **267 KB** (VCEN's own estimate is ≈ 0.25–0.36 MB):
  novel_comp **0.617 ± 0.112** (P4.1 ≥ 0.55; B-RF 0.069, B-RP 0.067), final 0.646; at 1.69 MB novel_comp 0.732,
  final 0.744. The novel-composition half of P4.1 is the declared factorisation.
- **E-B3** (P3.1): plain tensor ridge reaches fresh 0.892, boundary 0.736, unseen 0.485, novel 0.600 — **below** the
  P3.1 thresholds (0.93 / 0.85 / 0.55 / 0.75). Here the structure is not sufficient; P3.1 is a real test of VCEN's
  priors.
Consequence: P3.1, P4.1, P8.1, P9.1 are labelled L4 ("cumulative intelligence"), but on E-B4/E-B8 they are reached by a
generator-shaped static prior. They must be reported as **schema-conditional**; L4 evidence is the schema-free arm plus
descriptor-removed controls. E-B4 no_cue (P4.7) and E-B9 no_context (P9.4) are registered; **VCEN registers none
for E-B3 and E-B8** (E-B3's generator already offers descriptor = "none") — add descriptor-none / shuffled-e arms.

**O2 — The comparators that would isolate versioning are missing or strawmen.**
- **P4.4** ("V1 − V0+ ≥ 0.15: versioning carries E-B4"): by §1.4 / §3.3 (D_j = 4 + 48 over x_j) V0+'s E-B4 registry has
  no cue family — the cue enters only through V1's cue model. P4.4 therefore measures "cue vs no cue". The per-slot
  ridge above (cue as input, no versions) is the fair substrate; versioning has to beat 0.646 / 0.617 at equal bytes.
- **B-RP-L** (the F2 fairness arm) is under-specified and unimplemented (REQUESTS.md: open). Unspecified: whether
  per-slot sub-networks receive cue_j (cue_j is neither `e` nor `ctx` in VCEN's own block typology, yet including it
  moves a static ridge's novel_comp from 0.07 to 0.62–0.73); width/depth and byte budget; buffer size; E-B9's
  per-variable ctx split (VCEN gets it, the layout does not); E-B10 history block; tuning grid. It exists only where
  a layout exists, so F2 can be evaluated on 3 of its 5 tests (E-B6 and E-B7 have none) and then needs all 3.
- **E-B6**: P6.1/P6.4 compare with γ = 1 ridge (0.234) and replay (0.730); the registered E-B6 manifest and DIRECTIVE
  §25 require discounted ridge. Byte-matched discounted RF ridge (γ 0.995 tuned on seed 100, 8 configs): current-regime
  final **0.976 ± 0.030**, same-regime old phases **0.975 ± 0.036**, sparse final **0.978 ± 0.010**, savings −0.62
  (`checks/ADV-FAIR_on_REX_discount_eb6.out`). It meets P6.1's final and old-phase thresholds and P6.4's final; only
  savings ≥ 0.60 discriminates.

**O3 — Budgets: only E-B12 is matched, and VCEN's own E-B12 feasibility omits terms of its own formula.**
- §27 asks for matched memory, training and inference compute. Outside E-B12, VCEN compares with 1,000-row replay
  (0.24–0.39 MB) and 2.1 MB RF ridge while its statistics are (its §3.3) 1.9× (E-B6), 2.3× (E-B9), 17× (E-B4
  schema-free), 54× (E-B8 h1000) and 106× (E-B8 h10000) the replay bytes. There is no compute-matching or compute-
  reporting rule (only E-B10's planning budget); E-B8 h10000 is estimated at 15–30 min per cell vs 78 s for replay.
- `checks/ADV-FAIR_on_VCEN_bytes.{py,out}`: §3.3 item 2's limits "D_j ≤ 20 / 52 / 113 / 234 at 64 KB / 256 KB / 1 MB /
  4 MB" reproduce only from version statistics (versions-only: 20 / 49 / 109 / 230). Adding the pending windows and
  stream filters that §3.2 itself counts (36,864 B each on E-B4) gives **0 / 40 / 105 / 227**: V1-declared is
  infeasible at 64 KB, so P12.1's 64 KB clause cannot be tested as configured. With D_j = 52 (the §3.3 E-B4 row) the
  formula gives 357 KB, above the 341 KB replay it is compared with. The ledger ("~100 B per transaction") grows with
  events if absorbs are logged (66 KB on E-B4), which the growth law does not state.
- Tuning: ≤ 4 configurations for everyone (good), but V0+ also runs an in-run type-II-ML search (9-point grid per
  family, ≤ 3 sweeps, every solve epoch) while B-RF gets 3 λ values. P1.1 / NW5 then measure prior selection; give
  B-RF the same evidence-optimal λ.

**Evaluation leakage.** None found in the learner path: no task ids, boundaries, `end_task`, evaluator windows or
batch-mates; `private["slot_mech_pairs"]` is used only for scoring (P4.3); ORACLE is diagnostic; leak controls P4.7 /
P5.5 are registered. The query-mode switch (O1d) is the one evaluator-protocol input; its swap diagnostic (P5.7) is
registered only on E-B5 missing — add it on E-B6, VCEN's headline revision test.

## 4. Guarantees that survive, with scope

- Exact cumulative NIG evidence per version (L2): float64 tolerance (bitwise only in canonical mode); a function of
  the version's assigned evidence, so per-capability retention depends on assignment, not on algebra.
- Sealed snapshots (G1.3): bitwise for the stored W^seal under an identical environment; protection of a **finite
  set of parameters**, not of capabilities; nothing is claimed for re-assigned evidence.
- V3 Case-1 region guarantee: exact only on the certified envelope; Case 2 needs the full archive (linear in N).
- The routing bounds are information-theoretic lower bounds (RI), not guarantees of VCEN's routing.
- No guarantee is end-to-end under misrouting; the declared-arm results are conditional on the declared structure.

## 5. Minimal decisive experiment (Round 5): VCEN vs REX vs MLP+replay at matched total memory

E-B4 calib and E-B9 calib, budgets 256 KB and 1 MB, bytes = serialized state needed for a bitwise resume
(statistics, cue models, snapshots, filters, windows, ledger), measured identically by the evaluator for every arm;
CPU reported. Arms: V1-declared, V1-schema-free, **B-RF-L** (static per-slot exact ridge on [x_j, cue_j] / per-variable
[s, a, ctx_v]), **B-RP-L** (per-slot MLPs on the same blocks + byte-matched replay), REX-0, MLP+replay; no_cue /
no_context controls. 10 sealed seeds shared with REX's runs; ≤ 4 configs per arm on tuning seeds; rung and arm fixed
per test. **Success (VCEN's operator adds value):** at both budgets, paired V1-declared − max(B-RF-L, B-RP-L) ≥ +0.05
on final_mean with CI lower bound > 0, and novel_comp / novel_zero_shot not lower (CI lower > −0.02); V1-schema-free ≥
REX-0 − 0.02. **Refutation (F2):** paired CI of V1-declared − max(B-RF-L, B-RP-L) entirely below +0.05 at both
budgets → adopt "REX + declared per-slot exact readout" instead. Plus E-B6: V1 savings − max(REX-C, discounted ridge)
savings, CI lower > 0.

## 6. Verdict

**Proceed with named changes — V0+ and V1 only (V3 only for E-B7); V2 as gated; do not build V4–V6.** Before Phase 5:
(1) specify B-RP-L and add B-RF-L exactly (cue/ctx inputs, widths, bytes, buffer, grid) and implement them before any
VCEN run; (2) restate P4.4 against a cue-aware V0+; (3) add discounted ridge to every E-B6 prediction; (4) label
declared-arm L4 claims schema-conditional and add descriptor-removed controls on E-B3/E-B8; (5) matched-memory reporting
(or a Pareto point) for every prediction, with filters/windows/ledger counted and P12.1's 64 KB clause reconfigured or
dropped; compute measured; (6) ≥ 10 sealed seeds and the rung per test fixed in advance; (7) record A1–A3 as deviations
and report gated null predictions as untested. Worth implementing first: V0+ schema-free (low-energy recovery, E-B1) and
V1 on E-B6, where savings — the one metric discounted ridge cannot match — is VCEN's clearest falsifiable advantage.
