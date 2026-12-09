# Phase 5 / Round 5 — minimal decisive prototypes and pre-registered comparisons (coordinator, session 2)

Basis: Round-3 designs (reviews/R3/*/DESIGN.md) and Round-4 verdicts (reviews/R4/*): VCEN proceed with V0+ and V1 only
(ADV-MATH, ADV-FAIR); REX proceed with named changes (ADV-FAIR; ADV-EMP pending); VMWM proceed with its change core
(ADV-MATH, ADV-CAM); CRISP pending ADV-EMP, CAM path rejected as specified (ADV-CAM). Converging evidence to test:
support locality (certified gated features, RES-G E-B7; CRISP sealed E-B7) retains old capabilities where exact
joint statistics do not; exact RF ridge without protection was best on every E-B3 split (RES-F); replay is the
baseline to beat at matched bytes (R2-ROUTE, BENCH, ADV-FAIR); label-free Bayesian routing approaches the oracle when
history is informative (RES-F).

## Separation of roles (DIRECTIVE Part 5 §7 J, §27, §28)
- Implementers never designed the arm they implement and never score it.
- EVAL-P5 owns manifests, sealed seeds, budgets, runs and scoring; it implements only baselines and accounting.
- Designers' frozen predictions are the pre-registered hypotheses; the §29 Level-3 thresholds are the acceptance bar.

## Arms
Baselines (EVAL-P5): MLP + reservoir replay; DER++; exact RF ridge (no protection); discounted RF ridge (forgetting
factor tuned on dev); kNN; dict/hash map (E-B2 only); fresh learner per task (plasticity reference); joint retraining
(upper bound); oracle-routing variants as labelled diagnostics only.
Candidates (implemented by non-designers as evalx learners): REX (with ADV-FAIR changes: held-out validation slice,
honest state accounting; ADV-EMP changes when they land); VCEN V0+ and V1 (no declared-schema privilege in the main
arm; schema-conditional arms labelled as such; RES-F's label-free Bayesian router as V1's routing; RES-G components);
CRISP-lite = RES-G certified gated features + CRISP's region gate (only if ADV-EMP does not reject it); VMWM change core
(only on E-B6/E-B4 after RES-E reports). UPDATE (RES-E reported): RES-E's label-free MechLearner (src/clr/mech, factory
clr.mech.factory:build) implements the same robust-spawning core and is the mechanism-first arm, run with and without the
public typed layout (both reported); VMWM is not implemented separately this phase.

## Benchmarks and seeds
Screening: 5 sealed seeds on E-B1, E-B3 (+ descriptor-removed control), E-B5 (history + indistinguishable control),
E-B6, E-B7 (zero and overlap), E-B8 h1000, E-B9 (+ descriptor-removed control), E-B12 at 64 KiB / 256 KiB / 1 MiB,
E-B11 persistence for every arm. Finalists: ≥ 10 sealed seeds on the families where screening shows a difference.

## Matching (§27)
Persistent bytes measured by the evaluator from the serialised state (all statistics, archives, optimiser, router,
snapshots, indexes) — not self-reported; arms are run at equal measured bytes where the benchmark binds, otherwise
reported as a Pareto frontier. CPU time measured per cell. Planning budgets identical. Tuning budget equal per arm
(declared grid on dev seeds only).

## Outputs
results/R5/<exp>/ through src/clr/evalx; reviews/R5/REPORT.md generated from raw files: per-family table with seed-level
points and 95% CIs, each frozen prediction marked held / refuted / not tested, §29 level verdict per arm; Observatory
rebuilt.
