# Crucible 6.0 decision log

## D6-1 Branches and recovery reference (2026-12-06)
Crucible 5 recovered on `feat/crucible-5-recovered` (tag `c5-recovered-20261206`, see RECOVERY.md). Crucible 6 is
developed on `feat/crucible-6-universe`, branched from the recovered head, in a new top-level package `crucible6/`
so the legacy code and its 354 requirements stay intact and untouched.

## D6-2 Integer world state, two backends, bit equivalence (2026-12-06)
All world state is integer (int32 grids, int64 tick/ledgers). Conservation of energy and atoms is exact and checked
every tick; the reference (numpy) and batched (JAX, x64 enabled inside the backend) implementations must agree bit
for bit. Rejected: float physics with tolerances (no exact replay across backends, conservation only approximate).

## D6-3 Counter-based randomness (2026-12-06)
Every random draw is `hash4(seed, tick, stream, index)` (lowbias32 chain), implemented once against the shared
numpy/jax.numpy API. No generator state exists, so replay, forking and cross-backend execution draw identical
numbers. M1 transitions use randomness only for the per-tick agent order (conflict resolution).

## D6-4 Artificial chemistry from atom compositions, not reaction templates (2026-12-06)
Species are generated atom compositions; reactions are drawn from every atom-conserving rewrite within the budget;
energy changes follow from generated chemical potentials, released or absorbed as heat (or credited to the agent
that catalysed the reaction). Structural novelty comes from different compositions, not new coefficients of fixed
equations; larger budgets give richer networks without new code. Rejected: extending the C5 law-template list.

## D6-5 Admission without scripted solutions (2026-12-06)
A generated world is admitted on well-formedness, stability, nondegenerate dynamics, existence of an obtainable
exothermic intervention and perceptibility of its consequence. No reference agent has to succeed.

## D6-6 CPU-only until a GPU is granted (2026-12-06)
GPUs 0-1 belong to live CAM and GPUs 2-3 to the CAM sessions' shared pool (reserved per the owner's directive).
Crucible 6 runs on CPU cores 24-111 (cores 0-23 are reserved for live CAM) with bounded thread counts. JAX CPU.

## D6-7 M1 signal modes (2026-12-06)
Environment-provided signals are declared per experiment: observation_only (0), viability (energy change), survival
(alive). The L1 positive control uses `viability` and states so; it is not an observation-only result.
