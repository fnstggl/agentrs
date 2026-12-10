# DNI strategic reviews (DIRECTIVE Part 7 §20), newest first

## 2026-12-10 ~07:10 UTC — mid wave 1 (coordinator)
- **Both blind radical teams converged.** Reasoning independently, I1 and I2 arrived at the same pattern: immutable
  compositional units, growth gated by description length / evidence, and composition by search. Both compound on
  symbolic toy worlds whose primitives match the generator. The LIBRA critic found that most of I1's gain is caching
  its own solutions. CRL's comparison (the same library frozen, given all raw data) is a stronger control, but it
  starves below ~64 examples and cascades errors.
- **Every wave-1 neural candidate lost to a simple strong baseline.**
  - CRG-D lost to a trivial router.
  - RD's archive-free feature learning lost to random features + an exact head.
  - Dense replay won on mixed streams.
- **Course correction.** The question worth CPU now is whether the convergent library pattern works over learned
  (neural) units on perceptual data, and whether it beats frozen-encoder + exact head / kNN with perfect memory. That
  needs Team D's Tier-2 perceptual compositional benchmark. Candidate for wave 2: a neural CRL / LIBRA hybrid (neural
  modules as units, commit by held-out evidence, composition by search plus a learned proposal).
- **Discipline holds.** Three of three critics found real problems. "Oracle" labels hid a baseline, and an untuned
  baseline hid most of a gain. Keep mandatory critics, the equal-width random-feature head, and the trivial router as
  standing controls.

## 2026-12-10 ~04:45 UTC — session 3, DNI kickoff (coordinator)
- Fundamental or marginal? Until now, marginal: R6-R7 confirmed a +0.025 toy margin. From now on the agenda is RQ-A..F, all fundamental.
- Distinguishing experiments: wave 1 runs one decisive discovery test per family. The outcome decides where CPUs go.
- Right benchmarks: R1-R7 streams never bound memory and never required feature learning (F-R-9). Tier 1 (R8) fixes
  the first; Tier 2 (team D) the compositional one; Tier 3 (team F) the LM one.
- Fixed capacity assumed? Yes, in R1-R8 (byte-matched). Now growth is allowed, and is compared against an equally large
  conventional model.
- New mechanisms or known ones? R5-R7 compared known ones. Wave 1 asks for new architectures (A, RD, E, D, I1, I2),
  with two blind radical teams.
- Features learned? Not in R1-R7. That is now the central test (RD, A, E).
- Beyond memory? Never shown (0/30 for CAM). Every team must report retrieval-enabled and retrieval-disabled results
  and compare against kNN / retrieval.
- Likely outside criticism: CPU-only scale; small models; benchmarks we build ourselves. Mitigations: standard Tier-1
  benchmarks with published numbers, a Tier-3 LM workstream, and an audit of published Tier-4 benchmarks (team J).
