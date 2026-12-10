# DNI teams — live roster (coordinator-maintained)

CLR CPU lane: 48-55, 96-103. One numerical thread per process. Every team writes only in `dni/teams/<id>/`.

| id | team (DIRECTIVE Part 7 §5) | question / family | CPUs | wave | status |
|---|---|---|---|---|---|
| R8 | Round 8 engineering (Tier 1) | evalx v1.5 image families E-B13 / E-B14 / E-B15, calibration, expandable arms (Part 7 §16) | 100-102 | 1 | DONE: infra + calibration pass (E-B13 joint 0.446 > replay 0.13 > ft 0.03; random-conv ridge 0.35 beats every online learner); not registered |
| A | Developmental neural networks | RQ-A / Family 1: function-preserving growth with invariants stronger than initialisation | 48 | 1 | DONE (wave 1 + 1b): CRG-D, ITG, separability trigger all lose to dense + replay on mixed streams; isolation + trivial router wins only on separable streams |
| RD | Representation development (Teams B + C + H on RQ-B) | immutable feature families, representation transport, residual-driven features, stable hierarchies | 50-51 | 1 | DONE wave 1 (transported head works partly; families mostly a dimension artefact); its background runs (mono-fd, seed 1) still finishing on 50-51 |
| E | Complementary learning systems | RQ-D / Family 2: fast acquisition + slow consolidation that generalises beyond its memory | 52-53 | 1 | DONE wave 1: slow EMA carries the gain; beats retrieval at equal items, ≈ 0 at equal bytes; beats everything only on MNIST rotations; wave 2: slow learner built ON the random-2048 exact head |
| D | Compositional intelligence | RQ-C / Family 3 + the Tier-2 benchmark (no given layout) | – | 1 | DONE (waves 1-2): EGL v1 robust to noise / low data; perception learned from task feedback (0.940 vs 0.945 supervised; held-out h3 0.630, CLIP 0.848) — LEADING CANDIDATE, critic K-D2 running |
| F | Continually learning language models | Tier 3 on SmolLM2-135M / 360M; persistent weight learning beyond retrieval | 96-99, 48, 49, 55 | 1 | running (first beyond-retrieval signal at n=32) |
| I1 | Radical independent architecture (vantage: what an ideal learner computes) | Family 5 | 103 (light) | 1 | DONE: LIBRA (MDL library learning; depth-3 0.78 vs frozen 0.00, raw memory needs ~15x compute) + EGG proposal |
| I2 | Radical independent architecture (vantage: complex adaptive systems) | Family 5 | 103 (light) | 1 | DONE: CRL (clonal recombination library; 0.947 vs frozen library + memory 0.851 at K=128; starves at K=32) |
| J | Commercially relevant evaluation | the core demonstration (§15); Tier-4 benchmark audit | 103 (light) | 1 | DONE: PolicyDesk-1k demo design (DEMO_DESIGN.md), adopt ServeLearnBench + Continual-ARC protocol (BENCHMARK_AUDIT.md) |
| KS | Research-skill review | security / usefulness review of ARIS, autoresearch and two skill repos (§4) | 103 (light) | 1 | DONE: adapt ideas, install none; folded into the skill as PROTOCOLS.md |
| G | Experiential intelligence | experience → training signals; implements PolicyDesk-1k Stage 0 gates (J's design) | 100-103 | 2 | Stage 0 DONE: G1/G3 fail (no ≤1.7B reader applies the policy; test forms leak); wave 2: H-G3 reader + fixed forms |
| H | Mathematical retention guarantees | RQ-E table; theorems; corrected RD statements; wave 2: versioned selection | – | 2 | DONE: wave 2 kill criterion met — versioning ties the joint exact head on class-IL |
| K | Independent critics | attack every wave-1 proposal | – | 2 | when proposals land |
| K-A, K-RD, K-I1 | Independent critics (same-family) | attack A, RD, I1 | 103 (≤ 2-min runs) | 2 | all DONE: K-A drop CRG-D; K-I1 reject LIBRA as DNI architecture; K-RD random features + exact head 0.4035 beat every archive-free feature learner (new killer baseline) |
| B | Learned cumulative learning operators | Family 4 | 49 | 2 | DONE: LCO rediscovers EWC in family, loses to it out of family and to equal-byte replay everywhere (H-LO1 refuted, H-LO2 supported); next H-LO4 (learned memory rule) |
| K-D | Adversarial critic of T2-TAPE / EGL | critique + strongest neural control | – | 2 | DONE: EGL real but symbolic (table version matches); in-context transformer 0.000 |
| K-D2 | Adversarial critic of perceptual EGL (promotion review) | label leakage, random-feature perception control, second benchmark, promotion verdict | 54 | 3 | running |
