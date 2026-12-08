# REPRO-1 index — independent reproduction of Round-1 findings (DIRECTIVE Part 5 §33 items 1, 2, 3, 4, 9)

Reviewer: REPRO-1 (session 2; built nothing in Round 1). CPUs 98-100, from ~21:50 UTC 98-99; 1 BLAS thread per process;
2026-12-08 21:36–22:50 UTC. Each item has (a) a **builder-code rerun** (the builder's unmodified functions/scripts, outputs
redirected into `reviews/repro/code/REPRO-1/out/`, original and new seeds; where a script hard-codes its output path, a
byte-for-byte copy with only the path lines changed, `diff` shown in the report) and (b) an **independent
implementation** written by REPRO-1 from the mathematics in the proposal (never importing the builder's code).
Environment (`clr.verify.numerical_env()`, stored in every output JSON): Python 3.12.16, numpy 2.5.4, scipy 1.18.1,
scipy-openblas 0.3.34 (SkylakeX), torch 2.14.1+cpu, Intel Xeon Gold 6330, AVX-512, subnormals preserved.

| item | report | verdict | builder-code rerun | independent implementation | CPU-min |
|---|---|---|---|---|---|
| 1 ICL compatible learning, rank-driven growth, failure modes | `REPRO-1_ICL.md` | **reproduced, scope narrower** (tolerance-exact f64; width = r* only without spurious acceptance; f32 numbers implementation-dependent; E1b f32 span-gram rows stale) | E1 bitwise (19,367/19,367), E2/E4 ≈ bitwise, E1b bitwise with builder thread count except stale rows; seeds 11-13 | null/span recursions, CMF, drift, growth (6 seeds) | ≈ 5 |
| 2 layer-wise final-displacement projection | `REPRO-1_PROJECTION.md` | **reproduced** (exact in exact arithmetic; ≤ 1e-12 f64 on stored inputs only) | H3 exp_exact part 1/1b and projection_check bitwise; theory c07 8/8, c13 11/11; seeds 5-6, 7-9 | numpy MLP + hand-written optimisers; exact-rational (Fraction) check 20/20 | ≈ 15 |
| 3 H2 PSM integrity | `REPRO-1_H2.md` | **reproduced** under OC1–OC5 (0/99,811 builder code, 0/7,098,881 independent); 895,063 is a check count, not a reliability figure | E1 10^4 facts s0/s7, E2 s0/s5 + null-space, E4 persistence, E5 B/C/D identical to builder files | own PSM; counter-checks (GEMM, address map, null-space, tamper) | ≈ 45 |
| 4 X1 additive evidence exactness | `REPRO-1_X1.md` | **reproduced** (tolerance; order invariance bitwise only for integer evidence or with fsum; log admission exact, zero-padding exact only if silent) | exp1 AEN0_hat s0 bitwise (10,432 fields), s7; builder-library admission check | own AEN (dense Cholesky vs SVD reference), 4 seeds × tile/hat | ≈ 20 |
| 9 H1 claims | `REPRO-1_H1.md` | **reproduced, one scope note** (≤ 5e-11 is configuration-dependent: independent dual form 3.3e-9); E9 at 200k instead of 10^6 streamed facts | E0 (+ new seeds), E3, E2 dense D1024, E9 | own dense/dual/routed learners, capacity law, interference, span K, routed protection, storage | ≈ 6 |

KB proposals: `REPRO-1_KB_ENTRIES.md` (C-REPRO1-1..12, D-REPRO1-1..6). Progress log: `REPRO-1_PROGRESS.md`.
Code: `code/REPRO-1/{icl,proj,h2,x1,h1}/` (+ `run_queue_cpu99.sh`, `run_queue2.sh`, `run_queue3.sh`), raw outputs
`code/REPRO-1/out/` (4.4 MB), logs `code/REPRO-1/logs/`.

Cross-cutting findings
- Every builder-code rerun reproduced its committed numbers; bitwise identity requires the builder's BLAS thread count
  in LAPACK-heavy code (ICL E1b, H1 E0: 1 vs 2 threads changes last bits), not in the projection / PSM / X1 code.
- "Exact" in these Round-1 claims means tolerance-exact (1e-13–1e-10) everywhere except three structural cases that
  are bitwise by construction: PSM write-masked slots, routed untouched/protected blocks, and slot (k-WTA) protection.
  Two cheap bitwise remedies found: integer/compensated (`math.fsum`) evidence sums make additive evidence bitwise
  order-invariant; a deterministic direct solve makes restart bitwise.
- One stale result file (ICL E1b float32 span-gram rows) and two over-general statements (C-ICL-8 width, H1 "≤ 5e-11 for
  every exact variant") were found; no headline claim was refuted.

Not done (compute / scope): H2 10^5-fact, E3, E5-A, E6 runs; H3 component breakers (part 2); X1 AEN0_L, res-mode and
AEN-1; H1 E1 timings, E4-E8; ICL E3, E5-E8.
