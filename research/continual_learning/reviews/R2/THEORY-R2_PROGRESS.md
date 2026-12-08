# THEORY-R2 progress (session 2, CPU 51)

## Done (final)
- reviews/R2/THEORY-R2.md — 79-row audit of X1, X2, X3, H1 (FINAL), H2, H3: 46 correct, 17 overbroad, 8 wrong, 6 gaps,
  4 non-theorems; corrected statements + proofs in §7; scope map and §10 theory answers in §8; checks index §9
- theory/ROUTING_IMPOSSIBILITY.md — Thm R1/R2 (exact impossibility), Lemmas Q1-Q2, Thm Q3-Q6 (window, prediction,
  change detection, Fano), Cor Q3.1 (linear growth in #shifts), §6 privileged inputs, oracle reporting, leak detector
- theory/FORGETTING_TAXONOMY.md — 8 formal definitions, decomposition identity, A-H bijection + incidence matrix,
  decision procedure, isolating controls, classification of existing lab results
- reviews/R2/THEORY-R2_KB_ENTRIES.md — C-THEORYR2-1..22, Q-THEORYR2-1..7, D-THEORYR2-1..6
- 7 checks in reviews/R2/checks/THEORY-R2_*.py with .out/.json (each < 2 CPU-min, taskset -c 51, 1 thread)
- cross-referenced overlapping checks of R2-NUM (X1) and R2-ROUTE (X3 T4, H3 duality): consistent

## Running
- none

## Not done / open
- NIG version of the corrected X3 T4 bound (Q-THEORYR2-1); necessity proof for polynomial activations (Q-THEORYR2-2);
  unconditional generic-immersion proof for H1 T2(c) (Q-THEORYR2-3)
