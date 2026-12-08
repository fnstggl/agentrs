# Wave 2 plan (coordinator, session 2) — launched as wave-1 teams free their CPUs

Order of launch (each needs the named wave-1 output first):
1. Round 3 synthesis teams SYN-VCEN, SYN-MECH, SYN-SIMPLE, SYN-WILD (brief: reviews/R3/BRIEF.md) — after all Round-2
   reviews + THEORY-R2 land.
2. Research workstreams of Part 5 §7 not yet staffed (can start once src/clr/evalx and src/clr/bench exist):
   - RES-G (analytic & sparse learning; Components A, B, G): versioned feature registry (§13) with transactional admission
     and exact backfill vs zero-fill (Case 1 / Case 2); local evidence mechanism interface (§14) with evidence-id
     deduplication, retraction, merge, save/load; solver study (Cholesky, square-root RLS, block Woodbury, innovation
     form, incremental QR, sparse, CG with stated tolerance, block-diagonal with tracked omitted cross-covariance,
     low-rank) — exactness labelled per method; high-dimensional sparse memory vs equal-budget hash map, kNN, RF ridge,
     MLP replay (§19). Experiments E-B1, E-B2, E-B7, E-B12.
   - RES-E (representation & mechanism discovery; Component C): discovery of reusable nonlinear mechanisms without
     labels or parent structure — residual-based discovery, sparse structure learning, invariant prediction,
     interventional evidence; change detection (BOCPD, CUSUM, GLR, posterior predictive, recurrent regimes,
     nonparametric mixtures) with the six-step failure protocol of §15; benchmark Levels 1-5 reported separately.
     Experiments E-B4, E-B6, E-B9.
   - RES-F (protected learning & routing; Components D, E, F): router comparison of §16 on E-B5/E-B6 (oracle routing
     only as a labelled upper bound; mixed-context and single-example inference); constrained nonlinear learner of §18
     with gradient vs final-displacement vs both projections and the plasticity monitors listed there (answers
     Q-IMPLN-1, Q-B-2, Q-H3-3); protected-state integrity tests of §17 on top of src/clr/verify.py.
3. Round 4 adversarial review of the four designs (two non-author reviewers each).
4. Phase 5 prototypes V0-V3 + simple alternatives on the evaluator, by an implementation team that did not design them;
   evaluation by EVAL (not the implementers).
5. CAM-REHAB items 6, 9, 10 continuation (REHAB-A/B outputs), Stage C (versioned mechanism heads).
6. Observatory refresh after each landing.
