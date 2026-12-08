# R2-NUM proposed KB entries (for the coordinator to merge; format kb/SCHEMA.md)

Source reviews: reviews/R2/R2-NUM_on_X1.md (C-R2NUM-1..8, Q-R2NUM-1..2, D-R2NUM-1..2) and
reviews/R2/R2-NUM_on_H1.md (C-R2NUM-9..15, Q-R2NUM-3..4, D-R2NUM-3). Ids are unique across both reviews.
Evidence files: reviews/R2/checks/R2-NUM_on_{X1,H1}_*.{py,json,out}.

## From the X1 review

For `kb/claims.md`:
- [C-R2NUM-1] X1 Theorem 1 is correct for objective-exactness: real non-negative weights, the whole data universe, s
  unrestricted. "For every future dataset" is implied by the case E = ∅. X1 F7 ("non-quadratic losses have no finite
  additive statistic") contradicts it: the Gaussian linear model with unknown noise variance (state A, b, Σy², n) and
  the quartic loss (moment tensors) are exactly additive (1.1e-15 / 5.2e-15) — [THM-ours] reviews/R2/R2-NUM_on_X1.md
  O2; [EMP-ours] reviews/R2/checks/R2-NUM_on_X1_theorem_scope.json A1, A2
- [C-R2NUM-2] Objective-exactness is strictly stronger than reproducing the joint ERM solution: cosh(xθ) − 1 losses
  have infinite span, yet every weighted dataset's minimiser is 0 (a 0-dim state is ERM-exact) — [THM-ours]
  R2-NUM_on_X1.md O2(b); [EMP-ours] R2-NUM_on_X1_theorem_scope.json D
- [C-R2NUM-3] X1 Cor 2 (trainable hidden units ⇒ no finite exact additive state) needs exact arithmetic and a
  continuum of inputs. A 49-parameter tanh MLP over a 12-letter input alphabet has an exact 25-number additive state
  (4.3e-16). A tanh unit over a bounded parameter region has a 25-number ε-additive state reproducing joint objectives
  of fresh datasets to 4.5e-9 — [EMP-ours] R2-NUM_on_X1_theorem_scope.json E, F
- [C-R2NUM-4] AEN in float64: under a task permutation, tile A (integer counts) is bitwise invariant but b differs in
  1,646 / 10,682 entries; hat A differs in 222,135 / 1,114,881. Merge is not associative. Cold vs warm solves differ by
  ≤ 8e-10. The weights differ in every entry. With canonical key order + exactly rounded accumulation + cold solve +
  canonical dot order, A, b, w and predictions become bitwise identical across orders (both bases, 1 thread) —
  [EMP-ours] reviews/R2/checks/R2-NUM_on_X1_float_order.json
- [C-R2NUM-5] Exact pruning (X1 Prop 4) composed with lazy materialisation (Prop 2) is inexact unless pruned keys are
  tombstoned. Without tombstones, 489 / 610 pruned keys were re-materialised with zero history and predictions
  deviated from joint ridge on the resulting ledger by up to 1.68 (scale 3.97); with tombstones, ≤ 1.4e-11 —
  [EMP-ours] R2-NUM_on_X1_lazy_prune_admit.json b
- [C-R2NUM-6] Reservoir (`res`) and `zero`-then-`log` admission make AEN's evidence indefinite (λ_min(A) = −175.5 and
  −3,043; A + λI not PD), while Jacobi-PCG still reports info = 0 and relative residual ≤ 2e-12 — [EMP-ours]
  R2-NUM_on_X1_lazy_prune_admit.json c
- [C-R2NUM-7] AEN's joint-ridge equality is a CG-tolerance equality. With rtol 1e-12 the prediction error vs a
  long-double-refined reference scales with κ(A + λI) = (λ_max(A) + λ)/λ, where λ_max ≈ 1.4·n (A is singular, so
  λ_min = λ): ≈ 1e-10 at λ = 1 (X1's setting), 5e-9 to 1e-8 at λ = 1e-2, 8.9e-7 at λ = 1e-4, with "converged" solves.
  At 20,000 samples and λ = 1e-4 the PCG hit maxiter (residual 2.2e-8 instead of 1e-12), and `AEN.solve` uses the
  result without checking `info`. Solve time grew 12–19× from 2,000 to 20,000 samples — [EMP-ours] R2-NUM_on_X1_solver.json
- [C-R2NUM-8] Retraction by subtraction in AEN is algebraically exact but not bitwise: tile b 31 entries differ, hat A
  22,003, and weights differ in almost every entry (≤ 1.6e-12). Features active only in the retracted task return
  exactly to 0 — [EMP-ours] R2-NUM_on_X1_lazy_prune_admit.json d

For `kb/open_questions.md`:
- [Q-R2NUM-1] Can exact integer (fixed-point) accumulators for the evidence (A, b) be made cheap enough at CAM scale,
  and which quantisation of features and targets keeps them meaningful? They give bitwise order invariance,
  associative merge and bitwise retraction (R2-NUM_on_X1.md O1, O9)
- [Q-R2NUM-2] How does the ε-rank of the loss family of a small trainable network over a bounded parameter region
  grow with parameter dimension? Where does approximate additive sufficiency become more expensive than the raw log?
  (R2-NUM_on_X1.md O2(c))

For `kb/disagreements.md`:
- [D-R2NUM-1] X1: "cause 3 (moving hidden units) cannot be removed with any bounded additive state" vs R2-NUM: "true
  only in exact arithmetic over a continuum of inputs; on finite alphabets exact bounded states exist, and on bounded
  parameter regions ε-exact ones do; the operative obstruction is ε-rank growth with parameter dimension" — open
- [D-R2NUM-2] X1 G2/G3: "order-invariant, mergeable (CRDT), restart-safe" vs R2-NUM: "only to tolerance in IEEE
  float64 (float addition is not associative; w is not persisted; warm-start path dependence); bitwise only with
  canonical order, exact accumulation and persisted or cold-solved w" — open (resolvable by rewording + the O1 fixes)

## From the H1 review

For `kb/claims.md`:
- [C-R2NUM-9] H1 T2(b)–(c) is valid as stated. The Sherman–Morrison slope q/(1+q) of the post-update prediction
  identifies zᵀA⁻¹z on a spanning set of V, so an exactly joint-equivalent learner's state determines (S, B) when V is
  Sym(D) or an inverse-closed block algebra. Multisets of K inputs with y = 0 then force ≥ log₂ C(N+K−1, K−1) bits.
  The bound is in bits for an exact-arithmetic learner; no float learner meets its premise exactly — [THM-ours]
  reviews/R2/R2-NUM_on_H1.md §1, N3
- [C-R2NUM-10] H1's routed memory does not persist the solved block weights: `load_state_dict` re-solves every block,
  protected ones included, with LAPACK [CODE proposals/H1/proto/hdam.py:515-533]. Bitwise protection across restarts
  therefore depends on solver and thread-count determinism (RET-G: thread count changes LAPACK solves by ≤ 6.1e-15).
  Persisting protected W removes the dependency — [CODE] + [EMP-ours, RET-G]
- [C-R2NUM-11] H1 T1/§0/C-H1-1 count the Jacobi-PCG solve (rtol 1e-12) among the "exact" variants. It is
  certified-approximate (H1 §2, T6), and E0's loosest agreement (4.9e-11) is that tolerance. E0's order/chunk
  invariance (≤ 1.3e-11) is a tolerance equality, not bitwise — [CODE proposals/H1/proto/exp_exactness.py:63-72] +
  results/E0_exactness.json
- [C-R2NUM-12] HDAM dual and primal forms are equal only in exact arithmetic. With H1's `HybridExact` (RFF D = 256), the
  dual's prediction error vs a long-double reference grows ∝ 1/λ once N > D: at N = 4D, 1.5e-12 (λ = 1e-2) up to
  1.9e-6 (λ = 1e-8). The primal stays ≤ 1e-13, and the reverse holds for N < D. H1's byte-based switch keeps the dual
  up to N ≈ D²/(2(d+m)) ≫ D — [EMP-ours] reviews/R2/checks/R2-NUM_on_H1_solvers.json a
- [C-R2NUM-13] In H1's routed memory, inputs within rounding distance of an LSH hyperplane are routed to different
  blocks depending on query batching: 1,077 / 4,096 such inputs, prediction change up to 21.7 (scale 29), versus
  0 / 4,096 for Gaussian or lattice inputs. T7's "canonical query path" must include the router — [EMP-ours]
  reviews/R2/checks/R2-NUM_on_H1_routing_flip.json
- [C-R2NUM-14] The span K = dim span{φφᵀ} that sets H1's exact storage wall is below D(D+1)/2 for low-dimensional
  inputs. At D = 40 the numerical ranks were: relu d = 1: 71; d = 2: 693; d ≥ 8: 820. RFF d = 1: 27; d = 2: 205.
  For 1-D relu features, K ≤ 2D + 1 (continuous piecewise quadratics), and an exact 121-number state reproduced
  S (861 numbers) to 1.4e-11 — [THM-ours] + [EMP-ours] R2-NUM_on_H1_solvers.json c,
  R2-NUM_on_H1_compressed_state.json
- [C-R2NUM-15] H1's CG certificate ‖W − W*‖_F ≤ ‖R‖_F/λ held in 6/6 settings (WTA D = 512), with float64 and
  long-double residuals agreeing to ~1e-6. It was loose by 10⁴–10⁸ (bound 0.11 vs actual 9e-10 at λ = 1e-6). The CG
  variant's actual relative weight error was ≈ 7 × rtol — [EMP-ours] R2-NUM_on_H1_solvers.json b

For `kb/open_questions.md`:
- [Q-R2NUM-3] For a routed protected store, what router-margin policy (reject, duplicate-store, or deterministic
  tie-break for inputs within a rounding bound of a hyperplane) makes T7's bitwise guarantee independent of the query
  path's summation order? (R2-NUM_on_H1.md N4a)
- [Q-R2NUM-4] What is the ε-rank of V = span{φφᵀ} for CAM's actual encoder outputs? It, not D(D+1)/2, sets the exact
  (and the ε-exact) storage wall (R2-NUM_on_H1.md N3; H1 Q-H1-4)

For `kb/disagreements.md`:
- [D-R2NUM-3] H1: "exact joint equivalence for every exact variant (≤ 5e-11), bit-identical persistence for all nine
  learners" vs R2-NUM: "tolerance equality (sparse-CG is certified-approximate, not exact); bit identity is a property
  of (state, binary, thread count, batching), not of the state; protected W is not persisted" — open (resolvable by
  rewording + persisting protected W)
