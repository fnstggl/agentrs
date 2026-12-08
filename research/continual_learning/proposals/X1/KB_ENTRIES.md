# X1 entries for the shared KB (staged here because this round's brief restricts X1 to proposals/X1/;
# the coordinator may append them verbatim to kb/claims.md, kb/open_questions.md, kb/disagreements.md)

## for kb/claims.md
- [C-X1-1] A learner with an additive state S=Σ w_i s(d_i) of dimension m reproduces the joint objective (mod constants) for all non-negatively weighted datasets iff the per-sample losses span a function space of dimension ≤ m; with integer multiplicities and no regularity a 1-D state can encode everything (Hamel-basis counterexample), so a weighting/regularity condition is necessary — [THM-ours] proposals/X1/APPENDIX_PROOFS.md Thm 1
- [C-X1-2] For squared loss (y free) a finite exact additive state exists iff h(x;θ)=<φ(x),g(θ)> (finite separation rank); then (A=Σφφᵀ, b=Σφy) suffice for ANY parametrisation g of the head (low-rank, factored, constrained) — [THM-ours] proposals/X1/APPENDIX_PROOFS.md Cor 1
- [C-X1-3] Already one trainable tanh hidden unit gives infinite separation rank, so learners with trainable hidden features have no finite exact additive state: exact representation learning requires stored data (or a growing state) — [THM-ours] proposals/X1/APPENDIX_PROOFS.md Cor 2
- [C-X1-4] Admitting a new feature without the raw history is exact for all histories iff it lies in the linear span of the existing features; for a given history iff its restriction does (e.g. it is silent on the history); zero-padding is exact only in that case — [THM-ours] proposals/X1/APPENDIX_PROOFS.md Prop 2-3
- [C-X1-5] For linear-in-parameter models, forgetting relative to joint ridge equals the error of replacing the RLS gain (A+λI)^{-1} by ηI; the idealised OGD/GPM projector is the λ→0 limit λ(A+λI)^{-1}→Π_null(A); OWM uses the RLS correlation-inverse (verified in the Zeng et al. 2019 full text) — [THM-ours] proposals/X1/APPENDIX_PROOFS.md Prop 1; [PR] Zeng et al. 2019 Nat. Mach. Intell. 1(8)
- [C-X1-6] Removing features from an analytic head and linearly re-mixing features (z=Tᵀφ) are exact operations on the evidence (sub-blocks / TᵀAT) — [THM-ours] proposals/X1/APPENDIX_PROOFS.md Prop 4
- [C-X1-7] On identical features (dense RFF or sparse tiles), replacing sequential SGD/Adam with the exact evidence
  solve reduced mean forgetting ≈80× (0.151→0.0019 dense, 0.0287→0.00034 sparse); under SGD sparse features forgot 5×
  less than dense — [EMP-ours] proposals/X1/proto/exp1.py, proposals/X1/proto/results/exp1_seed{0,1,2}_*.json (3 seeds)
- [C-X1-8] AEN-0 predictions equal an independent batch joint-ridge solve (LSQR), a permuted-order run and a
  fresh-process reload to ≤7.6e-10 absolute (prediction scale 2.4–3.7) — [EMP-ours] proposals/X1/proto/results/exp1_seed*_AEN0_*.json checks
- [C-X1-9] An exact learner on an inadequate fixed basis still shows large forgetting by capacity competition (AEN with
  random views in d=32: max forgetting 0.83, nMSE≈1.06) — exactness and adequacy are independent — [EMP-ours] exp2
- [C-X1-10] Residual-AGOP view discovery with exact log backfill closed 90/98/96% of the random-view→oracle-view gap
  (nMSE 0.069±0.051) but remained 2–4× worse than MLP+reservoir replay (0.019–0.026) and densified the evidence to 7.9M
  floats — [EMP-ours] exp2
- [C-X1-11] Reservoir-estimated backfill of a new feature family is exact while the reservoir holds the whole history and
  became numerically inconsistent (validation MSE 35–95,000× worse) as soon as it subsampled; validation-gated
  transactions rejected every such admission; zero-padding compounds (blocks later exact operations) — [EMP-ours] exp2
- [C-X1-12] In d=4 the sparse tile evidence grew 2.37× from 100 to 1000 recurrent task shifts (experience ×10) but stayed
  3.6× larger than the raw log; second-order evidence is not automatically cheaper than storing data — [EMP-ours] exp1_long
- [C-X1-13] On a smooth well-specified target, piecewise-constant tiles lost to dense RFF ridge at matched memory (nMSE
  0.059 vs 0.011); a multilinear hat basis tied RFF on mean error with 2× lower worst-task error and 35–50× lower max
  forgetting, but did not beat MLP+full replay (0.0080) — [EMP-ours] exp1
- [C-X1-14] Commutative evidence (and full replay) average contradictory regimes (changed-half MSE 0.85 / 0.51); global
  exponential forgetting revises (0.19) but doubles unchanged-half error; local surprise-gated re-weighting is an
  intermediate trade-off (0.32 / +16%) with false revisions before the change — [EMP-ours] exp3

## for kb/open_questions.md
- [Q-X1-1] Can view discovery be made a function of additive statistics (moment-based sufficient dimension reduction: Σ y x xᵀ, sliced moments) so that representation growth in AEN is also order-invariant? (proposals/X1)
- [Q-X1-2] What change test on commutative evidence revises changed mechanisms with a controlled false-revision rate over 10^4+ shifts, and what does it cost in retention of unchanged knowledge? (proposals/X1 Exp3 is a first probe)
- [Q-X1-3] (for audit) Is CAM's encoder of (b, e_a) version-pinnable, i.e. stable enough that ledger views over it keep their meaning across updates? (proposals/X1 §7, F9)
- [Q-X1-4] At CAM's input dimensionality and stream lengths, where is the crossover at which sparse second-order evidence nnz(A) becomes smaller than the raw experience log? (proposals/X1 F4)

## for kb/disagreements.md
- [D-X1-1] Directive's hybrid "analytic heads + modular expansion (with routing)" vs X1 "analytic head over an append-only ledger of content-addressed sparse feature families, no learned router": X1 argues a learned router is itself a forgettable function, content addressing needs no task identity, and exact expansion requires either features silent on the past or backfill from the raw log (Prop 3), so the experience log is not optional for exact growth — open (Round 2)
