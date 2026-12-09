# CLR — interim scientific report (session 2, 2026-12-09 ~01:30 UTC)

**Status: INTERIM.** Written by the coordinator from committed artefacts before the Round-5 sealed comparisons
(reviews/R5/) and the integrated CAM variants (cam_rehab/C/) have reported. Every answer below is provisional and
points to its evidence; nothing here is a Round-5 result. Evidence tags follow README rule 5. "Dev" = development
seeds, in-process unless stated; "evalx" = the independent process-separated evaluator (src/clr/evalx).

## 1. What was done (sessions 1-2)

Round 1 (19 teams, session 1): literature A-E, CAM Live and other-learner audits, first-principles theory, ICL
mathematics and reproduction, retention definitions and verifier, 22 neural baselines, causal-world benchmarks, six
architecture proposals (X1 AEN, X2 LACE, X3 VFML, H1 HDAM, H2 PSM, H3 exact projection + keyed superposition).
Session 2: recovery (RECOVERY.md); H1 finalised; Round 2 (12 cross-examinations + a 79-row theorem audit;
reviews/R2/SUMMARY.md); independent reproductions (reviews/repro/REPRO-1, REPRO-2); E-A1b; consolidated literature
(lit/CONSOLIDATED_REVIEW.md, 499 deduplicated papers, kb/lit_matrix.csv); theory of routing impossibility and a
forgetting taxonomy (theory/); hardened evaluator with 12 negative controls (src/clr/evalx); benchmark suite E-B1…E-B12
(src/clr/bench); research workstreams RES-E (mechanism discovery), RES-F (routing, protection, constrained learning),
RES-G (feature registry, exact evidence, solvers, sparse memory); Round 3 (four designs: VCEN, VMWM, REX, CRISP);
Round 4 (adversarial review; reviews/R4/SUMMARY.md); Phase-5 implementations (src/clr/candidates); CAM Live learning
rehabilitation (cam_rehab/A, B; independent verification reviews/repro/REHAB-VERIFY_*); the Continual Learning
Observatory (observatory/).

## 2. Provisional answers to the fourteen verdict questions (DIRECTIVE Part 5 §35)

1. **Which categories of forgetting have been eliminated?**
   - *Optimisation-induced forgetting relative to the joint objective* — eliminated for models linear in their
     parameters over fixed or explicitly versioned features: cumulative sufficient statistics reproduce joint ridge
     [THM-src/ours; EMP-ours E-A1 0/84 violations; reproduced independently ≤ 7.2e-13, REPRO-1]. In float64 this is
     tolerance equality; with integer/exactly-rounded accumulation the statistics are bitwise order-, chunk- and
     merge-invariant [THM-ours + EMP-ours RES-G; R2-NUM].
   - *Silent corruption of declared protected computations* — eliminated structurally when the full dependency
     closure is checksummed and an out-of-band ledger is kept: 0 silent outcomes across every §17 attack, serialised
     state forgery, CPU dispatch, threads and `python -O` [EMP-ours RES-F red team]; an H2-style digest missed 27/40
     and output probes 7/40.
   - *Loss across process restarts* — eliminated in every system tested: bitwise kill-and-restart 48/48 (evalx
     validation), REHAB-B B5 (independently reproduced), RES-E, REX/VCEN/CRISP implementations [EMP-ours].
   - **Not eliminated:** capacity-induced interference (exact joint statistics still forget when new data compete
     for shared features: E-B7 exact dense backfill = joint retraining to 7e-12 yet forgets 0.46-1.74 [EMP-ours
     RES-G]; RET-G Thm 3); representation drift when features themselves must change; routing-induced forgetting
     where regimes are observationally indistinguishable (provably impossible to avoid, §5); forgetting off the
     protected sample set (§3).
2. **Which guarantees are mathematically established?** Joint-objective equivalence of additive sufficient statistics
   for finite-span losses (X1 Thm 1, correct; its scope is broader than claimed — Gaussian with unknown variance,
   Poisson, quartic losses are exactly additive [THM-ours THEORY-R2, R2-NUM]); exact preservation of protected
   samples' outputs by projecting the *final* optimiser displacement onto each layer's protected-input annihilator,
   for SGD/momentum/Adam/AdamW (verified in rational arithmetic, REPRO-1); bitwise invariance of a protected
   computation whose closure is unchanged and whose execution is deterministic (H2 Thm 1 under its operating
   conditions; RES-F closure manifests); bitwise retention on certified-zero gated regions (RES-G Case-1 admission,
   CRISP G1); routing impossibility and its quantitative lower bounds (theory/ROUTING_IMPOSSIBILITY.md). THEORY-R2
   found 8 of 79 stated guarantees in the six proposals wrong and 17 overbroad; Round 4 found further errors in the
   Round-3 designs (VCEN G2.3, VMWM G3/G4) [reviews/R2/THEORY-R2.md, reviews/R4/ADV-MATH_*].
3. **Which hold only on finite protected sample sets?** All projection/null-space protection (H3, OGD/GPM-type,
   final-displacement projection): off-probe drift 0.15-0.84 (REPRO-1); E-B3 via evalx: protected-sample outputs
   exact for every protected learner while fresh old-task scores fall 0.07 ('both' projection) to 0.76-1.19 below
   them [EMP-ours RES-F]. H2 slot protection: protection radius ~0.006 of input norm, 0/3,840 fresh inputs certified
   [R2-GEN]. CRISP box certificates protect boxes, not capabilities: a dilated later gate cost one capability per
   seed 0.69/1.16 R² while every certificate held [ADV-EMP].
4. **Which capabilities generalise to unseen instances?** Certified gated features retained *fresh* phase-1 inputs
   on E-B7 (forgetting 0.00-0.04 [RES-G evalx dev]; CRISP-0c sealed: 3,072/3,072 fresh phase-1 inputs bitwise in 3/3
   seeds and again on fresh seeds 6-8 [SYN-WILD, ADV-EMP]) — support locality, not exactness, did the retaining.
   Exact RF ridge without protection generalised best on every E-B3 split [RES-F]. Structured (tensor-product /
   conjunctive) features generalise to novel combinations when the structure is given (H1 TPR, CRISP's evidence-chosen
   tensor family, X2 at its budget); without the task descriptor in the input every learner on the compositional
   stream scores R² < 0 [REPRO-2].
5. **Can it keep learning after prolonged training?** Replay-MLP stayed steady over 10,000 shifts on E-B8 while
   cumulative ridge degraded (0.76 → 0.55; −0.05 on new mechanisms) [BENCH calibration, dev]. Exact projection kills
   plasticity unless gradients fed to the optimiser are projected too ('both': just-trained 0.07→0.52 and
   0.38→0.84 on H3's own streams, exactness unchanged) [RES-F, R2-PROT]. CAM's research copy shows no loss of
   functional plasticity despite a 65-69% stable-rank drop [REHAB-A]. Long-horizon (≥ 1,000 shifts) evidence for any
   candidate is pending.
6. **Can it discover reusable nonlinear representations?** Not demonstrated. X1's discovery finds the right subspace
   but admits it as one joint family (no compositional generalisation, nMSE 0.87 vs oracle 0.002) [R2-GEN];
   the literature shows no scalable label-free demonstration either [lit/CONSOLIDATED_REVIEW.md Q7].
7. **Can it infer mechanisms without privileged identities?** Partly. RES-E's label-free learner recovered the true
   number of versions on E-B6 in 15/15 runs (purity ≥ 0.999) and exactly K mechanisms on E-B4 given the public typed
   layout; RES-F's Bayesian router reached R² 0.982 vs oracle 0.984 when history is informative. It fails at
   assigning contexts to variables (0.28-0.61 correct) and on queries with no cue [EMP-ours dev]. Every Round-1
   mechanism success had used evaluator windows, boundaries, codes or descriptors [R2-ROUTE, REPRO-2].
8. **Contradictory and changing mechanisms?** Versioning handles change-and-return where averaging cannot (cumulative
   ridge averages, replay revises but gains no recurrence savings): RES-E prequential MSE 0.067 vs discounted ridge
   0.148 and replay 0.326 on E-B6; REX-C 0.970 with savings 0.74 [dev]. Robust spawning is needed under heavy tails,
   noise-scale jumps and drift (X3 failed; RES-E and VMWM's change core fixed it on dev). Indistinguishable regimes
   remain impossible (§5).
9. **Does growth track mechanisms rather than experiences?** On E-B6 the version count equalled the truth; X2's
   "mechanisms × cells" claim fails outside its saturating toy (statistics V^4.1, ledger 6.8× at 3,000 tasks)
   [R2-CAP]; CRISP's regions grow 1.2-1.4 per shift [ADV-EMP]. Inconclusive overall.
10. **Does knowledge survive complete restarts?** Yes, bitwise, for every system with a complete state_dict
    (answer 1).
11. **Does it improve CAM's actual decisions?** Not established. In a faithful CPU-sized research copy, CAM's
    parametric learning beats the frozen model by +0.34 [0.10, 0.57] on new families but is *worse* than kNN
    retrieval (−0.30 [−0.56, −0.03]) [REHAB-VERIFY on fresh seeds; REHAB-A's +0.94 was a normalisation artefact].
    The audit's failure modes reproduce (per-decision steps 86% of step length, authority 0, warm-start degradation
    missed by the promotion gate); a lineage gate would have blocked degraded checkpoints (0/76 vs CAM 16/22) but is an
    oracle-capability gate with 2/5 false blocks [REHAB-B, REHAB-VERIFY]. Integrated variants: pending (REHAB-C).
12. **Does it outperform strong matched baselines?** Pending Round 5. Evidence so far: at genuinely matched memory
    simple replay matched or beat several exact designs (H3 router case; E-B12 calibration; REX's "byte-matched"
    advantage partly an accounting error [ADV-FAIR]).
13. **Fundamental limitations remaining:** the protection-vs-generalisation tension is real (finite-sample protection
    does not protect capabilities; exact joint statistics do not retain); locality-based retention needs a pool-vs-
    isolate rule nobody has solved (no rule tested works on both E-B7 and E-B3) [SYN-WILD, ADV-EMP]; label-free
    routing is bounded by information in the history; nonlinear representation learning without an archive or
    drift remains undemonstrated; 12-nines retention can only be argued structurally, never measured.
14. **Strongest defensible claim (interim):** within restricted model classes (linear readouts over fixed or versioned
    features), cumulative learning is exactly joint-equivalent and can be made bitwise reproducible and restart-
    safe; declared protected computations can be made tamper-evident and fail-closed; and certified-locality
    gating retained fresh old-task inputs on a feature-expansion benchmark in development runs. Whether any candidate
    beats matched replay end-to-end is the open question Round 5 tests.

**Interim classification:** "Exact cumulative learning in restricted model classes" and "Exact protected-computation
retention". "Near-zero observed behavioural forgetting in specified environments" is a candidate for E-B7 only,
pending sealed-seed confirmation through evalx.

## 3. Where to look
Round digests: reviews/R2/SUMMARY.md, reviews/R4/SUMMARY.md; decisions: reviews/R5/PLAN.md, DECISIONS.md; knowledge
base: kb/claims.md, kb/disagreements.md, kb/open_questions.md; status: STATUS.md; resume: NEXT_SESSION.md;
Observatory: `PYTHONPATH=src python -m observatory.build` then observatory/site/index.html.
