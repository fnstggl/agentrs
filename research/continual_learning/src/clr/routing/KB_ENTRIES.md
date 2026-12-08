# RES-F proposed KB entries (format kb/SCHEMA.md; the coordinator merges them)

Source files are under `results/RES-F/` (each `SUMMARY.md` is regenerated from the raw per-cell files by the
`experiments/RES-F-*/analyze.py` scripts; `results/RES-F/REPORT.md` concatenates them). Dev seeds only.

## claims.md

### Component F — constrained nonlinear learning
- [C-RESF-1] On H3's own 100-task streams, the same seeds and the same configuration, projecting the raw gradient
  before the Adam moments AND the committed displacement ('both') was as exact as H3's committed-only projection
  ('disp'): maximum protected-probe relative deviation ≤ 2.3e-14 with 'both', against ≤ 9.1e-14 with 'disp'. It was
  more plastic for every learner that still had null space. Differences are both − disp, mean ± 95% t half-width,
  3 seeds:
  - nsp-probe-m2: just-trained accuracy +0.450 ± 0.058 on cig (0.07 → 0.52) and +0.452 ± 0.018 on perm
    (0.38 → 0.84); final ACC +0.078 ± 0.032 on cig and +0.130 ± 0.031 on perm;
  - kns-ridge-m2: final ACC +0.035 ± 0.026 on cig (0.891 → 0.926) and +0.020 ± 0.008 on perm (0.741 → 0.761);
    worst-task final accuracy on cig 0.38 → 0.66;
  - nsp-probe: final ACC +0.070 ± 0.008 on cig and +0.052 ± 0.029 on perm;
  - nsp-exact: unchanged (its nullity is exhausted by task 5-9).
  — [EMP-ours] results/RES-F/H3BOTH/SUMMARY.md, summary.json; H3 'disp' runs from proposals/H3/results/streams
  (BOUNDARIES setting, labelled boundary-aware).
- [C-RESF-2] The extra plasticity of 'both' comes with more off-probe forgetting. Mean maximum forgetting, disp → both:
  - cig: nsp-probe-m2 0.46 → 0.85, kns-ridge-m2 0.13 → 0.32;
  - perm: nsp-probe 0.31 → 0.47.

  Protected probes stay exact while held-out task performance moves. The A3 / §7.5 duality governs forgetting, not
  the ability to learn. At the last task, 'both' keeps only 0.02–0.22 of the raw gradient energy at the hidden and
  head sites, so plasticity still decays late — [EMP-ours] results/RES-F/H3BOTH/SUMMARY.md (monitors).
- [C-RESF-3] With 'both', kns-ridge-m2 reaches perm ACC 0.761 (per seed 0.769 / 0.770 / 0.744). That is level with
  R2-ROUTE's byte-matched reservoir replay, 0.756 (0.771 / 0.758 / 0.740): the paired difference is +0.005, three
  seeds, not significant. The R2-ROUTE result "replay at equal bytes beats kns-ridge-m2" therefore depends on H3's
  operator choice — [EMP-ours] results/RES-F/H3BOTH; reviews/R2/checks/R2-ROUTE_on_H3_replay12MB_s*.json.
- [C-RESF-4] Moment handling under exact projection (Q-IMPLN-1 / Q-B-2). Setting: class-incremental Gaussians,
  20 tasks, MLP 2×256, Adam, 10 anchors per task, 3 seeds. Final ACC / mean just-trained accuracy:
  - disp/reset 0.085 / 0.078; disp/carry 0.151 / 0.115;
  - both/reset 0.487 / 0.508; both/carry 0.528 / 0.427;
  - both/project-m (first moment projected at each constraint change, v kept) 0.269 / 0.246;
  - grad/reset, not validated: 0.157 / 0.280 with anchor drift 0.79 relative (Adam + gradient-only projection is
    not exact, H3 Prop A2);
  - grad + transactional validation: 380 rollbacks, ACC 0.050 (every leaking step rejected: learning stops);
  - unconstrained Adam: 0.139 / 0.924.

  Every projected variant kept anchors ≤ 4.3e-15 relative, never bitwise. Feeding projected gradients to the moments
  is what matters. Carrying or resetting the moments at constraint changes is second order. Projecting only m
  while keeping v hurt — [EMP-ours] results/RES-F/MOMENTS/SUMMARY.md.
- [C-RESF-5] A transactional step that validates protected outputs and rolls back everything works as specified.
  The rollback covers weights, Adam m, v and t, the EMA copy, the torch RNG and the numpy RNG. It turns an inexact
  operator into an exact one only by refusing to learn: grad/txn above. The validator is a safety net, not a
  substitute for a correct operator — [EMP-ours] results/RES-F/MOMENTS; tests/test_protect.py::
  test_rollback_restores_moments_and_rng, test_grad_only_is_caught_by_validation.

### Component E — protected computations
- [C-RESF-6] Red team of a protected read path containing every DIRECTIVE §17 element, in two kernels: BLAS-free and
  BLAS. Mutations covered 15 value/config classes × 30 trials each, dependency version, code file, batch protocol,
  caller batch sizes, thread count in process and in a fresh process, numpy dispatch AVX-512 → AVX2 in a fresh
  process, four serialised-state attack classes × 12 each, and python -O with a tampered config. Results for the
  full closure manifest with its out-of-band lineage ledger:
  - 0 silent outcomes in any class;
  - every closure change was refused, or explicitly downgraded to tolerance (environment changes, after a passing
    probe check);
  - caller batch sizes 1 / 7 / 64 gave bitwise-identical outputs under the pinned fixed-shape protocol.

  An H2-style digest (locked values, keys, address map) served changed outputs silently in most value/config classes
  (e.g. gate rule 30/30, output decoder 30/30, running statistic 24–25/30, sealed-bank unlocked value 7–9/30). A
  64-probe output check missed changes in several classes (e.g. locked value 7–9/30, signature constants 2/30). This
  closes R2-PROT's H2 gaps in a generic implementation — [EMP-ours] results/RES-F/INTEGRITY/SUMMARY.md,
  integrity.json.
- [C-RESF-7] In-file checksums do not stop a consistent forger. A forger who changes a value AND re-seals the
  manifest and reference outputs inside the file was served silently in 16 of 24 trials; the other 8 were rounding-
  or argmax-masked. With the out-of-band lineage ledger, 24/24 were refused. Integrity of a protected state needs a
  digest held outside the state file — [EMP-ours] results/RES-F/INTEGRITY/SUMMARY.md.
- [C-RESF-8] numpy SIMD dispatch AVX-512 → AVX2 (`NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"`) changed
  output bits of the protected read path in a fresh process. The softmax uses np.exp. The guard detected the
  environment change and served at the explicit "tolerance" level in 8/8 trials; it never claimed bitwise.
  Two threads changed no bits:
  - BLAS-free kernel: thread pools are declared irrelevant; served bitwise.
  - BLAS kernel: downgraded to tolerance with bitwise-equal outputs.

  — [EMP-ours] results/RES-F/INTEGRITY/integrity.json.
- [C-RESF-9] Which libraries happen to be loaded in a process is not part of a kernel's closure. In the
  coordinator's pytest-xdist run, scipy's OpenBLAS pool was loaded in the test worker (via scipy.linalg) but not in
  the fresh child. An environment fingerprint over ALL thread pools therefore downgraded a bitwise-identical fresh-
  process result to "tolerance". That is a false downgrade, never a silent pass. It is fixed by scoping
  environment items to the kernel's declared dependencies, by shared-library path. clr.verify.numerical_env has the
  same property for any caller that compares whole fingerprints — [EMP-ours] reproduction in
  src/clr/routing/PROGRESS.md; [CODE src/clr/protect/guard.py `_env`].

### E-B3 — protected samples vs capability (RES-F-EB3, clr.evalx)
Setting: separate-process evaluator, BOUNDARIES (labelled), 30 tasks, 16 protected samples per task, 3 dev seeds.
- [C-RESF-10] Exact protection of finite samples did not retain the capability. In every protected learner the
  protected split's score never moved (F = 0; evaluator-recomputed integrity: anchor banks unchanged at every check).
  The final protected − fresh-sample (sealed) gap, mean over seeds:
  - projected Adam 'both': 0.07;
  - both + closed-form admissible head: 0.76;
  - the same + silent growth: 1.19;
  - frozen random trunk + closed-form head: 0.92.

  Fresh-sample mean forgetting: 'both' 0.027, closed-form head 0.630. Boundary and unseen-region splits were lower
  still. The closed-form variants with λ = 1e-3 scored −1.0 on never-trained compositions (λ = 1: −0.12;
  'both': 0.18). The unprotected exact joint ridge
  on fixed random features (analytic RF 1024) was best on every split: protected 0.98, sealed 0.92,
  boundary 0.79, unseen region 0.63, novel compositions 0.57, forgetting 0.022 — [EMP-ours]
  results/RES-F/EB3/ANALYSIS.md, analysis.json.
- [C-RESF-11] Answer to the brief's question: a closed-form admissible step on the head plus projected steps below
  does NOT beat projected Adam ('both'). Two things limit both of them:
  - Acquisition: early on, both acquire new tasks equally well (sealed 0.88 and 0.90 in the first third of the
    tasks). Both collapse once the 16-anchors-per-task budget exhausts the 257-dimensional sites (H3 A4): −1.00 and
    −0.80 in the last third.
  - Retention: the minimum-norm admissible update fits each segment exactly (protected R² ≈ 1.0) but moves fresh
    inputs of old tasks. That is the THEORY-R2 §7.5 leverage effect, here 0.63 forgetting against 0.027.

  Adding 8 silent units per protection does not restore acquisition: 16 new constraints per task outpace 8 new
  dimensions — [EMP-ours] results/RES-F/EB3/ANALYSIS.md.

### Component D — routing (RES-F-ROUTE, in-process evaluator-side harness; RES-F-ROUTE-EVALX via clr.evalx)
- [C-RESF-12] On E-B5 'history' (3 regimes, same input law, conflicting mechanisms, the regime inferable only from
  the 4 action–outcome pairs carried by each query) a contextual Bayesian router reached final sealed R² 0.982 ±
  0.019. The routers involved:
  - the contextual Bayesian router: sticky HMM over NIG modules plus a "new" state, fixed-lag smoothed assignment,
    p(k | window) ∝ p(window | k) p(k);
  - the diagnostic ORACLE, for reference: 0.984 ± 0.014.

  Results, 3 seeds, no labels, boundaries or mechanism ids:
  - final-query routing accuracy 1.000, 3–4 modules for 3 regimes, commit purity 0.995;
  - x-only routers stayed at chance: fixed content-addressed routing 0.348, learned sparse gate 0.369, global
    model 0.333;
  - their R² was −0.23, −0.47 and 0.04.

  clr.evalx reproduced these final scores to 3 decimals, with bitwise kill-and-restart and no leak, canary or purity
  flag — [EMP-ours] results/RES-F/ROUTE/SUMMARY.md, results/RES-F/ROUTE-EVALX/ANALYSIS.md.
- [C-RESF-13] RI bounds checked empirically:
  - Leak detector (RI §6.3): for all 10 honest routers, P0(err) + P1(err) was 0.985–1.012 (3 seeds each, 2,000 test
    episodes), with 0/30 flagged. The ORACLE scored 0.031 and was flagged in 3/3.
  - E5-indistinguishable: no honest router exceeded the Bayes predictor of the public observation; learner − Bayes
    ≤ 0 within CI. The ORACLE was +0.90 above it.
  - E-B6 silent switches: the Bayesian router recovered from a recurrence in 16 samples, exactly the first 16-sample
    event. Every history-based router must misroute that event (Thm R1 at event granularity).

  The per-observation KL between regimes was 200–500 nats, so the Thm Q3 window bounds are vacuous. The measured
  latencies come from the switch itself, the lag and the 4-pair window: E5 recurrence 2.9 samples. They do not come
  from information limits — [EMP-ours] results/RES-F/ROUTE/SUMMARY.md.
- [C-RESF-14] Compositional per-channel routing pays off only under sparse mechanism shifts.
  - E-B6 sparse: prequential MSE 0.038 against 0.043 for the joint Bayesian router, lower in 3/3 seeds; oracle 0.035.
  - E-B6 full shift: 0.065 against 0.058, worse in 3/3.
  - Recurring-old-regime R² on E-B6 recurrences (§11 F): 0.973 Bayesian, 0.979 oracle; global 0.135.

  — [EMP-ours] results/RES-F/ROUTE/summary.json.
- [C-RESF-15] Several §16 routers have failure modes on these benchmarks.
  - Versioned routers: immutable parents, copy-on-write children, a parent retired when the visit's evidence merges.
    They kept old versions intact but fragmented: 17 versions for 3 regimes on E5-history and 124 on
    E5-indistinguishable. False novelty on recurrence was 0.35.
  - The protected router kept 100% of its protected routing decisions, enforced by log-prior offsets on intruding
    modules. The offsets cost query accuracy on the noisy-cue level: R² 0.63 against 0.79 for the Bayesian router.
  - The learned history-conditioned router relied on stream evidence during training. It failed on independent cue
    queries (R² −0.30) and was unstable on E5-history (0.32 ± 2.8).
  - The prediction-error router over-spawned (up to 32 modules for 3 regimes).

  — [EMP-ours] results/RES-F/ROUTE/SUMMARY.md.
- [C-RESF-16] Unknown-context detection: the setup withheld regime 2 of E5-history from training.
  - P(new | query window) separated withheld-regime queries from known ones with AUROC 1.000 for every Bayesian-family
    router. P(new) was 0.98 on novel queries and 0.002 on known ones.
  - The uncertainty-aware router output UNKNOWN on 99.0% of novel queries and on 0.1% of known queries.
  - x-only and prediction-error routers have no novelty signal: AUROC 0.5.

  — [EMP-ours] results/RES-F/ROUTE/SUMMARY.md (novelty).
- [C-RESF-17] Single-example vs mixed-context batch predictions of all routers differed by ≤ 5e-15 and were not
  bitwise identical (BLAS blocking). Under clr.evalx no batch-dependence flag fired, at tolerance 1e-10 relative.
  Bitwise batch invariance needs the fixed-shape evaluation protocol of clr.protect.guard (C-RESF-6) — [EMP-ours]
  results/RES-F/ROUTE-EVALX/ANALYSIS.md.

## open_questions.md
- [Q-RESF-1] Projecting only the first moment at a constraint change (keeping v) lowered plasticity relative to
  carrying or resetting both moments (C-RESF-4). Is a consistent second-moment treatment better? Candidates: v
  restricted to the null space, or a preconditioner computed in a null-space basis. Or does the Adam
  preconditioner inherently fight the projection?
- [Q-RESF-2] 'both' makes H3-style protected learners plastic, but the extra plasticity shows up as off-probe
  forgetting (C-RESF-2). Is there an update rule between 'both' and exact anchors that minimises the A3 / §7.5
  leverage term on the old task's input distribution rather than on finitely many probes? Example: an old-task
  residual covariance kept as a sufficient statistic.

- [Q-RESF-3] E-B3 shows that a 257-dim site holds about 16 tasks at 16 anchors each (C-RESF-11). Can protection be
  made to scale? Candidates: protect a low-rank summary (old-task residual covariance, §7.5) instead of individual
  anchors; grow units at the rate of new constraints; route to separate protected modules (keys / routers,
  Component D).
- [Q-RESF-4] Versioning by visit fragments under misspecification and indistinguishable regimes (C-RESF-15). Which
  revision test separates "statistical revision of the same mechanism" from "new version"? Candidates: a tempered or
  robust evidence ratio, or a minimum-description-length penalty.
- [Q-RESF-5] The routing bounds of theory/ROUTING_IMPOSSIBILITY.md were vacuous on E-B5 and E-B6 (KL 200–500 nats per
  observation). A benchmark level with per-observation KL of about 0.01–0.1 nats is needed to test whether routers
  approach the Thm Q3 / Q3.1 bounds.

## disagreements.md
- [D-RESF-1] H3 (C-H3-4, §4.3): "without keys exact protection lost plasticity within 0–4 tasks because of the
  plasticity–retention duality" vs RES-F (C-RESF-1, C-RESF-4, extending R2-PROT D-R2PROT-2 to the 100-task streams):
  - the early collapse is mostly the committed-only operator: 'both' raises just-trained accuracy of nsp-probe-m2
    from 0.07 to 0.52 (cig) and from 0.38 to 0.84 (perm) at equal exactness;
  - the duality binds late (gradient energy kept 0.02–0.22 at the last task) and shows as forgetting.

  Status: evidence favours RES-F / R2-PROT; open for H3's reply.
- [D-RESF-2] DIRECTIVE §18 hypothesis "a closed-form admissible step on the head plus projected steps below should
  dominate projected optimisation" vs RES-F (C-RESF-11): on E-B3 it acquires equally but forgets far more on fresh
  samples. The minimum-norm admissible update concentrates on the residual directions that old inputs share. Status:
  open. The evidence comes from one benchmark at 16 anchors per task.
