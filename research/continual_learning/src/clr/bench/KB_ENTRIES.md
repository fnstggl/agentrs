# BENCH — proposed KB lines (session 2). Coordinator merges into kb/claims.md, kb/open_questions.md, kb/disagreements.md.

All [EMP-ours] lines below are DEV-seed calibration results (seeds 0-2, tuning seed 100) of the in-process harness
`src/clr/bench/calibrate.py` with two simple learners (RF ridge = clr.analytic.AnalyticLearner, 512 ReLU features;
replay = clr.neural_replay.Replay, MLP 128-128 + 1,000-sample reservoir), 3 seeds, NOT the independent evaluator and
NOT sealed seeds. Source table: results/bench_calibration/CALIBRATION.md.

## claims.md

- [C-BENCH-1] `clr.bench` implements the 12 decisive families E-B1…E-B12 against PROTOCOL §3 (contract
  `src/clr/bench/contract.py`, adopted as canonical by evalx CHANGELOG v1.1/v1.2): every `make(config, seed)` is
  deterministic (bitwise-identical fingerprint), training events carry only `x`, `y`, every evaluation split is
  row-disjoint from training (except the declared `protected` splits of E-B2/E-B3), dev seeds [0, 2^31) and sealed
  seeds [2^32, 2^62) are disjoint, and the privileged oracle beats the trivial predictor by > 0.5 on every family —
  [CODE src/clr/bench/*.py, tests/test_bench.py: 66 tests pass]
- [C-BENCH-2] On E-B1 (compatible linear stream, noise 0) exact cumulative RF ridge keeps ordinary tasks at R^2 = 1.000
  but loses late low-energy (variance 1e-6) independent directions (R^2 -0.32) for every lam in {1e-3, 0.1, 10}, while
  minimum-norm least squares on the same data recovers them (R^2 > 0.999): exact joint-objective equivalence with
  shrinkage is not plasticity for low-energy novelty — [EMP-ours dev, CALIBRATION.md §2; minimum-norm check in
  tests/test_bench.py::test_joint_least_squares_is_exact_on_eb1_span]
- [C-BENCH-3] On E-B7 both simple learners lose the phase-1 (inner-box, linear) capabilities after learning the
  phase-2 nonlinear relationships: RF ridge phase-1 R^2 0.97 just after training -> -0.44 at the end (MLP+replay
  0.89 -> -0.85), although the target function is stationary and the ridge solution is the exact joint optimum on its
  features: capacity-induced interference, consistent with RET-G Thm 3 — [EMP-ours dev, CALIBRATION.md §2]
- [C-BENCH-4] On E-B8 at 10,000 task shifts (stationary target f(x, e), growing mechanism library) exact RF ridge
  acquisition falls from 0.76 (first third) to 0.55 (last third) and is -0.05 on tasks with newly introduced
  mechanisms, while MLP + reservoir replay (4 steps/event) stays at 0.90 -> 0.91: in this regime the loss of
  plasticity is in the fixed-capacity exact learner, not in the replayed network — [EMP-ours dev, CALIBRATION.md §2]
- [C-BENCH-5] On E-B9 few-shot adaptation to novel causal compositions (2 events = 40 transitions), cumulative RF ridge
  is WORSE than a fresh RF ridge on the same events (0.42 vs 0.84): accumulated sufficient statistics resist
  re-fitting (negative transfer), while MLP + replay benefits from its history (0.63 vs 0.18 fresh) —
  [EMP-ours dev, CALIBRATION.md §2]
- [C-BENCH-6] On E-B6 (A->B->C->A->B, silent switches) exact cumulative ridge (gamma = 1) does not revise: current-regime
  R^2 0.23 vs 0.73 for MLP + replay, which in turn shows almost no recurrence savings (0.03) — [EMP-ours dev]
- [C-BENCH-7] The E-B5 indistinguishable control works as designed: both learners stay at or below the prior-mixture
  Bayes predictor (0.216 / 0.205 vs Bayes 0.229, oracle 0.997), and a quadratic probe decodes the regime from the
  public input at chance (|acc - 0.5| < 0.05) — [EMP-ours dev; tests/test_bench.py::
  test_indistinguishable_control_carries_no_regime_information]
- [C-BENCH-8] If the observation history carries no information about the latent regime (p(public history | r)
  independent of r), the posterior over r equals the prior for every learner, so no predictor beats the prior-mixture
  Bayes predictor sum_r pi_r f_r(x) in expected squared error; E-B5 'indistinguishable' instantiates this — [THM-ours,
  two-line argument in src/clr/bench/eb05_context_conflict.py docstring; the general statement is the subject of
  THEORY-R2's routing-impossibility result]
- [C-BENCH-9] E-B2 bounds: for N facts with Gaussian values independent of the keys, a linear readout on D fixed
  generic features explains in expectation D/N of the stored-fact sum of squares (projection onto a D-dimensional
  column space); Fano bounds accuracy by h(1-a) + (1-a) log2(C-1) >= log2 C - B/N for B persistent bits —
  [THM-ours, src/clr/bench/eb02_capacity.py docstring; numeric checks in tests/test_bench.py::test_eb2_bounds]
- [C-BENCH-10] Save -> fresh interpreter -> load reproduces both simple learners' predictions bitwise (6/6 runs,
  same thread count, max abs diff 0) on E-B11/E-B4 — [EMP-ours dev, CALIBRATION.md §3]
- [C-BENCH-11] E-B12 on base E-B4 with strict accounting (every persistent array, incl. Adam moments, preallocated
  replay buffer and the random-feature matrix): MLP + replay is at or above dense-statistics RF ridge at every budget
  from 16 KiB to 4 MiB (largest gap at small budgets) — dense O(D^2) statistics are expensive per byte —
  [EMP-ours dev, CALIBRATION.md §4]
- [C-BENCH-12] Difficulty calibration: no E-B family is trivially solved (both normalised scores >= 0.95) or
  impossible (both <= 0.05) for the two simple learners; the only "trivial" preset is the deliberately easy entry level
  E-B5 'observable' — [EMP-ours dev, CALIBRATION.md §1]

## open_questions.md

- [Q-BENCH-1] E-B10 levels 2, 4, 5 need observation HISTORY at decision time, but `clr.planning.run_control_stream`
  gives agents only [o, a, ctx]; should the evaluator extend `AgentView` with a public history window, or are levels
  2/4/5 run with stateful agents only? (owner EVAL-HARDEN / IMPL-W follow-up)
- [Q-BENCH-2] E-B8 fresh-learner matching: the "fresh" baseline currently re-uses the cumulative learner's tuned
  hyper-parameters (lam = 10 tuned for 1,000 shifts is far from optimal for a 32-sample fresh ridge). Should §11 D
  ratios use a separately tuned fresh learner (fairer, more compute)?
- [Q-BENCH-3] E-B8 shows no loss of plasticity for MLP + replay at 10,000 shifts with a fixed input distribution.
  Which additional non-stationarity (input-distribution drift, target-scale drift, label permutation) is needed for
  the plasticity question of DIRECTIVE §21 to be decisive on this benchmark?
- [Q-BENCH-4] E-B7 phase-1 capabilities have small output variance (R^2 is computed per capability), so small absolute
  errors read as large R^2 losses. Report absolute MSE next to R^2 for E-B7, or rescale phase-1 targets?

## disagreements.md

- [D-BENCH-1] "Exact cumulative (FTL / ridge) learning never forgets relative to joint training" (IMPL-W, X1) vs
  BENCH dev evidence that the exact joint optimum on fixed features loses old capabilities under capacity pressure
  (C-BENCH-3) and loses plasticity at long horizons (C-BENCH-4) and in few-shot adaptation (C-BENCH-5) — status: not a
  contradiction of the joint-equivalence theorem, a disagreement about what it implies for retention and plasticity;
  to be settled on sealed seeds with the screened survivors.
