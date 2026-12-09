# ADV-MATH proposed KB entries (Round 4; for the coordinator to merge)

Format `kb/SCHEMA.md`. Checks: `reviews/R4/checks/ADV-MATH_on_VCEN_checks.*`, `ADV-MATH_on_VMWM_checks.*`,
`ADV-MATH_on_VMWM_burst.*`, `ADV-MATH_freeze_audit.md`. All [EMP-ours] items are single-reviewer, seeded, not yet
independently rerun.

## claims

- [C-ADVMATH-1] VCEN's frozen predictions verify: sha256(PREDICTIONS_FROZEN.md) = 99eeaa6b…c2d2 equals the recorded value,
  DESIGN.md §5 equals the frozen copy except one separator line, and the agent transcript orders freeze (23:03:22 UTC)
  before the first check (23:05:14). VMWM has no frozen copy or hash; its transcript shows §5 written (22:59:23) before
  the check code (23:04:04) and §5 unchanged since, but the G9 guarantee text was edited after the check without being
  listed as an amendment — [EMP-ours] reviews/R4/checks/ADV-MATH_freeze_audit.md
- [C-ADVMATH-2] VCEN's routability rule (R-a) "D_B ≥ log(1/ε_r) ⇒ misrouting ≤ ε_r" holds only for equal priors and a
  correctly specified cue model. At D_B = log 5 (Gaussian, exact): misrouting of a version with prior 0.01 is 0.30
  (0.55 at 0.001). A Gaussian (NIW) cue model of the mixture 0.9·N(0, 0.05²) + 0.1·N(10, 0.05²) vs N(0, 0.05²) is
  certified (plug-in D_B 1.73; true 0.053) and misroutes 89.7%. Plug-in D_B from a 32-64-sample window certifies
  72-80% of IDENTICAL cue laws at d_c = 21-32 — [EMP-ours] ADV-MATH_on_VCEN_checks C2
- [C-ADVMATH-3] VCEN (R-b) is implied by its own spawn test when the segment length is in samples (implied D_B
  0.625/b vs threshold 0.251/b, equal-variance Gaussians) and needs a ≥ 1.42 σ per-sample shift when read in events;
  either way it does not constrain admission as intended — [THM-ours, arithmetic] ADV-MATH_on_VCEN_checks C3
- [C-ADVMATH-4] Pooling an unroutable conflict into one sufficient statistic is irreversible without raw rows: after a
  distinguishing cue appears, pooled MSE 3.98 (= target variance) vs 0.019 for regime-versioned statistics (y = ±2x).
  "Do not version what you cannot route" trades recoverability (TX 2.8) for fewer versions; it is a design rule, not a
  corollary of RI — [EMP-ours] C6
- [C-ADVMATH-5] With estimated NIW cue models, two versions with identical cue laws do not give posterior = prior:
  d_c = 21, n = 200 per version → 22% of queries at posterior ≥ 0.9 on an arbitrary version (excess squared risk
  0.087·gap²); vanishes only as n/d_c grows — [EMP-ours] C4
- [C-ADVMATH-6] Float64 softmax margin certificates: old mixture weights change bits at a 36.70-nat gap when the new term
  is summed last with normaliser in [1, 2) (threshold 53 ln 2 = 36.737); with the new term at an arbitrary summation
  position bits change in 21% of cases at 37 nats and 0.9% at 40; with an exactly rounded normaliser (fsum) in 0.37% even
  at 50 nats. Only exact zeros or "summed last, gap > 53 ln 2" certify bitwise invariance — [EMP-ours] C1
- [C-ADVMATH-7] An axis-aligned HistoryEnvelope box certifies new regions only in box-like geometry (E-B7: 0% of new
  inputs inside). For Gaussian history (N = 10⁴, d = 2-32), 63-81% of inputs beyond the history's 99th-percentile radius
  lie inside the box; one outlier per coordinate puts 100% inside — [EMP-ours] C5
- [C-ADVMATH-8] numpy 2.5.4 `exp` and CPython libm `exp` disagree bitwise on 4.7% of arguments in [−40, 0] on this host
  (`log` 88 / 200,000; `cos` 0): bitwise claims "on any IEEE-754 platform" do not extend to computations with
  transcendental functions unless the implementation is pinned — [EMP-ours] C7
- [C-ADVMATH-9] NIG type-II-ML prior selection on noise-free realisable data does not go to the grid floor by itself:
  the selected λ scales with the noise prior b0 (3.2e-3·b0 down to the floor), and a low-energy coefficient is 95% wrong
  at b0 = 1 vs 5e-7 at b0 ≤ 1e-9 — [THM-ours + EMP-ours] C9
- [C-ADVMATH-10] VMWM's G3 squared-loss bound omits the cross term: it fails on 27% of random scalar instances (ratio up
  to 2); factor 2 or the convexity form Σ_v p_v‖μ_v − μ*‖² holds — [THM-ours + EMP-ours] ADV-MATH_on_VMWM_checks V1
- [C-ADVMATH-11] VMWM G4: a candidate statistic that includes the observations that triggered its start violates
  Ville's bound (truth = null, c = 4: 0.095 with one trigger and 0.40 with "two of three" vs e^{-4} = 0.018; predictable
  start 0.007); the tempered log-mean-exp statistic exceeds the proof's by up to (1 − η) log 3 — [EMP-ours] V3, V3b
- [C-ADVMATH-12] The 2·TV(joint law of regime and history) routing bound is vacuous at realistic horizons (10% noise-sd
  misfit: TV 0.97 at 1,000 steps while the true excess is 0); and η-tempered filtering raises misrouting by 18-54%
  relative on a correctly specified sticky HMM at η = 0.5 — [EMP-ours] V2
- [C-ADVMATH-13] Under S4 the full-history belief conditional is policy-invariant (planner NMSE 0.120 for three
  behaviour policies); a behaviour policy that sees the hidden cause biases every history-based fit (action coefficient
  0.69, Markov 0.29, true 1.0); 10% perturbation dithering N(0, 0.2²) leaves the dithered rows confounded (0.78), IV
  on the logged perturbation (1.001) or replacement dithering (1.000) recovers the effect — [EMP-ours] V6
- [C-ADVMATH-14] VMWM sealing (idle ≥ 2,000 steps) never triggers on E-B6 (longest idle gap 1,920 samples in calib/
  sparse, 1,280 in long); G5's bound is vacuous for n_v ≤ 300 at F = 37, W_max = 150 — [EMP-ours / arithmetic] V5, V7
- [C-ADVMATH-15] VMWM's change core (SYN-MECH's prototype, its well-specified null world) spawns a false mechanism
  version after 4-6 consecutive frozen or zeroed observations (2/3 seeds at k = 5, 3/3 at k ≥ 10) and after 17-20
  offset observations (+20 noise sd); 0/9 at k ≤ 3. Bounded influence per observation (G9) does not cover bursts, and
  the widened null has no stuck/offset-sensor hypothesis — [EMP-ours] reviews/R4/checks/ADV-MATH_on_VMWM_burst.*

## open questions

- [Q-ADVMATH-1] What finite-sample, prior-corrected routability certificate (cross-fitted D_B or a two-sample test with
  a stated error) should replace VCEN's (R-a), and what is its power at the bench's window sizes?
- [Q-ADVMATH-2] Is there a frequentist false-spawn bound for VMWM's gate-triggered candidates that keeps fast detection
  (statistic after the gate) — and how much detection delay does excluding the trigger cost on CD-SUITE?
- [Q-ADVMATH-3] For CAM, which action sources see context the world model does not (S4 audit), and can their actions be
  logged with exogenous replacement dithering at acceptable cost?
- [Q-ADVMATH-4] Should "not worth it" predictions be re-registered as equivalence tests with stated power before Round 5?

## disagreements

- [D-ADVMATH-1] SYN-VCEN: "Do not version what you cannot route" is a corollary of RI Cor R1.2/R1.3 [THM-ours] vs
  ADV-MATH: it is a design heuristic; pooling destroys recoverable knowledge if a distinguishing channel appears later
  (C6), and as specified (R-a/R-b) it neither blocks unroutable versions (C2c, C3) nor guarantees routability (C2a, b) —
  open
- [D-ADVMATH-2] SYN-VCEN: G1.4 sealed versions recoverable within β = 0 vs ADV-MATH: selecting the right snapshot among
  O(M log n) needs β = O(B² log(N/δ)/ε²) labelled samples; β = 0 is an oracle choice — open
- [D-ADVMATH-3] SYN-MECH: "action dithering keeps S4 and positivity true by construction" vs ADV-MATH: perturbation
  dithering of a confounded base action stays confounded (V6); only replacement or IV on the logged perturbation works
  — open
