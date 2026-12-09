# ADV-MATH on VMWM — Round 4 adversarial review (guarantees, proofs, scope of invariants)

Reviewer ADV-MATH (session 2, 2026-12-08/09; CPU 49, 1 thread). I authored no design and no Round-1 proposal. Design
under review: `reviews/R3/SYN-MECH/DESIGN.md` (Versioned Mechanism World Model, incl. Appendix A) and its check
`checks/cd_suite.py`. Lens: guarantees G1-G9 restated, hidden assumptions, counterexamples, consistency with
`theory/ROUTING_IMPOSSIBILITY.md` (RI), `theory/FORGETTING_TAXONOMY.md` (TX), `reviews/R2/THEORY-R2.md` (TR2).
Executable checks: `reviews/R4/checks/ADV-MATH_on_VMWM_checks.{py,out,json}` (V1-V7, ≈ 6 CPU-min) and
`reviews/R4/checks/ADV-MATH_on_VMWM_burst.{py,out,json}` (SYN-MECH's own prototype, imported read-only) [EMP-ours,
single reviewer, not yet independently rerun]. Freeze evidence: `reviews/R4/checks/ADV-MATH_freeze_audit.md`.

---------------------------------------------------------------------------------------------------------------------

## 1. Faithful restatement

VMWM accumulates **mechanisms** (per-variable conditional laws) rather than tasks. Per variable, a forward filter over
(version × reliability state ρ × drift flag) is the only routing object; there are no identification windows (C1).
A new version must beat a **widened null** — the filter mixture, a "same mean, re-estimated variance" hypothesis and a
drift tracker — by τ_new + log R_eff on robust (ε-contaminated, η-tempered) likelihoods (C2). Sleep phases merge,
split/unmerge from an evidence log and self-calibrate τ_new by residual bootstrap (C3). Templates are shared across
variables through role-aligned merges (C4); parent pools are screened (C5); features grow per template with exact
backfill (C6). Planning uses P(o′ | H, a), claimed policy-invariant under sequential ignorability S4 (C7), with particle
CEM, a risk penalty and an identification bonus (C8). Protection is secondary: idle mature templates are sealed
copy-on-write with closure digests.

Guarantees (DESIGN §2): G1 objective exactness per template given the assignment (tol); G2 sealed-template invariance
(region = all inputs, bitwise, conditional on selection); G3 corrected end-to-end bound; G3b plug-in routing excess
≤ 2·TV; G4 widened-null false-spawn bound; G5 reliability changes do not spawn; G6 one version per drift episode [HYP];
G7 policy-invariant identification under S4; G8 composition/planning error; G9 bounded influence of one observation.
The design states that no guarantee is a distribution-level retention guarantee without a routing term (RI Thm R1),
and keeps that promise: no retention claim relies on oracle routing (ORACLE-CTX is a labelled diagnostic).

## 2. Pre-registration audit

| item | finding |
|---|---|
| frozen copy / hash | **none**. The claim "predictions frozen before a feasibility check" (commit 2c741a9da message) cannot be verified from the repository: design, predictions, check and results share one commit |
| actual order (transcript, read-only; `checks/ADV-MATH_freeze_audit.md`) | §5.0-§5.8 (all benchmark predictions and P-CD-1..6) appended 22:59:23; `cd_suite.py` first written 23:04:04; frozen run 23:11:28; results appended 23:21:44. **The predictions preceded the check.** Replaying the writes reproduces the pre-check §5; it differs from today's §5 only by a separator line (sha256 of the reconstruction recorded in the audit file) |
| disclosed amendments | A1 (episode thresholds 5 nats → τ_new + log R_eff), A2 (lag-free provisional commits for young versions), A3 (sleep merge required), A4 (CD-SUITE rerun on fresh seeds) |
| **undisclosed post-check edit** | at 23:22:22/32 the G9 row was changed from "the cap is ≈ 7 nats, so one observation can **never** spawn at τ′ ≥ 10" to the qualified "… cannot reach τ′ = 11.1 unless a hypothesis' mean sits > ~70 predictive sd away", and §1.3's influence formula was corrected. These are corrections toward accuracy, but they are guarantee edits made after data and are not listed among A1-A4 |
| dev-seed tuning | four defects were fixed on seed 0 *of the same scenario generators*, including a threshold change that is a design change (A1). Seeds 1-4 are fresh draws of identical generators: a dev/test split, not an out-of-family test. Disclosed |
| refutation clauses | most predictions leave a wide dead zone between the predicted value and the refutation threshold: P-B4-1 ≥ 0.80 vs "upper CI < 0.70"; P-B4-2 ≥ 0.75 vs "< 0.50"; P-B4-3 ≥ 0.60 vs "< 0.30"; P-B4-4 ARI ≥ 0.80 vs "< 0.60"; P-B5-4 ≥ 0.85 vs "< 0.65"; P-B6-1 ≥ 0.90 vs "< 0.80"; P-B6-2 ≥ 0.80 vs "< 0.60"; P-B9-1 ≥ 0.70 vs "< 0.50"; P-B10-2 ≥ 0.75 vs "< 0.55". Whether "< x" refers to the mean or a CI bound is unstated ("these usually concern the upper end of the CI"). P-B4-5's worst-task part (≤ 0.05) and P-B3-1 have no refutation clause; P-B10-11's "+0.08" margin never enters its refutation ("≤ the best baseline at 2 of L3-L5"). Every one of these is falsifiable, but only by a large miss |

## 3. Objections, each with a counterexample

### O1. G4 (widened-null false-spawn bound): the proof does not cover the design's own start rule  [EMP-ours, V3]

Restated: for a candidate started at a stopping time u, P(spawn | F_u) ≤ e^{−(τ′−ρ)} + P(sup Reg(N̄) ≥ ρ), via Ville on
Z_t = Π_{r=u}^t (q_r/p*_r)^η (App. A.2(ii); extends TR2 §7.3, which assumes a fixed start).

Hidden assumption: Ville needs Z to start at 1 *after* the stopping time, i.e. the statistic may not contain the
observations that decided u. VMWM starts a candidate "when |z| > 2.5 twice in 3 steps" and accumulates "over y_{u:t}";
the prototype starts at the gate time t and includes y_t in the candidate's likelihoods [CODE
reviews/R3/SYN-MECH/checks/cd_suite.py:241-257]. The triggering observations are selected to be surprising under the
null, so their likelihood ratio is not a supermartingale increment. Monte Carlo (V3; truth = null = N(0,1), so Reg ≡ 0
and the bound reduces to Ville's e^{−c}; fresh Gaussian-mean candidate, prior variance s0²; sup over 150 steps;
400,000 paths per cell):

| start rule (s0² = 4) | P(sup S ≥ 2) | ≥ 4 | ≥ 6 |
|---|---|---|---|
| Ville bound e^{−c} | 0.135 | 0.018 | 0.0025 |
| statistic starts after the gate (predictable) | 0.055 | 0.0070 | 0.0009 |
| one triggering observation included | **0.73** | **0.095** | **0.013** |
| "twice in 3 steps", both included | **0.83** | **0.40** | **0.16** |

(s0² = 1 and 25 give the same pattern.) The violation factor grows with c (65× at c = 6 for the design's rule). With
contamination each included trigger is worth at most the G9 cap (≈ 7.1 nats), so the honest bound for the design's
rule is e^{−(τ′ − ρ − 2·7.1)}, vacuous at τ′ = 11.1. **Fix:** begin every candidate's statistic strictly after the
last gate observation (cheap; the check above shows the bound then holds), or keep the gate observations and add
k·cap to τ′.

Two smaller gaps in the same proof:
- **Tempering.** The decision statistic is η·L_new − log-mean-exp_c(η·L_c) (§1.4); the proof bounds η·L_new −
  η·log-mean-exp_c(L_c). By the power-mean inequality the implemented statistic is larger by up to (1 − η)·log 3
  (V3b: maximum gap 0.330 at η = 0.7 and 0.549 at η = 0.5, equal to the bound). Add (1 − η) log 3 to τ′.
- **Multiplicity.** R_eff is "the number of candidate starts in the current calibration period", which is random and
  known only at the end of the period. Charging the running count gives Σ_k 1/k (logarithmic growth), not a constant.
  Use a fixed per-period cap or an alpha-spending sequence.

### O2. G3 (squared-loss end-to-end bound) is false as written  [EMP-ours, V1]

Stated: E‖ŷ − μ*‖² ≤ E[Σ_v p(v|q)‖μ_v − μ_{v*}‖²] + E‖μ_{v*} − μ*‖² "(Jensen)". With ŷ = Σ_v p_v μ_v the error is
a + b with a = Σ_v p_v(μ_v − μ_{v*}), b = μ_{v*} − μ*; Jensen bounds ‖a‖², but the cross term 2⟨a, b⟩ is dropped.
Counterexample: μ* = 1, μ_{v*} = 0, μ_v = −1, p_v = ½ → LHS 2.25 > RHS 1.5. On 200,000 random scalar instances the
statement fails in **27%**, with LHS/RHS up to 2.0. Correct forms (0 violations): the same with factor 2 on both terms,
or the convexity form E‖ŷ − μ*‖² ≤ E Σ_v p(v|q)‖μ_v − μ*‖². The clipped-loss half of G3 (TR2 §7.11) is for hard
routing; VMWM predicts with the mixture, for which "misrouted" is undefined, so the convexity form is the one to use.

### O3. G3b (plug-in routing excess ≤ 2·TV) is valid but vacuous, and does not describe VMWM's filter  [EMP-ours, V2]

The proof (App. A.1) is correct: |R_P(δ) − R_P̂(δ)| ≤ TV for any rule, so R_P(δ̂) ≤ R_P(δ*) + 2TV. Two problems:
1. **The TV is over the joint law of (regime, entire history).** For any fixed per-step misfit it tends to 1 with the
   history length. V2a: regimes N(±1, 1), model noise sd 1.1 (a 10% misfit): TV = 0.50 at 100 steps and 0.97 at 1,000,
   so the bound is 1.93 — while the MAP rule (sign of x) is unchanged and the true excess is **exactly 0**. Replacing
   the joint TV by the expected TV of the *posteriors*, 2·E_H[TV(P(κ_t | H_t), P̂(κ_t | H_t))] (same proof,
   conditionally on H_t), gives a bound that can be small; the joint-TV version cannot support "the remaining routing
   error is model misfit" quantitatively.
2. **VMWM's filter is not the plug-in Bayes rule even when the model is exactly right.** The forward recursion uses ℓ̃
   (η-tempered, ε-contaminated likelihoods) with an untempered sticky transition prior. V2b: a correctly specified
   2-state sticky HMM (hazard 1/200, emissions N(±δ, 1), 200,000 steps): MAP misrouting rises from 9.20% to 10.9%
   (δ = 0.3), 3.29% to 4.59% (δ = 0.6) and 1.27% to 1.95% (δ = 1.0) at η = 0.5 (+18% to +54% relative); ε = 0.01 adds
   ≤ 0.08 points. So "the RI lower bounds are attained" and "windows add nothing a correct filter lacks" hold only at
   η = 1, ε = 0. Online η-selection by prequential score should reach η = 1 under correct specification, but only
   asymptotically. Robustness has a measurable routing price; it should be reported, not argued away.

### O4. G7 (policy invariance under S4): correct, but S4 is exactly what fails in CAM, and dithering by perturbation does not restore it  [EMP-ours, V6]

Restated: if actions depend only on the observable history and independent randomness (S4), P(o_{t+1} | H_t, a_t) is the
same under every such policy (App. A.3: policy factors cancel in P(z_t | H_t)). V6 builds a linear-Gaussian world with a
hidden AR(1) common cause z (s′ = 0.5s + a + z + 0.1ε, z′ = 0.9z + 0.2ξ) and evaluates do-predictions under a planner
policy after fitting on data from different behaviour policies (60,000 steps each):

| fitted model (VMWM template class) | NMSE under the planner, behaviour = feedback −0.6s / +0.4s / open loop | behaviour sees z (S4 violated) |
|---|---|---|
| full-history belief E[z_t \| H_t] (the G7(a) object) | **0.120 / 0.120 / 0.120** (coef on a 0.998 / 1.000 / 0.999) | 0.182 (coef on a **0.69**) |
| Markov template (parents s_t, a_t) | 0.353 / 0.404 / 0.365 | 0.591 (coef 0.29) |
| + innovation feature r_{t−1} (§1.9) | 0.304 / 0.135 / 0.149 | 0.626 |
| + two lags | 0.120 / 0.120 / 0.120 | 0.180 |
| true belief conditional (reference) | 0.120 | — |

1. **G7(a) is confirmed** where it applies: the full-history conditional is policy-invariant to three decimals.
2. **VMWM fits truncated templates**, so G7(b) is the operative statement, and its bound (TV between truncated beliefs
   under two policies) cannot be estimated from one policy's data. Here two lags recover the belief, but the
   innovation feature r_{t−1} is erratic across behaviour policies (0.13-0.30); screening must decide between them on
   data from a single policy.
3. **S4 is the load-bearing assumption, and it fails in the intended deployment.** In CAM, ≈ 70% of actions came from
   frozen-backbone in-context generation (AUDIT-1, run 22; DIRECTIVE Part 5 §6), i.e. from a policy that sees context the world model does
   not. When behaviour depends on the hidden cause, every history-based fit is confounded (coefficient on a 0.69 or
   0.29 instead of 1.0; planner NMSE 0.18-0.63 vs 0.12). No amount of history fixes this.
4. **"Action dithering keeps S4 and positivity true by construction" (§1.9) is false for the specified dithering.**
   Perturbing 10% of actions by N(0, 0.2²) leaves them correlated with the hidden cause through the base action: OLS on
   the "dithered/interventional" rows gives **0.78** (true 1.0). Using the logged perturbation as an instrument (2SLS)
   gives **1.001**; replacing (not perturbing) the action gives **1.000**. The interventional-only statistics must
   either store the perturbation and use it as an instrument, or dither by replacement. Positivity from N(0, 0.2²)
   perturbations is local (± 0.2 around the base action), whereas CEM proposes actions anywhere in the box.

### O5. G2 (sealed-template invariance) never engages on the bench's retention streams  [EMP-ours, V7]

G2 is sound as an integrity statement (copy-on-write + closure digest; bitwise under a pinned environment, all inputs,
conditional on selection). But sealing requires "mature and idle for T_idle = 2,000 steps". On E-B6 (the recurrence
family) the longest idle gap of any regime is **1,920 samples** in `calib` and `sparse` and **1,280** in `long` (generator
defaults, `src/clr/bench/eb06_revision.py:33,46-47`); in events (batch 16) it is 120 / 80. No template is ever sealed, so
every E-B6 / E-B4 retention prediction rests on unsealed, continuously updated templates plus routing (G1 + G3), with no
structural protection. Shared templates add a second gap: G2 protects the template object, while whether a variable
still uses the sealed parent after another variable's evidence creates a child is binding (routing) state, which is
unprotected by design (§1.12).

### O6. G5 (reliability changes do not spawn) is vacuous for young and newly compiled versions  [THM-ours + arithmetic, V5]

The bound is e^{−τ′ + ½log W_max + ½tr(Λ⁻¹G) + C} with tr ≈ W_max·F/n_v. With the design's F = 37, W_max = 150,
τ′ = 11.1, C = 0: bound = 1 at n_v ≤ 300, 0.048 at 500, 0.0030 at 1,000. Versions compile at n_c = 200, so a
reliability episode in a version's first ≈ 500 commits is not covered — precisely the young-version regime where the
check found its remaining false events (§5.9 item 2). The derivation also substitutes the *posterior-expected* regret
(a mutual information) for the high-probability event P(sup Reg ≥ ρ); an expectation needs Markov's inequality or a
concentration argument there. Under a fixed θ* the Mahalanobis term has mean F/2 = 18.5 nats > τ′, so the frequentist
version is vacuous — the design says so and relies on self-calibration (§1.8), which is empirical, not a guarantee.

### O7. G9 holds per observation; bursts are not covered  [EMP-ours, V4 + burst test]

V4 confirms the cap: 7.04-7.12 nats at q_out scale = 10 × predictive sd (ν = 3 or 40), reaching τ′ = 11.1 only when
q_out's scale exceeds ≈ 1,000 predictive sd (e.g. a variable whose versions have very different noise scales). The
statement should name that condition next to the "70 sd" one. Bounded influence *per observation* says nothing about
a short burst of faulty observations, and §1.13 assigns isolated outliers to contamination and noise changes to ρ, but
a stuck or offset sensor is neither.

**Burst test with SYN-MECH's own prototype** (`checks/ADV-MATH_on_VMWM_burst.py`; `VMWMCore` from
`reviews/R3/SYN-MECH/checks/cd_suite.py` imported read-only; its well-specified `null` world, where every spawn is
false; var0's observation corrupted for k consecutive steps from t = 1500; held-out seeds 1-3):

| fault (k steps) | 1 | 2 | 3 | 5 | 10 | 20 | 40 |
|---|---|---|---|---|---|---|---|
| frozen sensor (repeats last reading) | 0/3 | 0/3 | 0/3 | **2/3** | **3/3** | **3/3** | **3/3** |
| stuck at 0.0 | 0/3 | 0/3 | 0/3 | **2/3** | **3/3** | **3/3** | **3/3** |
| offset +1.0 (20 noise sd) | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | **3/3** | **3/3** |

(entries: runs with a false spawn.) A frozen or zeroed sensor creates a mechanism version after **4-6 faulty
observations** (spawn at t = 1503-1506); a constant offset after 17-20. No drift or reliability episode absorbs these:
the reliability hypothesis keeps the mean, the drift tracker is too slow, and contamination caps each observation, not
the run. The filter switches back when the fault ends, and the fault version stays in the library (the prototype has
no sleep merge; a merge would not absorb it either, because the fault law genuinely differs). Under DIRECTIVE §15
step 1 these are observation-reliability events, not mechanisms. A "stuck / offset sensor" hypothesis in the widened
null (same mean function, observation replaced by a constant or shifted by a constant, one or two extra parameters) is
the natural fix; CD-SUITE should include such bursts before any benchmark run.

### O8. Smaller points

- **G1** holds for the *committed* multiset; with fixed-lag commits (W = 20) and the measured 6-8-step detection delay
  the lag is long enough, but A2's lag-free provisional commits for young versions rely on `retract`, which is
  tolerance-exact in float64 (bitwise only in canonical mode).
- **Query mode** (`current` vs `independent`) is declared per evaluation, as in VCEN: E-B4/E-B9 retention numbers are
  claims about independent mode, while CAM is current mode.
- **G8** uses ε_j measured under the planner's own occupancy; CEM concentrates on actions where the model is most
  optimistic, so ε_j must be measured on the planned support (the positivity guard addresses this only through
  leverage).

## 4. What survives, with exact scope

| guarantee | survives as | scope |
|---|---|---|
| G1 | yes | per template, objective level, on the committed (weighted) multiset; tol in float64, bitwise only with canonical accumulation; assignment path-dependent |
| G2 | yes, but inactive on bench streams | family A, all inputs, bitwise under a pinned environment, conditional on selection; T_idle never reached on E-B6 (O5) |
| G3 | no as written | correct with factor 2, or in the convexity form Σ_v p_v‖μ_v − μ*‖² (O2) |
| G3b | yes, vacuous | valid inequality; useful only in the posterior-TV form; does not describe the tempered/contaminated filter (O3) |
| G4 | no for the stated start rule | holds if the statistic starts strictly after the gate observations and τ′ absorbs (1 − η)log 3 and a fixed multiplicity charge (O1) |
| G5 | partly | mature versions only (n_v ≳ 500 at F = 37); Bayesian-average regret, not a high-probability bound (O6) |
| G6 | [HYP] | supported on synthetic drift in 5/5 seeds by the authors' check |
| G7 | (a) yes | under S4, for the full-history conditional; VMWM's truncated templates fall under (b), whose bound is not estimable; perturbation dithering does not restore S4 (O4) |
| G8 | yes [THM-src] | on the planned support |
| G9 | yes | one observation; a 4-6-step stuck-sensor burst spawns a false version in the authors' prototype (O7) |

No guarantee requires oracle routing; none is a distribution-level retention guarantee, as the design itself states.

## 5. Minimal decisive Round-5 experiment (VMWM vs REX vs MLP+replay at matched memory)

**Question.** Does a mechanism-first world model with windowless latent-cause filtering beat a history-conditioned
network and a replay-trained encoder with an exact readout when regimes recur silently and behaviour data are
confounded?

**Design.** E-B6 `long` (supervised, silent recurrence) and E-B10 L4/L5 (offline proxy + interactive, confounders,
delays), all agents at matched total persistent bytes (VMWM in mode C with its reservoir counted; REX; B-MLP-H; B-MLP)
and identical CEM budgets; 5 sealed seeds; dev tuning on seeds 0-2/100 with one shared configuration. Added arms for
this review: (i) VMWM with the gate-excluded spawn statistic (O1); (ii) η fixed at 1 vs online η (O3); (iii) E-B10
offline data collected by two behaviour policies, one using only observables (S4 holds) and one using the hidden
confounder (S4 violated), with replacement dithering vs perturbation dithering (O4); (iv) CD-SUITE plus stuck/offset
bursts before any benchmark run (O7).

**Success for VMWM** (pre-registered): normalised interactive return ≥ max(REX+CEM, B-MLP-H, B-MLP) + 0.08 at L4 **and**
L5, paired 95% lower bound > 0; E-B6 median prequential NMSE ≤ B-MLP-H / 1.5; do-prediction NMSE under the planner
degrades by less than B-MLP-H's when the behaviour policy violates S4. **Refutation**: the design's kill criterion 2
(B-MLP-H within 1.5× median NMSE on E-B6 and E-B10 L4-L5) or VMWM ≤ the best baseline at 2 of L3-L5.

## 6. Verdict

**Proceed with named changes**, starting with the change core (CD-SUITE, A4) and E-B6/E-B4 templates; templates shared
across variables, feature growth and planning after the change core passes. Before the Round-5 freeze:
1. start candidate statistics after the gate; add (1 − η)log 3 and a fixed multiplicity charge to τ′; restate G4 (O1);
2. restate G3 in the convexity form; restate G3b with posterior TV and report the robustness price of η < 1 (O2, O3);
3. dither by replacement or store perturbations for IV; add an S4 audit (does any action source see unlogged context?)
   as a precondition of the CAM path in §7 (O4);
4. lower T_idle or define sealing by maturity alone, or state that G2 is inactive on the bench (O5);
5. scope G5 to n_v ≳ 500 at F = 37 (O6); add burst scenarios to CD-SUITE (O7);
6. commit a frozen copy with a hash before any Round-5 run; list the post-check G9 edit as an amendment (§2).
