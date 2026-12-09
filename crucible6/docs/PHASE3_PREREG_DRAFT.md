# DRAFT — NOT REGISTERED

# Phase 3 preregistration draft: the confirmatory elementary-discovery comparison (Gate 3)

**Status: DRAFT, revision 2. Nothing here is registered and nothing has been run.** No world was minted, no salt was
generated, no learner was trained and `docs/EXPERIMENT_REGISTRY.json` is unchanged. Inputs that are still being produced
are marked slots, `[[SLOT: name — filled by <source>]]` (index in section 10). The draft becomes a registration only
through the order in section 6.7: slots filled, independent review, lead's DECISION_LOG entry, registry commit.

* Author: WS-P3, branch `c6/p3-1`. Revision 1: 9ab2a664e (from feat c1684d4ab). Revision 2: this file, after merging
  origin/feat dec4bad94 (D6-105).
* Revision 2 implements:
  * WS-REV's early adversarial review `docs/reviews/REV_PHASE3_DRAFT.md` (c6/rev-1 a2d4c1512; verdict "needs revision");
  * the lead's rulings of D6-106 (relayed by the coordinator; the DECISION_LOG entry was not yet on feat at writing);
  * WS-DX E2 (c6/dx-2 1adb878b5; DISCOVERY_PROTOCOL 8.10).

  Section 11 maps every review item and ruling to its resolution.
* Governing text: RECOVERY_DIRECTIVE section 22, Gate 3 ("Complete preregistered comparative experiments using
  independently sealed worlds. Determine whether CAM learns faster, slower or no differently from competing
  architectures."), sections 6, 13, 14 and 21; DECISION_LOG D6-88 to D6-106, in particular D6-90 ruling 3, D6-101,
  D6-102, D6-103, D6-104 and D6-106.
* Inputs read:
  * Phase 2: `experiments/discovery/phase2/PROTOCOL.md` and its driver, `docs/PHASE2_PILOT.md`,
    `docs/reviews/REV_PHASE2_PILOT.md`, `docs/DIAGNOSIS_PHASE2.md`;
  * verifier: `docs/DISCOVERY_PROTOCOL.md` (4.4, 8.4-8.10, 9, 11-13), `discovery/{disc_verifier,verifier,levels,scoring}.py`;
  * statistics: `docs/STAT_C6SCI3.md`, `docs/reviews/REV_C6SCI3.md`, `docs/STAT_C6SCI3_A2.md` (c6/stat-1 9f9a97036);
  * interfaces: `docs/INTERFACE_CONTRACTS_v5.md`, `env/experience.py` (LEARNER_BATCH_KEYS);
  * registration and sealing: the L4-T entry with `scripts/l4_seal.py` and `evalx/l1a2_sealed.py`,
    `tests/test_evalx_registry.py`;
  * other workstreams: WS-DX E2 (c6/dx-2), WS-CAMV (c6/camv-1), REV_PHASE3_DRAFT and its evidence.
* Companion script: `experiments/discovery/phase3/estimate.py` (compute plan and provisional precision from committed
  numbers only; standard library; under a second).
* The sealed directory was never opened. The sealing mechanism is described from code and documents only.

## 0. The design in one table

| item | draft choice | where |
|---|---|---|
| confirmatory question | on **A2-intake only** (the one Family A v2 type whose primary manifestation the declared intake signal rewards): does CAM-baseline (adapter 6.0, as vendored, untuned) learn faster, slower or no differently than recurrent PPO, wm_dreamer and ppo_icm (untuned), at equal active-transition experience up to 3e6? Thermal, ignition, mixing and catalysis are reported, objective-limited, never confirmatory | 1.1, 1.7 |
| discovery readout | per type and arm: time to first VERIFIED D3 (DISC_D3 v3) on a 4-point claim grid (1e5, 3e5, 1e6, 3e6), interval-censored; a claim stands only if the arm, **re-trained from scratch with 5 fresh seeds**, is VERIFIED at the same checkpoint on an independent sealed confirmation block | 1.3 |
| primary contrast | delta = AUC(CAM) - AUC(X); AUC = log-experience-weighted mean caused-rate gain over the arm's own initial weights on the sealed fresh block; world-paired cluster bootstrap (worlds x seeds), 10,000 resamples | 1.4 |
| verdicts | FASTER / SLOWER (Holm, CI95, 4 of 5 seeds); NO DIFFERENT only if the AUC TOST AND a TOST at every claim checkpoint pass (margin 0.05 caused-rate gain); **NOT ANSWERED (floor)** when neither arm's gain is distinguishable from 0 (below m*); else INCONCLUSIVE | 1.4 |
| multiplicity | Holm only within the contrast families (F1: A2-intake x 3 competitors; F2: the other types x 3, reported, objective-limited, not confirmatory); discovery claims are controlled by the mandatory fresh-seed confirmation | 1.4, 5.3 |
| arms | random, frozen (PPO-RNN initialisation), recurrent PPO, CAM-baseline 6.0, wm_dreamer, ppo_icm; CAM-improved variants only in a separate registration | 2 |
| hyperparameters | untuned for all: no arm uses a value selected on any Family A run | 2.2 |
| worlds | Family A v2, all five types; 1,024-world A2-mixed training pool; per type sealed fresh and test-novel blocks of 64 worlds; an independent confirmation pair of 64 + 64 | 3 |
| sealing | three salts committed before any run; evaluation blocks minted only after every training run has ended and every checkpoint hash is committed; the launcher refuses to train once a mint receipt exists; during verification learner code runs in a separate process that receives only learner-visible data | 3.2-3.4, 6.2 |
| seeds and episodes | 5 learner seeds per arm (50-54; confirmation 60-64); 4 episodes per world for every arm, CAM included | 4.1 |
| budgets | B_common = 3e6 for every learning arm; PPO and ppo_icm extended to 1e7 (descriptive only) | 4.2 |
| compute | about 433 CPU-h expected without a discovery (344 at CAM's packed rate); conditional confirmation up to +437 (CAM +388) spent only if a discovery occurs; about 25 h wall on a 14-CPU lane | 4.4-4.6 |
| verification | DISC_D3 v3 sha256 0c94adfd...7f934df; v3 on A v2: reference v2 VERIFIED on every type, FPR 0/220 [0, 0.017]; size, m* at W = 64 and the confirmation error: WS-STAT round 2 slots | 5 |

## 1. Questions, estimands and decision rules

### 1.1 The question

Gate 3 asks whether CAM learns faster, slower or no differently from competing architectures, on independently
sealed worlds. In Crucible terms: at equal active-transition experience, how much learning progress does CAM-baseline
make toward reproducing a hidden mechanism on sealed fresh worlds, compared with each competitor, and when does each
arm first make a confirmed D3 discovery?

**Confirmatory scope (D6-106 item 4; ruling c).** The confirmatory CAM-baseline question is **A2-intake only**: the one
type whose primary manifestation the intake signal rewards, and CAM-baseline declares no intrinsic or experimentation
drive (D6-101 ruling 1). Thermal, ignition, mixing and catalysis are measured with the same estimands and reported as
objective-limited, never as confirmatory comparative results (1.7). A discovery claim on any type is still a discovery
claim (1.3).

No directional hypothesis is registered (section 1.9 states pre-declared expectations, which are not criteria).

### 1.2 Units and notation

* **Types** t in (intake, thermal, ignition, mixing, catalysis), the Family A v2 families A2-t. Results are always per
  type, never pooled across types (D6-101 ruling 1).
* **Arms** a. CAM = CAM-baseline, adapter 6.0. Competitors X in (PPO, wm_dreamer, ppo_icm). Controls: random, frozen.
* **Experience** n = cumulative ACTIVE agent transitions (contract v5 section 6). Dead and padded slots, evaluation,
  replayed and imagined transitions are never experience.
* **Claim grid** G = (g1, g2, g3, g4) = (1e5, 3e5, 1e6, 3e6); g0 = the initial weights. Each run's checkpoint k is the
  first one the harness takes at or above g_k; its exact count is recorded and analyses use the nominal g_k (Phase 2
  rule, PROTOCOL section 5: the overshoot is under one update). The grid is fixed: no cut changes it (4.6).
* **Blocks** (section 3): F_t, the sealed fresh block of A2-t (val split, W = 64); N_t, the sealed test-novel block
  (W = 64); F'_t and N'_t, the confirmation pair (W = 64 each). Nuisance, knockout, ablation and role-twin sets derive
  from F_t (or F'_t) exactly as `DiscVerifier` derives them.
* **The metric** y[a, s, w, k] = the D3 "caused" rate of seed s's checkpoint k on world w of F_t: the fraction of the
  world's E x A = 4 x 2 agent-episodes in which the agent itself caused the A2-t record's primary manifestation, under
  DISC_D3 v3 attribution (thermal and ignition: only firings at a cell the agent APPLY_HEATed within 16 ticks; intake:
  the agent's own credited REACT; mixing and catalysis: v1 proximity). For k >= 1 it is the D3 candidate table; for
  k = 0 it is the D3 frozen-control table (1.4.1). The primary contrast and the D3 verdicts read the same rollouts.
* **The unit of analysis** is the (seed, world) cell; the world is the independent layout unit (C6-SCI-3); seeds are
  independent training runs.

### 1.3 Discovery readout: time to first confirmed VERIFIED D3 (per type and arm)

* **Primary verdicts.** At every claim checkpoint g_k of every learning arm, the D3 verdict for type t is computed by
  `DiscVerifier(cfg, F_t, ..., N_t, ..., dproto=DISC_D3_V3)` with the arm's 5 seeds (50-54) as the candidate and the
  standard controls (random on the same worlds; the arm's own initial weights, paired by seed; WAIT-only; the
  contingency-shuffled replay of its own actions), `full=False` (it stops at the first failing check). Learner code runs
  in a separate verification process (6.2).
* **Declared claim family** (D6-103 ruling 3): per learning arm, 5 types x 4 claim checkpoints = 20 claims, ordered by
  checkpoint ascending, then intake, thermal, ignition, mixing, catalysis. random and frozen: 5 claims each at g0 (known
  negatives; trip-wire O8).
* **Mandatory confirmation by independent replication** (D6-106 item 1). Let g_k* be the first claim checkpoint at
  which (a, t) is VERIFIED on F_t. The claim stands only if:
  1. arm a is **re-trained from scratch with 5 fresh seeds** (60-64; never 50-54) on the same training pool, with the
     same code, configuration and budget rules, to g_k*; and
  2. at g_k* those fresh-seed checkpoints are VERIFIED for type t on the independent confirmation pair F'_t / N'_t, with
     the fresh seeds' own initial weights as the frozen control.

  One fresh-seed re-training per arm serves every type that needs confirmation: it runs to the largest g_k* of that
  arm and keeps a checkpoint at every needed g_k*. Seeds 50-54 are never reused for confirmation. WS-REV measured that
  72-86% of seed-driven false discoveries re-confirm when the confirming checkpoints share the discovery's seeds
  (REV_PHASE3_DRAFT section 3), which is why shared-seed confirmation is not allowed.
* **T_VER(a, t)** = the interval (g_{k*-1}, g_k*] iff the claim is confirmed. Otherwise:
  * if the first VERIFIED checkpoint is not confirmed, (a, t) is reported as "first VERIFIED at g_k*, not confirmed"
    and censored at B_common, with no second confirmation attempt;
  * if no checkpoint is VERIFIED, (a, t) is right-censored at B_common.

  No exact discovery time inside an interval is claimed (RECOVERY_DIRECTIVE section 14).
* **The fresh-seed runs** are used for nothing else: no contrast, no curve, no pooling with seeds 50-54. Their verdicts
  at other checkpoints or types are not claims.
* **Error control.** The per-type false-confirmed rate under fresh-seed confirmation is measured by WS-STAT round 2:
  `[[SLOT: per-type fresh-seed confirmation error (P(false claim confirmed) per type and per learner) — filled by WS-STAT round 2]]`. No analytic independence bound is claimed; revision 1's 5 x 4 x alpha^2 bound is withdrawn (it assumed
  independence that shared seeds break; REV).
* T_VER is a verdict sequence, not an estimate. It is not bootstrapped: it is discrete, thresholded and censored, and a
  bootstrap of verdict times is a double bootstrap whose percentile interval behaves poorly. The between-arm comparison
  of learning speed is the continuous contrast of 1.4.
* **Supersedes DISCOVERY_PROTOCOL section 9 for confirmatory use** (D6-106 item 9; ruling a). Section 9's per-seed
  Kaplan-Meier time to first verified discovery is not computable for D3, which needs at least 2 seeds and is an
  arm-level verdict. For confirmatory use it is replaced by this arm-level, interval-censored time. The amendment to
  DISCOVERY_PROTOCOL is listed for the lead (section 9.2); this draft does not edit that document.
* random and frozen are verified once per type at g0. A VERIFIED verdict there is checked with fresh seeds 60-64 on
  F'_t / N'_t (no training involved). If it is confirmed, that is an instrument failure for the type (O8), not a
  discovery.

### 1.4 Primary contrast: learning progress at equal experience

**Estimator (exact).** For arm a, seed s, world w of F_t:

```
gain[a, s, w, k] = y[a, s, w, k] - y[a, s, w, 0]                   (paired by seed and world; k = 1..4)
A[a, s, w]       = sum_k lambda_k * gain[a, s, w, k]
lambda           = (0.1615, 0.3385, 0.3385, 0.1615)
```

lambda is the trapezoid rule on log10(n) over [log10 1e5, log10 3e6], normalised to sum 1 (interval widths 0.4771,
0.5229, 0.4771 decades; verified by WS-REV). A[a, s, w] is the mean gain over the initial weights along the
log-experience axis (the AUC convention of DISCOVERY_PROTOCOL section 9). The arm estimates are

```
A_hat[a] = mean over s, w of A[a, s, w]        G_hat[a, k] = mean over s, w of gain[a, s, w, k]
```

and the contrasts against competitor X are

```
delta[t, X]    = A_hat[CAM] - A_hat[X]                             (positive = CAM made more progress)
delta_k[t, X]  = G_hat[CAM, k] - G_hat[X, k],  k = 1..4            (the same contrast at each claim checkpoint)
```

Why the gain over each arm's own initial weights: architectures differ in their untrained behaviour, and Gate 3 asks
about learning, so the initial offset is removed per seed and world. Since A = sum_k lambda_k y_k - y_0, the noise of y_0
enters with coefficient 1 (REV). The bootstrap carries it, because it resamples the per-(seed, world) values.

**Units.** Every contrast is in caused-rate units: the fraction of agent-episodes in which the agent itself caused the
primary manifestation. delta is that quantity averaged over the log10-experience axis ("AUC units"); delta_k is the same
quantity at checkpoint k. The equivalence margin Delta = 0.05 is in the same units: one D3 margin (`levels.margin("D3")`).

#### 1.4.1 The initial-weights baseline y[a, s, w, 0] and the key scheme (D6-106 item 5)

REV found that revision 1 assumed common random numbers (CRN) between y_k and y_0, which the existing driver does not
provide: Phase 2's candidate arms are tagged `f"{arm}@{budget}"` and the frozen control `f"{arm}@init"`, and fused
action-sampling keys are derived from the tag. Revision 2 assumes no CRN and fixes the baseline as follows.

* **y_0 is the D3 frozen-control table**, keyed exactly as the calibrated verifier keys it (WS-DX, WS-STAT). It is
  NOT a separate CRN evaluation.
* **Fused arms** (PPO, wm_dreamer, ppo_icm, frozen):
  * candidate at claim checkpoint k: `verifier.Arm` tagged `"<arm>@<g_k>"` with the nominal integer (for example
    `ppo@1000000`);
  * frozen control: tagged `"<arm>@init"`;
  * action-sampling key label `crucible6/discovery/verify/disc/<set id of F_t tiled x4>/<tag>/<seed>`
    (`DiscVerifier.episode`).

  The frozen control's label does not depend on k, so its table is identical at every claim checkpoint. It is computed
  once per (arm, type, block) and reused. y_k and y_0 use independent streams.
* **Object arms (CAM):**
  * `ObjectArm` tagged `"cam@<g_k>"` and `"cam@init"`;
  * there is no key label: action sampling comes from the sampling state inside the checkpoint bytes (a fresh learner
    built from the bytes under FrozenView);
  * y_0 comes from the initial checkpoint, regenerated from the seed, with its sha256 equal to the one recorded at run
    start.

  The table is deterministic for fixed code, threads (2) and MKL_DYNAMIC=FALSE. It is computed once per (type, block)
  and reused.
* **Confirmation:** the fresh-seed arm is tagged `"<arm>-conf@<g_k*>"` and `"<arm>-conf@init"`, seeds 60-64, on
  F'_t / N'_t.
* **Build item** (section 7, item 9d): the Phase 3 driver reuses the frozen-control table across claim checkpoints. It
  either keeps one `DiscVerifier` instance per (arm, type, block), whose episode cache is keyed by (tag, seed, set id,
  ...), or it keeps a table cache keyed (arm tag "@init", block set id, seed, E, DISC_D3 sha) that stores the table's
  sha256. A test recomputes one fused and one object-path frozen table and requires bit equality with the cache.
* The secondary familiar and start-moved evaluations keep the Phase 2 evaluator's keying: for fused arms, keys are fixed
  per (set, arm, seed) and identical across checkpoints; for CAM, the learner's own sampling state.

#### 1.4.2 Bootstrap and p-values

* **The bootstrap.** For each competitor X, call `evalx.l1a2.hierarchical_replicates({"cam": M[CAM], "x": M[X]}, 10_000,
  stream)` with:
  * M = A for delta, or M = gain[., ., ., k] for delta_k, each a 5 x 64 matrix;
  * stream = `crucible6/G3-P3-A2-elementary-discovery-v1/contrast/v1/<t>/cam-vs-<X>`, the same for delta and every
    delta_k.

  Worlds are resampled with one draw shared by both arms (they are evaluated on the same F_t), seeds per arm. Because
  `hierarchical_replicates` derives its draws from the stream label alone, delta and every delta_k use the same world
  and seed draws in every replicate.
* **Replicates:** delta* = rep["cam"] - rep["x"] (and delta_k* likewise), B = 10,000.
* **Intervals** are percentile intervals: CI95 = [2.5, 97.5] and CI90 = [5, 95] percentiles of the replicates.
* **One-sided p-values** for a quantity q with replicates q*:
  * p_le(q, c) = (1 + #{q* <= c}) / (B + 1);
  * p_ge(q, c) = (1 + #{q* >= c}) / (B + 1).
* **Two-sided directional p-value:** p_two = min(1, 2 min(p_le(delta, 0), p_ge(delta, 0))).
* **TOST p-value** for one quantity q: p_TOST(q) = max(p_le(q, -Delta), p_ge(q, +Delta)), with Delta = 0.05.
* **NO DIFFERENT p-value** (an intersection-union test over the AUC and the four checkpoints):
  p_ND = max(p_TOST(delta), p_TOST(delta_1), ..., p_TOST(delta_4)). For a single test, p_ND < 0.05 is equivalent to every
  one of the five CI90s lying inside (-0.05, +0.05).

#### 1.4.3 The floor (D6-106 item 2)

* An arm **learns detectably** iff at some claim checkpoint k both hold:
  * the CI95 lower bound of G_hat[a, k] is above 0 (the same bootstrap, the arm's own replicates);
  * G_hat[a, k] >= m*, where m* is the D3 verdict's minimum detectable effect at this design
    `[[SLOT: m* at W 64, S 5, E 4 with seed heterogeneity — filled by WS-STAT round 2]]`. Provisional value 0.15: the
    80% MDE on A v2 under v3 at W = 32 with homogeneous seeds (DISCOVERY_PROTOCOL 8.10).
* A contrast is **AT FLOOR** iff neither arm learns detectably, that is, neither arm's gain over its initial weights is
  distinguishable from 0 at the instrument's resolution.

#### 1.4.4 Decision rule per (t, X)

alpha = 0.05. Holm is applied within a contrast family (below).

| verdict | condition |
|---|---|
| NOT ANSWERED (floor) | the contrast is AT FLOOR. It overrides every other verdict. The directional and TOST results are reported only as a footnote, never as the headline, and never as NO DIFFERENT |
| FASTER | not at floor AND Holm-adjusted p_two < 0.05 AND CI95 lower bound of delta > 0 AND at least 4 of 5 CAM seeds have mean_w A[CAM, s, w] > A_hat[X] |
| SLOWER | not at floor AND Holm-adjusted p_two < 0.05 AND CI95 upper bound of delta < 0 AND at least 4 of 5 X seeds have mean_w A[X, s, w] > A_hat[CAM] |
| NO DIFFERENT | not at floor AND Holm-adjusted p_ND < 0.05 (the AUC TOST and the TOST at every claim checkpoint, B_common included) AND neither FASTER nor SLOWER |
| FASTER (or SLOWER) within the equivalence margin | not at floor, the directional verdict passes and the NO DIFFERENT test also passes: reported as a resolved difference smaller than 0.05 at every checkpoint |
| INCONCLUSIVE | otherwise |

* The Holm-adjusted p and the unadjusted CI95 must agree in direction for FASTER or SLOWER. They always do when both
  conditions hold, because both come from the same replicates.
* The 4-of-5 seed rule (as L4-T) guards against a difference carried by one seed. Resampling S seeds sees about
  (S - 1)/S of the between-seed variance (REV_PHASE2_PILOT section 3; REV_C6SCI3 FH4/FH5). NO DIFFERENT has no seed rule.
* **Why the checkpoint-wise TOSTs.** A difference d present only at 3e6 enters the AUC as 0.1615 d. With the AUC TOST
  alone, a late-only difference of up to about 0.06-0.17 on A2-intake could be declared NO DIFFERENT (REV;
  estimate.py), up to the verifier's MDE. The TOST at every claim checkpoint caps it at about 0.010-0.028 (5.4).
* **Why the checkpoint-wise TOSTs use the gain, not the level.** The gain is the primary estimand's integrand. A
  constant difference between untrained architectures is not a learning difference and should not block equivalence.
  The level contrasts are reported as secondaries (1.6 item 4).

**Contrast families and multiplicity** (Holm applies only here, D6-106 item 1):
* **F1 (confirmatory):** A2-intake x {PPO, wm_dreamer, ppo_icm}. Holm over the 3 p_two values; separately, Holm over the
  3 p_ND values.
* **F2 (reported, objective-limited, not confirmatory):** {thermal, ignition, mixing, catalysis} x {PPO, wm_dreamer,
  ppo_icm}. Holm over 12 within each test kind. Every F2 result carries the label of section 1.7.
* Discovery claims (1.3) are not in a Holm family. They are controlled by the mandatory fresh-seed confirmation.

### 1.5 Key secondary: time to the verifier's detectable effect

* e[a, k] = mean_{s,w} y[a, s, w, k] - mean_{s',w} y[random, s', w] (the excess over the random arm on the same worlds).
* tau[a] is defined as follows, with m* as in 1.4.3:
  * tau[a] = g1 if e[a, 1] >= m* (left-censored at the first claim checkpoint);
  * otherwise, at the first k with e[a, k] >= m*, the log-linear interpolation
    log10 tau = log10 g_{k-1} + (m* - e[a, k-1]) / (e[a, k] - e[a, k-1]) x (log10 g_k - log10 g_{k-1});
  * otherwise tau[a] is censored at B_common.

  L[a] = log10 min(tau[a], B_common), the restricted log-time.
* rho[t, X] = L[CAM] - L[X] (negative = CAM faster). Bootstrap: the stream of 1.4.2 with `/tau` appended. Each replicate
  draws the same worlds and seeds at every k, so its curve is coherent; tau and L are recomputed per replicate.
* **NOT ESTIMABLE** when both arms' point estimates are censored (the WS-CL precedent, D6-97: never reported as a ratio
  of 1).
* **Otherwise the verdicts are:**
  * CAM faster iff the CI95 upper bound of rho < 0;
  * CAM slower iff the CI95 lower bound > 0;
  * equivalent iff the CI90 lies inside (-0.5, +0.5) decades (one claim-grid step, a factor of about 3.2);
  * else inconclusive.

  No Holm: this is a secondary measure, reported beside the primary verdict and never replacing it. tau uses the excess
  over random rather than the gain, so it can disagree with the primary (O7).

### 1.6 Other secondary measures (reported, not gating)

1. **Held-out return curves:** declared intake return per agent-episode on F_t at g0..g4 (and 1e7 for the extended
   arms), per type and arm, with CIs, against the arm's initial weights and against random.
2. **Familiar / start-moved / held-out side by side** (D6-101 ruling 3): return and caused rate on three sets, at every
   evaluated checkpoint, with the gaps held-out minus familiar and start-moved minus familiar and their CIs. A
   training-pool gain alone is never reported as learning a mechanism.
   * familiar: 32 training-pool worlds per type;
   * start-moved: the same worlds with the agents moved to another reachable start cell
     (`disc_variants.agent_redraw_reachable`, species unchanged);
   * held-out: F_t.
3. **Frozen-evaluation upper bounds:** per arm, type and claim checkpoint, the CI95 upper bound of (y[a] - y[random])
   and of the gain over the initial weights on F_t. When nothing is verified these are the main negative evidence
   (REV_PHASE2_PILOT item 4).
4. **Level contrasts at every claim checkpoint**, mean y[CAM, ., ., k] - mean y[X, ., ., k] with CI95, and the
   **linear-experience-axis AUC** of the gain beside the primary log-axis AUC (REV nice-to-have). Both make
   late-learning cases visible.
5. **Compute-normalised view** (RECOVERY_DIRECTIVE section 14): CPU-h, training FLOPs and wall clock to each checkpoint
   per arm; the curves of item 1 and the AUC are plotted against CPU-h as well as transitions. Sample, compute and
   wall-clock efficiency are reported separately; only the transition axis is gating.
6. **D1 / D2: descriptive only** (D6-102 ruling 3), at B_common only:
   * CAM: in-context D1 / D2 is UNAVAILABLE (D6-94 ruling 3); its on-policy A-intake readout is reported without a
     verdict;
   * wm_dreamer: in-context D1 / D2 reported without a verdict;
   * PPO, ppo_icm, random, frozen: UNAVAILABLE.
7. **Extension checkpoints** (PPO and ppo_icm at 1e7): D3 verdicts, curves and upper bounds, all descriptive. They are
   outside every claim family and never enter a Gate 3 contrast. A VERIFIED verdict there is reported as exploratory
   and needs its own registration.
8. **Per-seed values** of every quantity above, so that no pooled number hides seed heterogeneity.

### 1.7 Objective scope (D6-101 ruling 1) and what is interpretable

Under the intake signal only A2-intake's primary manifestation is rewarded. Thermal, ignition, mixing and catalysis
are "not reward-driven under the declared intake signal", and learner comparisons there are interpretable only for
learners with a declared intrinsic or experimentation drive. Among the Phase 3 arms only ppo_icm has one. CAM-baseline
has none (CAM_AUDIT: no intrinsic reward; the ensemble disagreement is unused). Hence:

* the confirmatory CAM-baseline question is **A2-intake only** (family F1);
* on the other four types every CAM-baseline result is reported with the label "reported, objective-limited, not
  confirmatory: CAM-baseline has no declared drive toward this type under the intake signal". A failure there is never
  reported as "cannot discover";
* a confirmed CAM-baseline discovery on a non-intake type is still a discovery claim (it reproduces a mechanism the
  signal does not reward), and is reported as such;
* the CAM-improved variant CAM-ensdis-1 declares a drive, so its own registration (section 2.3) can make confirmatory
  statements on those types.

### 1.8 What each outcome would and would not show

Per type. Only A2-intake outcomes are confirmatory answers to Gate 3.

| # | outcome | would show | would NOT show |
|---|---|---|---|
| O1 | CAM's claim confirmed (fresh seeds, T_VER at g_k) with X unconfirmed through g_k, and delta FASTER | CAM-baseline (6.0, untuned) reaches verified, independently replicated reproduction of A2-t on sealed fresh worlds with fewer active transitions than X, and makes more learning progress at equal experience | compute efficiency (CAM costs about 70x PPO's CPU per transition; always reported beside it); mechanism understanding (D1/D2); any component's role (no ablation is registered); tuned-configuration superiority; other families or signals; budgets beyond 3e6 |
| O2 | delta FASTER (not at floor), no confirmed discovery in either arm | at least one arm learns detectably, and CAM makes more progress at equal experience within B_common | a discovery; that the difference persists at larger budgets |
| O3 | NOT ANSWERED (floor) | within 3e6 transitions neither arm's gain over its initial weights reaches the instrument's resolution (m*); the Gate 3 comparison is not answered on this type at this budget. The frozen-evaluation upper bounds state how small any learning is | "no different"; that CAM (or X) cannot learn A2-t; anything about larger budgets, other signals, curricula or tuned settings |
| O4 | NO DIFFERENT (not at floor) | at least one arm learns detectably (gain >= m*, resolved), and the two arms' gains agree within plus or minus 0.05 at every claim checkpoint and on the log-axis average. So BOTH arms learn (the other is within 0.05 of a gain of at least m*), at indistinguishable rates over the whole grid | equality beyond B_common; equal compute cost; equality of final competence after learning saturates |
| O5 | SLOWER (mirror of O1 / O2) | CAM-baseline makes less progress than X at equal experience | that CAM's architecture is worse in general (untuned, one signal, one family) |
| O6 | INCONCLUSIVE | the CI is reported; the design could not resolve the difference | anything directional or equivalence |
| O7 | primary and secondary disagree (delta vs rho, or delta vs the T_VER ordering) | both are reported side by side; the headline follows the primary rule and the disagreement is flagged | a resolution of the disagreement |
| O8 | random or frozen VERIFIED, and confirmed with fresh seeds, on a type | an instrument failure on that type: every claim for that type is suspended (INVALID) pending review | a discovery by anyone |
| O9 | any result on thermal, ignition, mixing, catalysis | as O1-O6, labelled "reported, objective-limited, not confirmatory" (1.7) | that a reward-only learner "cannot discover" the type |

### 1.9 Pre-declared expectations (development-based; NOT criteria)

The expectations are drawn from the Phase 2 pilot (0 of 122 claims verified; no arm passed "learns at all" at its final
checkpoint) and from WS-DIAG (H1 objective, H2 memorisation):
* (E1) no arm confirms a D3 discovery on any type within 3e6;
* (E2) on A2-intake every CAM-vs-X verdict is NOT ANSWERED (floor) or INCONCLUSIVE;
* (E3) PPO's familiar-layout return rises by 1e7 without a held-out or start-moved gain.

They are recorded so that the report cannot redefine success afterwards. None is tested or gating. The floor rule and
the checkpoint-wise TOSTs exist so that E2 cannot be reported as "CAM learns no differently" (REV section 1).

## 2. Arms

### 2.1 The arms

Every arm sees:
* the v5 observation (`env.observe` of the A v2 profile);
* the same 22 physical action ids;
* the same training pool;
* the declared intake signal;
* 32 world slots x 2 agents = 64 actors, horizon 256.

This is exactly as in Phase 2 (PROTOCOL sections 2-3). No arm receives a family name, mechanism type, hidden
parameter, recipe, plan, solution trajectory, detector output or verifier outcome.

| arm | adapter (v5) | path | learns | budget | role |
|---|---|---|---|---|---|
| random | `learners.baselines.RandomLearner` (uniform over the 22 ids) | fused | no | none (evaluation only) | chance control; D3 known negative |
| frozen | `learners.baselines.FrozenLearner(hp=L1_PPO)`: the PPO-RNN at seed s's initialisation | fused | no | none (evaluation only) | random-initialisation control; equals PPO's g0 |
| PPO | `learners.ppo_adapter.RecurrentPPO(hp=L1_PPO)` | fused | yes | 3e6 common, extended to 1e7 | competitor |
| CAM | `learners.cam_adapter.CamAdapter("CAM-baseline")`, adapter 6.0, impl "fast", torch threads 2, vendored sl core 190daabe6 with base.yaml (VENDOR.json verified at import) | object | yes | 3e6 | the architecture under test; immutable |
| wm_dreamer | `make_wm_learner("wm_dreamer", cfg, seed)` with `DreamerHParams()` defaults (2.2) | fused | yes | 3e6 | model-based competitor |
| ppo_icm | `make_curiosity_learner("ppo_icm", cfg, seed, L1_PPO)`, `ICMHParams()` defaults | fused | yes | 3e6 common, extended to 1e7 | curiosity competitor (the only arm with an intrinsic drive) |
| wm_dreamer_p2hp (optional) | wm_dreamer with `PHASE2_HP` | fused | yes | 3e6 | REPORTED arm only: tuned on Family A v1 intake development worlds; never in a Gate 3 contrast; the first allowed cut |

Every CAM record carries "CAM-baseline, adapter 6.0" with its adapter version, impl, threads and module sha256
(Phase 2 amendment C). Adapter 5.0 is never used or pooled. MKL_DYNAMIC=FALSE for every run.

### 2.2 Hyperparameter policy: untuned for all

**Policy.** No arm uses a hyperparameter value that was selected using any Family A run (v1 or v2, development or
otherwise). Every arm runs the configuration fixed before its first Family A training: the declared tuning budget on
Family A is zero configurations for every arm.

| arm | configuration | where it was chosen |
|---|---|---|
| CAM | sl `configs/sl/base.yaml` at 190daabe6 (vendored) | CAM's original development; never on Crucible |
| PPO, frozen | `benchmarks.runner.L1_PPO` (lr 3e-4 constant, ent 0.05, 4 x 4 minibatches, T 64, GRU 128) | Crucible ladder L1 worlds (L1-A) |
| ppo_icm | L1_PPO + `ICMHParams()` | as PPO; ICM published defaults |
| wm_dreamer | `DreamerHParams()` (head_input "current", vec_coef 1, repval_coef 0, rew_event_weight 0) | Crucible ladder level-0 pilots (WM_LEARNERS; the DreamerHParams docstring) |

**Why not an equal tuning budget per arm.** CAM-baseline is immutable as vendored (D6-90; D6-101 ruling 5). Tuning any
of its hyperparameters creates a named CAM variant, and D6-90 ruling 3 allows a variant only in a separate
registration. Within this registration, "untuned for all" is the only symmetric policy. WS-REV confirmed it (ruling d).

**Residual asymmetry, disclosed:**
* PPO's, ppo_icm's and wm_dreamer's defaults were chosen inside Crucible (ladder L0/L1 worlds, intake signal, same
  interfaces). CAM's were chosen in its own environment.
* Known development weaknesses are kept as they are, because fixing them would be Family A tuning:
  * PPO's entropy coefficient 0.05 (DIAGNOSIS_PHASE2 H7: contributing, not sufficient);
  * wm_dreamer's defaults (WM_LEARNERS 3.1: did not learn A-intake in 2M transitions, one seed). The model-based
    competitor is therefore weaker than Phase 2's tuned arm.

### 2.3 CAM-improved variants (separate registration only)

`[[SLOT: CAM-improved variant registration(s) — filled by the lead after WS-CAMV's CAM-ensdis-1 pilot and cam60's Phase 2 numbers; a separate registry entry (D6-90 ruling 3, D6-101 ruling 5)]]`

Proposed for that entry, so that it is comparable with Phase 3 without contaminating it:
* the same design: training-pool salt and pool content, budgets, claim grid, W, S, E, sets, statistics, the floor rule
  and fresh-seed confirmation;
* its OWN evaluation and confirmation salts, committed before its runs and minted after them;
* the CAM-baseline comparator can be either of two, at the lead's choice:
  * Phase 3's CAM-baseline training runs, identified by their committed checkpoint hashes and re-scored on the
    variant's own sealed blocks (training never touches sealed worlds; this saves about 170-255 CPU-h);
  * fresh runs;
* its confirmatory contrast is CAM-ensdis-1 vs CAM-baseline per type. CAM-ensdis-1 declares an experimentation drive,
  so the non-intake types are interpretable for it (D6-101 ruling 1).

## 3. Worlds

### 3.1 Family and why

Family A v2 (`gen.disc.family_a2`; A2-intake, A2-thermal, A2-ignition, A2-mixing, A2-catalysis, A2-mixed), calibrated in
D6-100 (LEARNABILITY 6.4, f2a5184dd). The reason is environment-level and independent of any learner's result (D6-101
ruling 2):
* in A v1 the passive heat path lets WAIT-only agents trigger thermal and ignition laws (the sitter triggers them in
  15/16 worlds);
* A v2 draws the thermal and ignition thresholds inside each world's measured window. Sitter and WAIT-only triggers
  are 0/32; random is about 2.3-2.5e-3 per world-episode;
* its intake, mixing and catalysis types are the A v1 types re-exported unchanged, under the A2 names and a disjoint
  seed space.

All five types are used.

The mechanism-region partition is the one A v2 was calibrated with:
* train, val and test-same draw from region A; test-novel draws from region B;
* the partition is set by the public development salt id `gen.disc.common.PUBLIC_SALT_ID`.

Sealing applies to world seeds, not to the region partition. WS-REV accepted this: for learners trained from scratch
with no Family A tuning the partition is unusable. "Novel" means **novel to the learner**: the experimenters
calibrated A v2 and the verifier knowing region B. The registry says so.

### 3.2 Salts, blocks and seed rules

* **Generation.** Three salts are generated once by the evaluator procedure (`p3_seal.py init-salts`, to be built on
  the `l4_seal.py` / `l1a2_sealed.py` pattern). Each is `secrets.token_hex(32)`.
* **Storage.** They are stored only in the experiment's sealed directory under the sealed root that DISCOVERY_PROTOCOL
  O1 approves (`/root/.crucible6_sealed/disc/<experiment-id>/`), with modes 0700 / 0600. They are never put in an
  environment variable and never printed.
* **Commitments.** Their commitments are published in the registration commit, before any run:

```
commitment[role] = sha256("crucible6/G3-P3-A2-elementary-discovery-v1/salt-commitment/<role>/" + salt[role])
role in (train, eval, confirm)
```

`[[SLOT: salt commitments (train, eval, confirm) — filled by the evaluator's init-salts receipt before the registration commit]]`

Seeds follow the L4-T rule, with a role, family and split in the hash input:

```
seed_i = int.from_bytes(sha256("crucible6/G3-P3-A2-elementary-discovery-v1/<role>/<family>/<split>/<salt>/<i>")[:4],
                        "little") | 2**31          # top bit set; development seeds have it clear (gen.disc.dev_seeds)
```

* **Admission.** Worlds are admitted by `gen.disc.generate(family, seed, split)` (deterministic seed walk; A v2 rejects
  worlds with an empty threshold window). A set is the first n admitted candidates in order.
* **Overlap refusals.** Minting refuses, writing nothing, if any requested or used seed meets another role's set,
  another type's set, the training pool or any other sealed set under the root. A candidate whose walked seed collides
  is skipped and counted.
* **Development blocks.** Every development block (WS-DX, WS-STAT, Phase 2, WS-CAMV and WS-DIAG pools) has the top bit
  clear, so it is disjoint by construction. The check is still run against every pool manifest under
  `/workspace/crucible6-runs` that names A v2 seeds.

### 3.3 Sets

| set | role | salt / family / split | worlds | built | learner-visible |
|---|---|---|---|---|---|
| train pool | training (VecEnv, shuffled order) | train / A2-mixed / train | 1,024 (type = seed mod 5, about 205 per type) | at registration, before any run `[[SLOT: train pool content sha256 and seed-list commitment — filled by the pool build before the registration commit]]` | yes |
| familiar | secondary evaluation | the first 32 training-pool worlds of each type | 160 | with the pool | yes (training worlds) |
| start-moved | secondary evaluation | familiar, agents moved to another reachable start cell (`agent_redraw_reachable`; species unchanged) | 160 | with the pool | variant of training worlds |
| F_t | D3 fresh block, primary contrast, held-out curves | eval / A2-t / val | 64 per type | after every primary training run has ended (6.7) | no |
| N_t | D3 generalisation part (a) | eval / A2-t / test-novel | 64 per type | with F_t | no |
| nuisance, knockout, ablation map, role twins | D3 checks | derived from F_t (or F'_t) by `DiscVerifier` | as the parent | at scoring | no |
| F'_t, N'_t | confirmation | confirm / A2-t / val and test-novel | 64 + 64 per type | only if a confirmation is needed, after every fresh-seed confirmation run has ended (6.7) | no |

**Why 1,024 training worlds** (Phase 2 used 200):
* WS-DIAG found that 200 worlds let recurrent PPO memorise start-pose routes (H2), and D6-101 ruling 3 requires the
  training-pool gain to be reported apart from held-out learning.
* 1,024 is the L-series standard and costs about 1.1 CPU-h to generate. Each world is visited about 10 times at 3e6
  transitions, instead of about 50.
* A larger pool does not by itself produce generalisation (WS-DIAG 4.5: 3,000 worlds, no learning in 3e6).

### 3.4 Sealing order and refusals (D6-106 item 7)

* **Salts before any run, worlds after training.** Phase 3 commits its salts BEFORE any run, so the evaluator cannot
  draw a second set after seeing anything, and git order shows it. It mints worlds AFTER training:
  * F_t / N_t only after every primary training run has ended and every checkpoint's SHA256SUMS is committed and pushed;
  * F'_t / N'_t only after every fresh-seed confirmation run has ended and its SHA256SUMS is committed and pushed.

  This is stricter than DISCOVERY_PROTOCOL O1's "minted at registration time". O1's amendment is listed for the lead
  (9.2).
* **Training refusals.** The training launcher refuses to start or resume:
  * a primary run (seeds 50-54) once the evaluation mint receipt exists;
  * a confirmation run (seeds 60-64) once the confirmation mint receipt exists;
  * any run while a salt-like environment variable is set.

  Receipts are the public-facts files the mint writes in the sealed directory (the `l4_seal.py` pattern). Checking for a
  receipt's existence reads no secret.
* **Mint refusals.** `p3_seal.py mint` refuses while any Phase 3 training process of the relevant role is alive (the
  `l4_seal.py` check). A post-mint training run would be detectable anyway: its checkpoints would be missing from the
  committed SHA256SUMS.
* **Salt access.** The train salt is read once, by the world-side pool builder at registration (cache_dir None). The
  training pool is learner-visible in any case. The eval and confirm salts are read only by `mint` and `load_verified`.
* **Disclosed exposure.** During confirmation re-training, F_t / N_t (already scored) exist on disk. No learner-side
  code reads them (static import test). The block that verifies those runs, F'_t / N'_t, does not exist until they end.
* **Tamper evidence.** As in L4-T, isolation of the files is procedural (one root user) and git order is the tamper
  evidence (D6-89 F2): salt commitments before any run; checkpoint SHA256SUMS before each mint; minted seed-list
  commitments before each scoring. Process isolation during verification is in 6.2.

## 4. Budgets, seeds, checkpoints and compute

### 4.1 Seeds and keys

* **Primary learner seeds:** 50, 51, 52, 53, 54 for every arm (random: action-sampling seeds; frozen: PPO-RNN
  initialisation seeds).
* **Confirmation seeds:** 60, 61, 62, 63, 64.
* Both sets are re-checked unused at registration, as L4-T did (run manifests under `/workspace/crucible6-runs` and
  the registry).
* Environment and rollout keys follow the Phase 2 driver's conventions and are fixed in the protocol module
  `[[SLOT: protocol_sha256 — filled by the Phase 3 build at the registration commit]]`.
* Verifier and evaluation keying: 1.4.1. No common random numbers are assumed between a checkpoint and the initial
  weights.

### 4.2 Budgets and how the asymmetry is handled

| arm | active-transition budget | checkpoints kept | claim checkpoints (D3, contrasts) |
|---|---|---|---|
| PPO | 1e7 | 0, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7 | 1e5, 3e5, 1e6, 3e6 |
| ppo_icm | 1e7 | as PPO | as PPO |
| wm_dreamer (and the optional p2hp arm) | 3e6 | 0 ... 3e6 | as PPO |
| CAM | 3e6 | 1e5, 3e5, 1e6, 3e6 and the latest resume state; the initial checkpoint is regenerated from the seed (its sha256 recorded at run start and checked) | as PPO |
| random, frozen | none | - | g0 only |
| confirmation (conditional) | to the arm's largest g_k* needing confirmation | every needed g_k* and the initial checkpoint | the needed g_k* only |

* **B_common = 3e6** for every learning arm; every Gate 3 contrast stops there.
  * Why 3e6: the pilot showed no learning by any arm at 1e6 (D6-104), so a 1e6 comparison would almost certainly be at
    floor.
  * 3e6 is one half-decade beyond 1e6, at a CAM cost of about 255 CPU-h (planning rate) for 5 seeds.
  * 1e7 for CAM (about 850 CPU-h) is out of proportion.
  * B_common is not a cut candidate (4.6).
* **Declared asymmetry.** PPO and ppo_icm continue to 1e7 because they are cheap (12.5 and 21.5 CPU-h for 5 seeds) and
  because PPO's memorisation at 1e7 (PHASE2_PILOT section 3) is a reference point. Their 1e7 results are descriptive
  (1.6 item 7). No other budget differs.
* **What counts toward a budget.** Active transitions only. Adapter 6.0's dropped transitions (about 9%, CAM_ADAPTER
  3.5) are real experience and count toward CAM's budget. Imagined (wm_dreamer) and replayed transitions never count.
* **No early stopping, no interim look.** Every run goes to its budget; sealed blocks do not exist until the runs end.

### 4.3 Evaluation schedule

* Training processes evaluate nothing (no in-process evaluation, unlike Phase 2). All evaluation is post hoc, from kept
  checkpoints, by the evaluator:
  * familiar and start-moved (E = 2) at g0..g4 for every learning arm, plus 1e3-3e4 for the fused arms and 1e7 for the
    extended arms;
  * F_t (E = 4) through the D3 scoring at g0..g4.
* Training progress telemetry (training-pool return, losses, entropy) is written to the run records for the
  Observatory. No decision may depend on it.

### 4.4 Compute plan (CPU-h; `estimate.py`, development rates)

**Rates:**
* training per 1e6 active transitions per seed, from PHASE2_PILOT section 6: CAM 17, PPO 0.25, wm_dreamer 1.06, ppo_icm
  0.43;
* CAM's packed adapter-6.0 rate (2 CPUs at about 50 transitions/s, at most 11.1) as an alternative, valid only once
  cam60's measured cost confirms it `[[SLOT: cam60 measured costs — filled by WS-EXP]]`;
* object-path decisions: 1.63 CPU-h per 1e6 for frozen evaluation (cam60) and 4.5 for D3 scoring (Phase 2's CAM D3
  time; the separate verification process (6.2) is assumed not to change it, to be measured by the build);
* fused D3: DISCOVERY_PROTOCOL section 11, scaled to this design (655,360 decisions per rollout set).

| component | planning (CAM 17 / 1e6) | CAM packed (11.1 / 1e6) |
|---|---|---|
| training: CAM (5 x 3e6) | 255.0 | 166.7 |
| training: PPO (5 x 1e7) / ppo_icm (5 x 1e7) / wm_dreamer (5 x 3e6) | 12.5 / 21.5 / 15.9 | same |
| evaluation, familiar + start-moved: CAM / all fused arms | 13.3 / 2.5 | same |
| D3 scoring, expected (every claim fails reproducibility, as all 122 Phase 2 claims did): CAM / fused arms | 74.1 / 10.6 | same |
| world generation: training pool / sealed blocks | 1.1 / 1.4 | same |
| allowances: descriptive D1/D2; smoke runs, tests, build (including the verification learner process) | 10.0 / 15.0 | same |
| **total, expected (no discovery, hence no confirmation)** | **433** | **344** |
| upper bound, primary (every check computed at every claim checkpoint) | 794 | 706 |
| **conditional confirmation, worst case** (spent only if a discovery occurs): every learning arm re-trained with 5 fresh seeds to 3e6 and every type confirmed | **+437** | **+348** |
| of which CAM: re-training 255 + confirmation scoring 133 | +388 | +300 |
| upper bound including confirmation | 1,231 | 1,054 |
| optional reported arm wm_dreamer_p2hp (training + scoring) | +19 | +19 |

The confirmation budget (D6-106 item 1) is conditional. It is spent only for arms with a first VERIFIED claim, only to
the largest checkpoint that needs confirming, and only for the types that need it. Its worst case is the outcome in
which every arm verifies every type, which would justify the compute.

### 4.5 Wall clock under realistic lanes

Lanes are 2-14 logical CPUs and never touch CPUs 0-23, 56-79, 48-55 or 96-103.
* **Critical path.** Each CAM run uses 2 logical CPUs at about 50 transitions/s, so 3e6 takes about 16.7 h whatever the
  lane.
* **Thread count.** Every CAM seed must use the same thread count, because it changes floating-point reduction order.
  8 threads give about 150 transitions/s with the fast path (D6-95), but 2-thread packing has 1.27x the aggregate
  throughput per CPU, and five 8-thread runs would need 40 CPUs at once. Below about 40 CPUs, 2 threads give the
  shorter wall clock.
* **Likely lanes** once cam60, WS-DX E2 and WS-STAT rounds 2-3 have finished: 40-47,106-111 (14 CPUs; WS-EXP's), plus
  possibly one or two 4-CPU lanes. `[[SLOT: lane allocation and disk plan — filled by the lead]]`

| lane CPUs | CAM runs in parallel | training wall (h) | post-training, expected (h) | total expected (h) | total upper, primary (h) | conditional confirmation, worst (h) |
|---|---|---|---|---|---|---|
| 10 | 5 | 21.7 | 12.0 | 33.6 | 76.2 | +38.0 |
| 14 | 5 | 16.7 | 8.6 | 25.2 | 55.6 | +31.9 |
| 22 | 5 | 16.7 | 5.4 | 22.1 | 41.4 | +26.4 |
| 30 | 5 | 16.7 | 4.0 | 20.7 | 34.8 | +23.8 |

### 4.6 If compute is short (D6-106 item 3; NOT part of the registry entry)

No cut may touch the primary question: not the arms, seeds, worlds, episodes per world (E = 4 for every arm, ruling e),
claim grid (it fixes lambda and T_VER's resolution), B_common, confirmation, sealing order or review. Allowed cuts,
decided before registration, in order (cumulative; CPU-h):

| step | allowed cut | expected (no discovery) | upper incl. confirmation |
|---|---|---|---|
| 0 | full draft, optional reported arm included | 452 | 1,281 |
| 1 | drop the optional tuned arm wm_dreamer_p2hp | 433 | 1,231 |
| 2 | drop the PPO and ppo_icm extensions beyond 3e6 | 408 | 1,201 |
| 3 | drop the descriptive D1/D2 | 398 | 1,191 |
| 4 | plan CAM at the packed rate, where cam60's measured cost validates it | 309 | 1,015 |

If compute is still short after step 4, **Phase 3 is delayed, not cut**. The registry entry carries only the
post-cut design. After registration nothing is cut: a shortfall is a deviation (6.4).

### 4.7 Disk

* Kept checkpoints: CAM 8.35 GB (334 MB each: 4 claim checkpoints plus the latest resume state, 5 seeds) and the fused
  arms about 0.9 GB (wm_dreamer and ppo_icm sizes assumed). The total, about 9.3 GB, is against about 9 GB usable above
  the 15 GB reserve at D6-102 (RESUME section 6).
* A CAM confirmation re-training adds up to 8.3 GB.
* **Hard prerequisite (REV):** archive the Phase 2 run tree's CAM checkpoints (now including cam60's) to a verified
  pre-release first, or another disk ruling. Raw outputs go to a pre-release with a committed manifest (D6-97 ruling).

## 5. Verification and statistics

### 5.1 The D3 rule (WS-DX E2, DISCOVERY_PROTOCOL 8.10)

* **Declaration:** DISC_D3 v3 (lead numbering; D6-103 ruling 4) = v2's heat attribution (E1, D6-102) + the vanish-test
  relabel (FAIL iff CI95 lo(intervened - random) > margin; INCONCLUSIVE when unresolved, never VERIFIED). Declared at
  5ce3a6437; results at c6/dx-2 1adb878b5 (being merged as D6-106).
  **sha256 = 0c94adfdb7b40c145bb141c3015f7a49f3214b3761111a082755218027f934df.**
* **Reference controller (the instrument rule of revision 1 is satisfied for all five types):**
  * reference v2 VERIFIED on A2-thermal (caused 0.434) and A2-ignition (0.457) on the fresh validation blocks 6500-6531;
  * reference v2 VERIFIED 4/4 per type on every type at the power blocks 7000-7127.

  The rule stays registered: a type whose reference is not VERIFIED under v3 on fresh blocks is reported as "instrument
  not validated on this type" for its D3 claims.
* **Calibration on Family A v2 under v3** (4 world sets of 32 per type, 5 homogeneous seeds, E = 4):
  * false positives 0/220 [0, 0.017], 0 of 20 world sets affected; adversaries caught by their target check 136/136;
  * chance rates: random 0-0.021, WAIT-only 0, replay at most 0.015;
  * weak p30 VERIFIED 20/20, p15 12/20 (none on thermal or ignition, whose excess was 0.06-0.07);
  * model MDE80 0.15 for every type; detection at 2x the margin 0.66-0.76.
* **Levels protocol:** `levels.protocol_sha256()` = e50c1d5f...053af (alpha 0.05, 4,000 resamples, at least 80% of
  seeds and 50% of worlds positive, margin 0.05). DISC_D3 v1 = 4d9d1e05...43021a92c8, v2 = 7d4beac0...283a302d. Every
  verifier output records the declaration and its sha.

### 5.2 Size in this scope

`[[SLOT: size validated in this scope (DISC_D3 v3, Family A v2, W 64, S 5, E 4; least-favourable cells including the frozen-binding FH cells and the vanish V cells) — filled by WS-STAT round 2]]`.

Until it lands, no natural-condition claim rests on the D3 rule in this scope (D6-103 ruling 1). Context:
* Round 1 (DISC_D3 v1, A v1, W = 32): full rule 0-1.40% at the boundary; worst single component about 2.8%.
* WS-REV's probe at the registered W = 64, S = 5, E = 4 (A v1 banks of intake, mixing and catalysis; development
  evidence): with seed heterogeneity in a binding frozen control (FH), the per-claim discovery rate at the boundary is
  3.3-3.8%. That is closer to the 5% bar than at W = 32, because more worlds make the seed variance dominate.

### 5.3 Multiplicity and confirmation (D6-106 item 1)

* **The declared claim family** is in 1.3: per learning arm, 5 types x 4 checkpoints.
* **The rule:** every discovery claim must be confirmed by independent replication. The first VERIFIED checkpoint per
  (arm, type) must be confirmed by fresh-seed re-training (seeds 60-64) and verification on F'_t / N'_t. This is
  revision 1's option C, with fresh seeds.
* **Holm is not an alternative for discovery claims.** It applies only within the comparative-contrast families
  F1 / F2 (1.4.4). Revision 1's options A (Holm across the claim family) and B (confirm only the learner's first claim)
  are withdrawn.
* **Residual error:** `[[SLOT: per-type fresh-seed confirmation error — filled by WS-STAT round 2]]`. No analytic bound
  is used. WS-REV's probe showed that confirmation with shared seeds re-confirms 72-86% of seed-driven false discoveries
  (per-claim false-confirmed rate 0.8-3.1% against 0.01-0.14% under independence). Fresh seeds remove that dependence by
  construction; WS-STAT measures what remains.

### 5.4 Power and precision at the registered design (PROVISIONAL)

**D3 verdict.**
* On A v2 under v3 at W = 32 with 5 homogeneous seeds (DISCOVERY_PROTOCOL 8.10): MDE80 0.15 for every type; P(VERIFIED)
  at 2x the margin is 0.66-0.76.
* DISCOVERY_PROTOCOL 8.4's model (A v1 setting) gives, at W = 64 and chance about 0.01, 0.92 / 1.00 at 2x / 4x the
  margin. Chance on A v2 under v3 is 0-0.021 on every type, so that row applies.
* With realistic seed heterogeneity (WS-STAT P4, kappa 4, W = 32) an effect of 2x the margin is verified in only
  6.8-10.8% of cases, and one of 4x in 58-63%.
* At W = 64 with seed heterogeneity: `[[SLOT: D3 power and m* at W 64, S 5 with seed heterogeneity (cells A4 k 2 and 4) — filled by WS-STAT round 2]]`.

A non-verdict is weak evidence of absence. That is why the frozen-evaluation upper bounds (1.6 item 3), the floor rule
and the contrasts carry the negative statements.

**Primary contrast** (estimate.py). Phase 2's held-out per-type gains at 1e6 (16 worlds, 3 seeds, E 4), scaled to
W = 64, S = 5. Conservative scaling assumes seed-dominated variance (x sqrt(3/5)); optimistic assumes world-dominated
variance (x sqrt(16/64)). Phase 2 had NULL-LIKE variance (nobody learned), so these figures are optimistic for any
scenario with learning and seed heterogeneity.

| type, CAM vs PPO / wm_dreamer / ppo_icm | CI95 half-width, one checkpoint (cons. / opt.) | MDE80 for FASTER/SLOWER (cons.) | P(NO DIFFERENT) at a true delta of 0 (cons.; opt.), between independent and perfectly correlated checkpoints | largest late-only difference (at 3e6 only) passing: AUC TOST alone / with the checkpoint TOSTs (cons.) |
|---|---|---|---|---|
| intake | 0.041-0.048 / 0.026-0.031 | 0.058-0.069 | 0.01-0.55; 0.57-0.96 | 0.060-0.098 / 0.010-0.016 |
| thermal | 0.065-0.121 / 0.042-0.078 | 0.09-0.17 | about 0 | about 0 / about 0 |
| ignition | 0.047-0.061 / 0.031-0.040 | 0.07-0.09 | 0-0.33; 0.12-0.88 | 0-0.064 / 0-0.010 |
| mixing, catalysis | 0.004-0.011 / 0.003-0.007 | 0.006-0.016 | 1.00 | 0.25-0.29 / 0.040-0.047 |

Notes:
* The heat-type figures carry A v1's body-heat noise, which A v2 under v3 removes.
* The CAM figures are adapter 5.0's `[[SLOT: cam60 Phase 2 numbers — filled by WS-EXP]]`.
* Under the optimistic scaling, the AUC TOST alone would pass late-only differences of up to 0.15-0.17 on intake.
* On mixing and catalysis, NO DIFFERENT at a true delta of 0 is near certain only when nothing moves off the floor. The
  floor rule then reports NOT ANSWERED instead.

**Required statistical checks before registration** (D6-106 item 8):
* WS-STAT round 2 (in progress): size in scope (5.2); m* and D3 power at W = 64 with seed heterogeneity; the per-type
  fresh-seed confirmation error (5.3).
* WS-STAT round 3 (contrast checks, new):
  `[[SLOT: contrast checks — filled by WS-STAT round 3: (i) contrast size with kappa 4 seed heterogeneity (P(FASTER or SLOWER) at equal truth <= 5%; P(NO DIFFERENT) <= 5% at a true difference of exactly the margin); (ii) P(NO DIFFERENT) under late-learning profiles (one arm's gain only at 3e6, or only at 1e6-3e6, at 0.05-0.15), with the checkpoint-wise TOSTs; (iii) contrast power when learning occurs (e.g. WS-STAT's M2 at k 2 on A v2 banks), replacing the Phase 2 null-like precision above]]`.

### 5.5 Statistical settings (fixed)

* **D3:** `levels.VERIFIER` as merged (4,000 resamples, verifier streams), DISC_D3 v3. S = 5 is required for a
  confirmatory verdict; a claim checkpoint where an arm has fewer than 5 seeds is reported, not claimed.
* **Contrasts and secondary CIs:** `hierarchical_replicates`, 10,000 resamples, streams
  `crucible6/G3-P3-A2-elementary-discovery-v1/{contrast,secondary}/v1/<type>/<pair or arm>` (tau: the contrast stream
  with `/tau` appended), percentile intervals.
* **Holm:** `evalx.l1a2.holm`, within F1 and within F2 only.

## 6. Integrity

### 6.1 Exact experience and compute accounting

* **Per run,** from the harness ledger and `ComputeMeter` (contract v5 section 6):
  * active transitions (the budget unit);
  * inactive slot-steps, environment ticks and episodes (terminated, truncated);
  * gradient updates;
  * replayed and imagined transitions, each in its own counter;
  * training, inference and planning FLOPs, each with its method;
  * CPU-s, wall clock, peak RSS and parameter count;
  * prior experience (none) and pretraining (none).
* **Evaluation transitions and ticks** are counted separately, per evaluation record, and never as experience.
* **Identities checked at scoring** (REV_PHASE2_PILOT item 2):
  * active + inactive = agents x ticks per run;
  * evaluation transitions = the sum over evaluation records;
  * PPO replayed = 3 x active.
* **Scoring and minting** record their own CPU-s, wall, argv and registry path (C6-PROC-4).
* **Confirmatory identity.** Every confirmatory run, including the confirmation runs, declares phase `confirmatory`,
  `registry_entry` and a clean worktree (`run_identity` refuses otherwise). Confirmation runs are also marked by their
  seeds (60-64) and the run-id suffix `-conf`.

### 6.2 Isolation: no evaluator data reaches a learner

* **Static isolation.** Learner-side packages (env, learn, learners) have no import route to evalx, discovery or the
  sealing module, including function-local imports (D6-95 ruling; static tests). The Phase 3 driver's training entry
  point imports neither.
* **Records and outputs.**
  * Pool files carry seeds and walk counts only.
  * Mechanism records live in an evaluator directory (0700) and only in evaluator objects.
  * Verifier outputs go to an evaluator-private directory (0600); no API returns a verdict to a learner.
* **No world during training.** No evaluation world exists while any learner whose verdict uses it trains (3.4).
* **Verification in a separate learner process** (D6-106 item 7, the O2 ruling).
  * During verification and every frozen evaluation, learner code runs in a separate process: CAM's vendored code, and
    the policy step of every fused arm.
  * That process receives only learner-visible data:
    * the v5 observation fields and the Transition fields in `env.experience.LEARNER_BATCH_KEYS` (grid, vec, first,
      action, reward, done, valid, terminated, truncated);
    * the declared reward as CAM's previous-reward input (D6-90 ruling 1);
    * the checkpoint bytes.
  * It returns actions (and, for D1/D2, the learner's own predictions).
  * The world states, hidden parameters, mechanism records, detector outputs, sealed sets and verdicts stay in the
    evaluator process.
  * Build items (section 7, items 9a-9b) and a registration prerequisite:
    * the learner-process protocol;
    * a test that no privileged path reaches the learner process. It spies on everything that crosses the process
      boundary and requires only LEARNER_BATCH_KEYS fields and checkpoint bytes, and it fails on any record, world
      parameter, detector or sealed-set field;
    * a bit-equivalence test of the separate-process path against the in-process path on development worlds, for one
      fused arm and for CAM. The D3 calibration was done in-process.
* **Leak test.** The D3 attribution check runs the observation-equivalence leak test on role twins for every candidate
  that reaches it (`DiscVerifier.oe_test`, object-path arms included).
* **Fused-path input spy test**, matching the object-path one (REV_PHASE2_PILOT nice-to-have; build item).

### 6.3 Frozen evaluation

* Every evaluation and verification rollout uses a FRESH learner built from the checkpoint bytes, inside the learner
  process, wrapped in `FrozenView` (`FrozenEvaluator(mode="frozen_weights")`).
  * Only episode state may change: no weight, optimiser, buffer or long-term memory change.
  * `knowledge_state()` must be byte-identical afterwards, else `EvaluationViolation` and the unit is INVALID.
* CAM receives the declared reward as its previous-reward input identically in training and evaluation (D6-90 ruling 1).
* The verifier re-hashes every checkpoint after verification and declares the unit INVALID on any change.

### 6.4 Deviations, crashes, resumes and partial runs

* **A deviation** is any departure, after registration, from:
  * the entry's design, code trees, protocol sha, arms and configurations;
  * environment variables that affect numerics (thread counts, MKL_DYNAMIC);
  * budgets, seeds, salts, sets and streams;
  * statistics;
  * the order of operations in 6.7.

  Lane changes and wall time are not deviations. Each deviation is recorded in a DECISION_LOG entry and in the
  result's `failures` list, before scoring when it is known by then, and reported. Criteria are never edited: changing
  a criterion needs a new superseding entry (`register_superseding`) with its own salts.
* **Crashes and resumes.**
  * Every run is resumable from its latest checkpoint (Phase 2 section 11 machinery).
  * A resumed run keeps the compute of the lost segment, restarts experience from the checkpoint, restarts the
    environment with fresh episodes and writes a `resume` record. This is not a deviation.
  * A run is never restarted from scratch under a different seed, and a seed is never replaced.
  * Scoring units are resumable from cached tables; multi-unit processes use the `jax.clear_caches()` map guard
    (C6-TEST-2).
* **Partial runs.**
  * A run that cannot reach a checkpoint is right-censored at its last checkpoint.
  * A claim checkpoint at which an arm has fewer than 5 seeds yields no confirmatory claim.
  * A contrast needs all 5 seeds of both arms at every claim checkpoint. Otherwise it is reported as INCOMPLETE (a
    deviation), with the available-seed numbers descriptive.
  * A confirmation run that cannot reach g_k* leaves the claim unconfirmed (censored), as a deviation.
* **Stopping.** There is no early stopping for success or futility and no interim analysis. If the lead stops the
  experiment, it is reported as "stopped: deviation" with what was completed, every claim labelled.

### 6.5 Smoke runs

* Smoke runs never carry the registered experiment id. They use `c6-phase3-smoke`, development seeds from a declared
  block (A2 dev block 90000-90063, disjoint from every block in 3.2), and the directory
  `/workspace/crucible6-runs/p3/smoke/`, which the Observatory excludes from the experiment's views.
* They never touch the sealed directory.
* They are moved below the smoke directory, never deleted (D6-104); the sha256 of anything removed is committed.

### 6.6 Independent review

* WS-REV's early review of revision 1 is done (REV_PHASE3_DRAFT, "needs revision"); section 11 maps its items.
* An independent, fresh-context review of the final draft with every slot filled, of the build and of the registry
  entry is REQUIRED before the registration is committed
  `[[SLOT: WS-REV review of the final draft — filled by WS-REV]]`.
* A second review of the results precedes any Gate 3 statement (RECOVERY_DIRECTIVE section 21; the L4-T precedent).

### 6.7 Order of operations (tamper evidence is git order)

1. Slots filled; WS-REV final review; revisions; the lead's DECISION_LOG entry approving registration.
2. Build merged with a full suite (section 7, item 9).
3. Evaluator: `p3_seal.py init-salts` (three salts; the receipt holds commitments only). World side: the training pool
   is built from the train salt, the familiar and start-moved sets are derived, and the content hashes are recorded.
4. **Registration commit**, pushed BEFORE the first training run: the registry entry with the protocol sha, code trees,
   salt commitments, pool hashes and the learner-seed re-check.
5. Primary training of every arm (seeds 50-54) from a dedicated clean worktree at the registration commit (phase
   `confirmatory`).
6. After every primary run has ended: a manifest-only commit of every checkpoint's SHA256SUMS and every run record's
   final hash, pushed BEFORE the mint (D6-89 F2).
7. Evaluator: `p3_seal.py mint --role eval`, which refuses while primary training processes are alive, then `verify`
   (salt to commitment; spot-check regeneration). The lead records the minted seed-list commitments and pool sha256s in
   the registry and pushes them BEFORE scoring
   `[[SLOT: minted seed-list commitments and pool sha256s (eval) — filled by the lead, from the mint receipt, after training and before scoring]]`.
8. Scoring of the primary blocks: frozen evaluation, D3 at every claim checkpoint, contrasts.
9. **Conditional confirmation**, only for (arm, type) pairs with a first VERIFIED checkpoint:
   * re-train each such arm with seeds 60-64 to its largest needed g_k*;
   * commit those SHA256SUMS;
   * `mint --role confirm`;
   * record those commitments `[[SLOT: minted seed-list commitments and pool sha256s (confirm) — filled by the lead, from the confirm mint receipt, before confirmation scoring]]`;
   * verify on F'_t / N'_t.
10. Results are appended with `append_results` (bound to the criteria fingerprint); raw outputs are archived to a
    pre-release.
11. Independent review of the results; DECISION_LOG; ACCEPTANCE_MANIFEST.

## 7. Prerequisites checklist (state at about 15Z, 2026-12-09)

| # | input | owner | state | blocks registration? |
|---|---|---|---|---|
| 1 | cam60's Phase 2 numbers (CAM-baseline adapter 6.0 at 1e5 / 1e6, D3-scored; measured costs) `[[SLOT: cam60 Phase 2 numbers — filled by WS-EXP (PHASE2_PILOT section 5) and WS-REV (cam60 section)]]` | WS-EXP, then WS-REV | training / scoring | yes (D6-92 ruling 3; Gate 2) |
| 2 | Phase 2 report fixes required by WS-REV | WS-EXP | sent with cam60 (D6-104) | yes |
| 3 | WS-DX E2: A2-thermal diagnosis; reference v2 validated; DISC_D3 v3 declared; v3 power and FPR on A v2 | WS-DX | **done** (c6/dx-2 1adb878b5; DISCOVERY_PROTOCOL 8.10), being merged as D6-106 | - |
| 4 | WS-STAT round 2: v3 size on A v2 at W 64 / S 5 (FH and V cells); m* and D3 power at W 64 with seed heterogeneity; the per-type fresh-seed confirmation error | WS-STAT | evaluating (lane 34-35,90-91) | yes |
| 5 | WS-STAT round 3 (contrast checks): kappa-4 contrast size; NO DIFFERENT under late-learning profiles; contrast power when learning occurs | WS-STAT, lead | not started | yes |
| 6 | DISCOVERY_PROTOCOL amendments: O1 (mint after training), O2 (the separate learner process during verification), section 9 (arm-level discovery time supersedes the per-seed KM for confirmatory use) (9.2) | lead | ruled in D6-106; text not yet amended | yes (records) |
| 7 | Disk: about 9.3 GB above the reserve (+8.3 GB if a CAM confirmation is needed); archive Phase 2's CAM checkpoints (including cam60) first | lead | open | yes (hard) |
| 8 | Lanes: at least 14 logical CPUs for about 1-3 days (+1-2 days if a confirmation is needed) `[[SLOT: lane allocation and disk plan — filled by the lead]]` | lead | open | yes |
| 9 | **Build** (merged with a full suite before registration): (a) the verification learner process (LEARNER_BATCH_KEYS boundary) with (b) the no-privileged-path test and the bit-equivalence test against the in-process path; (c) the Phase 3 driver (train / evaluate / score / contrast / tau / floor / confirmation phase; `-conf` runs); (d) frozen-control table reuse across claim checkpoints with its bit-identity test (1.4.1); (e) `p3_seal.py` (init-salts, build-train-pool, mint --role eval / confirm, verify, refusals, tests); (f) launcher refusals on the mint receipts and salt-like variables; (g) the protocol module and protocol_sha256; (h) the start-moved set builder; (i) the fused-path input spy test; (j) the scorer manifest with argv and registry path; (k) the map guard | lead assigns (e.g. WS-EXP round 2) | not started | yes |
| 10 | WS-REV review of the final draft `[[SLOT: WS-REV review of the final draft — filled by WS-REV]]` | WS-REV | early review of revision 1 done (a2d4c1512) | yes |
| 11 | Learner seeds 50-54 and confirmation seeds 60-64 re-checked unused | lead, at registration | - | yes |
| 12 | CAM-ensdis-1 pilot (for the SEPARATE variant registration, 2.3) | WS-CAMV | running | no (separate entry) |

## 8. The would-be registry entry

Not added to `docs/EXPERIMENT_REGISTRY.json`. The entry carries the post-cut design only; the cut list (4.6) is not in
it. Slots are strings so that the entry is syntactically complete; the registration commit replaces every one.
Validation (section 8.1) ran on a temporary copy of the registry outside the repository.

```json
{
 "id": "G3-P3-A2-elementary-discovery-v1",
 "acceptance": "G3",
 "kind": "learning",
 "track": "A",
 "status": "DRAFT - NOT REGISTERED (docs/PHASE3_PREREG_DRAFT.md revision 2, c6/p3-1); slots open",
 "protocol_sha256": "[[SLOT: protocol_sha256 — filled by the Phase 3 build at the registration commit]]",
 "training_code_trees": {
  "src": "[[SLOT: crucible6/src tree — filled by the lead at the registration commit]]",
  "experiments": "[[SLOT: crucible6/experiments tree — filled by the lead at the registration commit]]"
 },
 "proposal_commit": "[[SLOT: commit of the reviewed final draft — filled by the lead]]",
 "approval": "[[SLOT: DECISION_LOG entry approving registration — filled by the lead]]",
 "declarations": {
  "track": "A: every learner from random initialisation; no pretrained weights or encoders, demonstrations or language",
  "family": "Family A v2 (gen.disc.family_a2: A2-intake, A2-thermal, A2-ignition, A2-mixing, A2-catalysis, A2-mixed), calibrated D6-100 (LEARNABILITY 6.4); chosen for an environment-level reason (D6-101 ruling 2: A v1's passive heat path)",
  "signal": "intake (D6-22) for every arm, in training and frozen evaluation; per agent and tick the net chemical energy credited for the agent's own successful REACT / 16",
  "intrinsic_rewards": {"ppo_icm": "ICM curiosity bonus, ICMHParams() defaults", "other arms": null},
  "confirmatory_scope": "the confirmatory CAM-baseline question is A2-intake only (the one type whose primary manifestation the intake signal rewards; CAM-baseline declares no drive, D6-101 ruling 1, D6-106 ruling c); thermal, ignition, mixing and catalysis are reported, objective-limited, never confirmatory comparative results",
  "hyperparameter_policy": "untuned for all: no arm uses a value selected on any Family A run (CAM base.yaml at 190daabe6; L1_PPO; L1_PPO + ICMHParams(); DreamerHParams() defaults); tuning budget on Family A = 0 configurations for every arm",
  "verifier": "DISC_D3 v3 sha256 0c94adfdb7b40c145bb141c3015f7a49f3214b3761111a082755218027f934df (D6-106; DISCOVERY_PROTOCOL 8.10); levels protocol e50c1d5fb9f50fb4dc47a212fc0a451da3962b046fb7fcdb9acb0b28a47053af",
  "novelty": "test-novel worlds are region B under the public development salt id: novel to the learner, not to the experimenters"
 },
 "hypothesis": "No directional hypothesis. Confirmatory question (A2-intake only): does CAM-baseline (adapter 6.0, as vendored, untuned) make faster, slower or no different learning progress toward reproducing the A2-intake mechanism on sealed fresh worlds than recurrent PPO, wm_dreamer and ppo_icm (untuned), at equal active-transition experience up to 3e6, under the declared intake signal. The same contrasts on A2-thermal, A2-ignition, A2-mixing and A2-catalysis are reported, objective-limited, not confirmatory. Discovery readout on every type: per arm, the first claim checkpoint whose D3 verdict (DISC_D3 v3) is VERIFIED and is confirmed by an independent fresh-seed replication on an independent sealed block.",
 "learner": {
  "arms": {
   "random": "learners.baselines.RandomLearner, uniform over the 22 physical action ids; evaluation only",
   "frozen": "learners.baselines.FrozenLearner(hp=L1_PPO): PPO-RNN at seed s's initialisation; evaluation only",
   "ppo": "learners.ppo_adapter.RecurrentPPO(hp=benchmarks.runner.L1_PPO); 266,951 parameters",
   "cam": "learners.cam_adapter.CamAdapter('CAM-baseline'), adapter 6.0, impl fast, torch threads 2; vendored sl core 190daabe6, configs/sl/base.yaml; 25,521,102 parameters; immutable",
   "wm_dreamer": "make_wm_learner('wm_dreamer', cfg, seed) with learn.wm.dreamer.DreamerHParams() defaults (not PHASE2_HP)",
   "ppo_icm": "make_curiosity_learner('ppo_icm', cfg, seed, L1_PPO), learn.wm.icm.ICMHParams() defaults"
  },
  "common": "v5 observation (env.observe), 22 action ids, 32 world slots x 2 agents = 64 actors, horizon 256, MKL_DYNAMIC=FALSE; no family name, mechanism type, hidden parameter, recipe, plan, trajectory, detector output or verdict reaches any learner"
 },
 "design": {
  "types": ["intake", "thermal", "ignition", "mixing", "catalysis"],
  "claim_grid_active_transitions": [100000, 300000, 1000000, 3000000],
  "common_budget": 3000000,
  "worlds_per_type": {"fresh F_t": 64, "test-novel N_t": 64, "confirmation F'_t": 64, "confirmation N'_t": 64},
  "episodes_per_world": {"D3 and the primary contrast, every arm including CAM": 4, "familiar and start-moved": 2},
  "train_pool": "1,024 admitted A2-mixed train-split worlds from the train salt (type = seed mod 5)",
  "secondary_sets": "familiar = the first 32 training-pool worlds of each type; start-moved = the same worlds with agents redrawn to another reachable start cell (disc_variants.agent_redraw_reachable), species unchanged",
  "evaluation": "post hoc from kept checkpoints only; FrozenEvaluator(mode='frozen_weights'); learner code in a separate process receiving only LEARNER_BATCH_KEYS fields, the declared reward and checkpoint bytes",
  "initial_weights_baseline": "y0 = the D3 frozen-control table: fused arms tagged '<arm>@init' (key label crucible6/discovery/verify/disc/<set id of F_t tiled x4>/<tag>/<seed>), candidates tagged '<arm>@<g_k>'; CAM: ObjectArm 'cam@init' from the regenerated initial checkpoint (sha256 equal to the run's recorded init), sampling from the checkpoint's own state; no common random numbers between y_k and y0; the frozen-control table is computed once per (arm, type, block) and reused"
 },
 "arms": {
  "gating": {
   "cam": "the architecture under test",
   "ppo": "competitor (F1 confirmatory on A2-intake; F2 reported)",
   "wm_dreamer": "competitor (F1 confirmatory on A2-intake; F2 reported)",
   "ppo_icm": "competitor (F1 confirmatory on A2-intake; F2 reported)"
  },
  "controls": {
   "random": "chance control; D3 known negative (trip-wire)",
   "frozen": "random-initialisation control; D3 known negative (trip-wire)"
  },
  "reported": {
   "extensions": "PPO and ppo_icm at 1e7; descriptive only, outside every claim family and contrast"
  }
 },
 "metrics": {
  "caused": "y[a,s,w,k]: per (seed, world) the fraction of the world's 4 episodes x 2 agents in which the agent itself caused the A2-type record's primary manifestation, DISC_D3 v3 attribution (k >= 1: the D3 candidate table; k = 0: the D3 frozen-control table)",
  "primary_contrast": "delta[t,X] = A_hat[CAM] - A_hat[X]; A[a,s,w] = sum_k lambda_k (y[a,s,w,k] - y[a,s,w,0]), lambda = (0.1615, 0.3385, 0.3385, 0.1615) (trapezoid on log10 n over 1e5..3e6, normalised); checkpoint contrasts delta_k[t,X] = G_hat[CAM,k] - G_hat[X,k] with G_hat[a,k] = mean over s,w of (y[a,s,w,k] - y[a,s,w,0])",
  "units": "caused-rate units (fraction of agent-episodes in which the agent itself caused the primary manifestation); delta is that quantity averaged over the log10-experience axis (AUC units), delta_k at checkpoint k",
  "discovery_readout": "T_VER(a,t): interval (g_{k*-1}, g_k*] of the first claim checkpoint g_k* whose D3 verdict is VERIFIED on F_t AND whose fresh-seed replication (seeds 60-64, re-trained from scratch to g_k*) is VERIFIED on F'_t / N'_t; otherwise censored at 3e6 ('first VERIFIED, not confirmed' when the replication fails); no second confirmation attempt",
  "key_secondary": "tau[a]: restricted log10 active transitions at which the excess over random reaches m* (log-linear interpolation on the claim grid); rho = L[CAM] - L[X]; NOT ESTIMABLE when both arms are censored; faster iff CI95 hi(rho) < 0, slower iff CI95 lo(rho) > 0, equivalent iff CI90 inside (-0.5, +0.5) decades",
  "secondary": ["held-out (F_t) intake return curves", "familiar / start-moved / held-out side by side with gaps", "frozen-evaluation CI95 upper bounds of y - y_random and of the gain", "level contrasts and the linear-axis AUC at every claim checkpoint", "compute-normalised curves (CPU-h, FLOPs, wall)", "D1/D2 descriptive", "1e7 extension verdicts descriptive", "per-seed values"]
 },
 "seeds": {
  "learner_seeds": [50, 51, 52, 53, 54],
  "confirmation_seeds": [60, 61, 62, 63, 64],
  "learner_seed_recheck": "at registration, for both sets, as L4-T G2: run manifests under /workspace/crucible6-runs and the registry",
  "train_world_seeds": {
   "rule": "seed_i = sha256('crucible6/G3-P3-A2-elementary-discovery-v1/train/A2-mixed/train/<train salt>/<i>')[:4] little-endian | 2**31; the first 1,024 admitted",
   "salt_commitment": "[[SLOT: train salt commitment — filled by the evaluator init-salts receipt, before the registration commit]]",
   "content_sha256": "[[SLOT: train pool content sha256 — filled by the pool build, before the registration commit]]",
   "seed_list_commitment": "[[SLOT: train pool seed-list commitment — filled by the pool build, before the registration commit]]"
  },
  "sealed_eval_world_seeds": {
   "rule": "per type t: F_t = the first 64 admitted candidates of sha256('crucible6/G3-P3-A2-elementary-discovery-v1/eval/A2-<t>/val/<eval salt>/<i>')[:4] little-endian | 2**31; N_t likewise with split test-novel; refused on any overlap with the training pool, the confirmation sets, another type's sets or any other sealed set",
   "count": "64 + 64 per type (640 worlds)",
   "sha256_commitment": "[[SLOT: eval salt commitment — filled by the evaluator init-salts receipt, before the registration commit]]",
   "minted": "by p3_seal.py mint --role eval only after every primary training run has ended and the checkpoint SHA256SUMS commit is pushed",
   "minted_seed_commitments": "[[SLOT: per-set seed-list commitments and pool sha256s (eval) — filled by the lead from the mint receipt, before scoring]]"
  },
  "sealed_confirmation_world_seeds": {
   "rule": "as sealed_eval_world_seeds with role 'confirm' and the confirm salt: F'_t and N'_t, 64 + 64 per type",
   "sha256_commitment": "[[SLOT: confirm salt commitment — filled by the evaluator init-salts receipt, before the registration commit]]",
   "minted": "by p3_seal.py mint --role confirm only if a confirmation is needed, after every fresh-seed confirmation run has ended and its SHA256SUMS commit is pushed",
   "minted_seed_commitments": "[[SLOT: per-set seed-list commitments and pool sha256s (confirm) — filled by the lead from the confirm mint receipt, before confirmation scoring]]"
  },
  "smoke": "c6-phase3-smoke; A2 development block 90000-90063; /workspace/crucible6-runs/p3/smoke/"
 },
 "statistics": {
  "unit": "the (seed, world) cell; worlds are the independent layout unit; seeds are independent runs",
  "bootstrap": "evalx.l1a2.hierarchical_replicates: one world draw shared by the two arms of a contrast, seeds per arm; B = 10,000 resamples; percentile intervals (CI95 = 2.5/97.5, CI90 = 5/95 percentiles); stream crucible6/G3-P3-A2-elementary-discovery-v1/contrast/v1/<type>/cam-vs-<X>, the same for delta and every delta_k (identical world and seed draws); tau: the same stream + '/tau'",
  "decision": {
   "alpha": 0.05,
   "p_values": "for a quantity q with replicates q*: p_le(q,c) = (1 + #{q* <= c}) / (B + 1); p_ge(q,c) = (1 + #{q* >= c}) / (B + 1); p_two = min(1, 2 min(p_le(delta,0), p_ge(delta,0))); p_TOST(q) = max(p_le(q,-0.05), p_ge(q,+0.05)); p_ND = max(p_TOST(delta), p_TOST(delta_1), ..., p_TOST(delta_4)) (intersection-union over the AUC and every claim checkpoint, B_common included)",
   "equivalence_margin": "0.05 in caused-rate units (one D3 margin), applied to delta (AUC units) and to every delta_k",
   "floor_rule": "arm a learns detectably iff at some claim checkpoint k the CI95 lower bound of G_hat[a,k] > 0 AND G_hat[a,k] >= m* ([[SLOT: m* at W 64, S 5, E 4 with seed heterogeneity — filled by WS-STAT round 2]]; provisional 0.15, DISCOVERY_PROTOCOL 8.10 at W 32 with homogeneous seeds); a contrast is AT FLOOR iff neither arm learns detectably; at floor the verdict is NOT ANSWERED (floor), overriding every other verdict; the directional and TOST results are a footnote, never the headline and never NO DIFFERENT",
   "FASTER": "not at floor AND Holm-adjusted p_two < 0.05 AND CI95 lower bound of delta > 0 AND >= 4 of 5 CAM seeds have mean_w A[CAM,s,w] > A_hat[X]",
   "SLOWER": "not at floor AND Holm-adjusted p_two < 0.05 AND CI95 upper bound of delta < 0 AND >= 4 of 5 X seeds have mean_w A[X,s,w] > A_hat[CAM]",
   "NO_DIFFERENT": "not at floor AND Holm-adjusted p_ND < 0.05 (single test: every one of the five CI90s inside (-0.05, +0.05)) AND neither FASTER nor SLOWER; FASTER or SLOWER with a passing NO DIFFERENT test is reported as a resolved difference within the margin",
   "INCONCLUSIVE": "otherwise",
   "families": {
    "F1": "confirmatory: A2-intake x {ppo, wm_dreamer, ppo_icm}; Holm over 3 for p_two and separately over 3 for p_ND",
    "F2": "reported, objective-limited, not confirmatory: {thermal, ignition, mixing, catalysis} x {ppo, wm_dreamer, ppo_icm}; Holm over 12 per test kind"
   },
   "holm_scope": "Holm applies only within the contrast families F1 and F2; discovery claims are controlled by mandatory fresh-seed confirmation"
  },
  "d3": {
   "rule": "DiscVerifier(..., dproto=DISC_D3_V3), levels.VERIFIER (alpha 0.05, 4,000 resamples, >= 80% of seeds, >= 50% of worlds, margin 0.05), full=False; S = 5 required for a confirmatory verdict",
   "claim_family": "per learning arm: 5 types x 4 claim checkpoints, ordered by checkpoint then intake, thermal, ignition, mixing, catalysis; random and frozen: 5 claims at g0 (known negatives)",
   "confirmation": "MANDATORY for every discovery claim: the first VERIFIED claim checkpoint g_k* of (arm, type) stands only if the arm, re-trained from scratch with 5 fresh seeds (60-64) on the same training pool and configuration to g_k*, is VERIFIED for that type at g_k* on the independent confirmation pair F'_t / N'_t (its own fresh-seed initial weights as the frozen control); one re-training per arm serves every type; shared-seed confirmation is not allowed; no second attempt",
   "confirmation_error": "[[SLOT: per-type fresh-seed confirmation error — filled by WS-STAT round 2]]",
   "size_in_scope": "[[SLOT: size validated in this scope — filled by WS-STAT round 2]]",
   "calibration": "DISCOVERY_PROTOCOL 8.10 (WS-DX E2, A v2, W 32, 5 homogeneous seeds, E 4): reference v2 VERIFIED on every type (FNR 0/20); FPR 0/220 [0, 0.017]; MDE80 0.15 every type"
  },
  "contrast_checks": "[[SLOT: contrast checks — filled by WS-STAT round 3: kappa-4 contrast size; NO DIFFERENT under late-learning profiles; contrast power when learning occurs]]",
  "trip_wire": "a VERIFIED verdict for random or frozen on a type that is confirmed with fresh seeds 60-64 on F'_t / N'_t suspends every claim for that type (INVALID pending review)",
  "instrument_rule": "a type on which the obs-only reference v2 is not VERIFIED under v3 on fresh blocks is reported as 'instrument not validated on this type' for its D3 claims (satisfied for all five types at DISCOVERY_PROTOCOL 8.10)"
 },
 "controls": {
  "chance": "random on the same worlds (every D3 verdict and the excess curves)",
  "initial_weights": "each learning arm's own initial weights, paired by seed (D3 frozen control; the gain baseline of the primary contrast)",
  "wait_only": "D3 reproducibility and generalisation control",
  "contingency_shuffled_replay": "D3 reproducibility control (each seed's own actions replayed open-loop on deranged worlds)",
  "frozen_arm": "PPO-RNN at initialisation, seeds 50-54",
  "known_negatives": "random and frozen D3 verdicts at g0 (trip-wire)",
  "interventions": "world-level lab; learner-level do(trigger actions := WAIT) and cause knockout (DISC_D3 v3 vanish rule)",
  "leak_test": "observation-equivalence on role twins"
 },
 "budget": {
  "active_transitions_per_seed": {"cam": 3000000, "wm_dreamer": 3000000, "ppo": 10000000, "ppo_icm": 10000000, "random": 0, "frozen": 0},
  "common_budget": 3000000,
  "seeds_per_arm": 5,
  "cpu_hours_expected": "about 433 without a discovery at the planning rates (CAM 17 CPU-h per 1e6 per seed), about 344 at CAM's packed rate; upper bound of the primary about 794 (experiments/discovery/phase3/estimate.py)",
  "confirmation_conditional": "spent only if a discovery occurs: worst case +437 CPU-h (CAM +388: re-training 255 + scoring 133), about +32 h wall on a 14-CPU lane",
  "wall_clock": "about 25 h on a 14-CPU lane (CAM training about 16.7 h is the critical path)",
  "disk": "about 9.3 GB of kept checkpoints (CAM 8.35 GB), up to +8.3 GB for a CAM confirmation",
  "lanes": "[[SLOT: lane allocation and disk plan — filled by the lead]]; never CPUs 0-23, 56-79, 48-55, 96-103; taskset outside every wrapper"
 },
 "scope_if_answered": "Gate 3 for CAM-baseline (adapter 6.0, untuned) against recurrent PPO, wm_dreamer and ppo_icm (untuned) on Family A v2 under the intake signal, up to 3e6 active transitions, Track A; confirmatory on A2-intake only; the other four types reported, objective-limited; a NOT ANSWERED (floor) verdict answers nothing",
 "does_not_establish": [
  "compute or wall-clock efficiency as a gating result (reported beside the transition axis)",
  "superiority or equivalence at budgets above 3e6, for tuned configurations, other signals, curricula or other families",
  "mechanism understanding (D1/D2 are descriptive)",
  "the contribution of any CAM component (no ablation is registered)",
  "anything about CAM-improved variants (separate registration)",
  "discovery ability on thermal, ignition, mixing or catalysis for reward-only learners",
  "'no difference' when neither arm learns detectably (floor)"
 ],
 "provenance": {
  "runs": "crucible6.run_record v2, hash-chained; identity with experiment_id, phase confirmatory, registry_entry, source_commit, worktree_dirty false, learner_version (CAM adapter label, version, impl, threads, module sha256); confirmation runs carry seeds 60-64 and the run-id suffix -conf",
  "checkpoints": "SHA256SUMS of every kept checkpoint and the final run-record hash committed and pushed before each mint",
  "scoring": "manifest with protocol and registry-entry hashes, argv, registry path, code state, sealed-set facts (commitments, pool hashes, permissions, spot checks), versions, hardware; SHA256SUMS last"
 },
 "sealing": {
  "salts": "three secrets.token_hex(32) salts (train, eval, confirm) generated once by p3_seal.py init-salts before the registration commit, stored only in the sealed directory (0700 / 0600), never in an environment variable, never printed; commitments sha256('crucible6/G3-P3-A2-elementary-discovery-v1/salt-commitment/<role>/' + salt) in this entry",
  "mint": "eval blocks only after every primary training run has ended and its checkpoint SHA256SUMS commit is pushed; confirmation blocks only after every confirmation run has ended and its SHA256SUMS commit is pushed; refuses while training processes of that role live or a salt-like variable is set; cache_dir None; refuses on any overlap",
  "learner_side": "the training launcher refuses primary runs once the eval mint receipt exists, confirmation runs once the confirm mint receipt exists, and any run while a salt-like variable is set; learner-side packages have no import route to the sealing module (static test)",
  "verification_isolation": "during verification and frozen evaluation, learner code (CAM's vendored code and every fused policy step) runs in a separate process that receives only LEARNER_BATCH_KEYS fields, the declared reward and checkpoint bytes; mechanism records, world parameters and states, detector outputs, sealed sets and verdicts stay in the evaluator process (D6-106, O2 ruling); a no-privileged-path test is a registration prerequisite",
  "region_partition": "public (PUBLIC_SALT_ID); novelty is to the learner",
  "isolation": "files: procedural (all processes run as root on this host), tamper evidence is git order; processes: separated during verification"
 },
 "procedure": "docs/PHASE3_PREREG_DRAFT.md section 6.7, steps 3-11, from a dedicated clean worktree at the registration commit, every process under taskset in the allocated lanes",
 "registered_at": null,
 "registration": "[[SLOT: registration record (lead checks, decision id) — filled by the lead]]"
}
```

### 8.1 Validation (scratch copy, not committed)

The JSON block above was extracted from this file by a scratch script and appended to a copy of
`docs/EXPERIMENT_REGISTRY.json` in the session's scratch directory, outside the repository. It was then checked with the
repository's own validator, under `taskset -c 24-25` (the lead lane, as instructed). Nothing from the check was added to
the repository. Results are recorded in section 11.3.

## 9. Open issues and amendments for the lead

### 9.1 Contradictions and choices from revision 1, and their state after D6-106

| # | issue (revision 1, section 9) | state |
|---|---|---|
| 1 | per-seed discovery time (DISCOVERY_PROTOCOL 9) is incompatible with the arm-level D3 rule | resolved by ruling (a): arm-level, interval-censored T_VER; DISCOVERY_PROTOCOL 9 amendment listed (9.2) |
| 2 | WS-STAT's confirm-first rule gives one discovery per learner | resolved by D6-106 item 1: per-type confirmation with fresh seeds |
| 3 | D6-103 ruling 3 ambiguous (Holm vs confirmation) | resolved by D6-106 item 1: confirmation is mandatory; Holm only for contrasts |
| 4 | D6-101 ruling 1 limits CAM-baseline's confirmatory question to A2-intake | resolved by ruling (c), D6-106 item 4: worded in section 0, 1.1 and the registry |
| 5 | hyperparameter symmetry vs CAM immutability | resolved by ruling (d): untuned for all; the weaker wm_dreamer is disclosed |
| 6 | "> 1 CAM episode" vs validated E in {1, 4} | resolved by ruling (e): E = 4 for every arm; the E 4 -> 2 cut is removed |
| 7 | sealed seeds, public region partition | accepted by WS-REV; "novel to the learner" in the registry |
| 8 | training pool 1,024 vs Phase 2's 200 | not contested by WS-REV; kept |
| 9 | jailed verifier (O2) | resolved by D6-106 item 7: a separate learner process during verification; build item and prerequisite test |
| 10 | L4-T's refusal on the sealed directory | resolved by D6-106 item 7: the launcher refuses on the mint receipt |
| 11 | in-process evaluation vs sealed held-out worlds; disk | post hoc evaluation kept; disk is a hard prerequisite |
| 12 | contrast bootstrap not size-validated | WS-STAT round 3 slot (5.4), with the kappa-4 scenario |
| 13 | learner seeds 50-54 | kept; confirmation seeds 60-64 added; both re-checked at registration |

**Still open, for the lead:**
* (i) The interpretation in 1.4.4 that the checkpoint-wise equivalence tests use the gain contrast (the primary's
  integrand) rather than the level contrast. The level contrasts are reported.
* (ii) The definition of "learns detectably" in 1.4.3: resolved above 0 AND at least m*, at some checkpoint. This is the
  operational reading of "not distinguishable from 0, i.e. below m*". At floor the verdict is NOT ANSWERED even when a
  small difference below m* is resolved.
* (iii) The separate-process verification path must be shown bit-equivalent to the calibrated in-process path. If it
  is not, the D3 calibration (8.10) and WS-STAT's size runs would have to be repeated on the new path.

### 9.2 Amendments to other documents (listed for the lead; this draft does not edit them)

* **DISCOVERY_PROTOCOL 13, O1:** replace "Sets are minted only by an evaluator script at registration time" with "salts
  are generated and committed at registration time; sets are minted only after every training run whose verdict uses
  them has ended and its checkpoint hashes are committed" (D6-106 item 7).
* **DISCOVERY_PROTOCOL 13, O2:** record the ruling. During verification, learner code (including CAM's vendored code)
  runs in a separate process that receives only learner-visible observations (LEARNER_BATCH_KEYS); mechanism records
  stay in the evaluator process; a no-privileged-path test is required before confirmatory use.
* **DISCOVERY_PROTOCOL 9:** for confirmatory use, the per-seed Kaplan-Meier time to first verified discovery is
  superseded by the arm-level, interval-censored time to first confirmed VERIFIED verdict on the claim grid (ruling a).
  The per-seed form remains for levels whose verdict is per seed, if any.

## 10. Slot index

| slot | filled by | section |
|---|---|---|
| cam60 Phase 2 numbers (and measured costs) | WS-EXP (PHASE2_PILOT section 5), WS-REV (cam60 section) | 4.4, 5.4, 7 |
| m* at W 64, S 5, E 4 with seed heterogeneity (floor rule, tau) | WS-STAT round 2 | 1.4.3, 1.5, 5.4, 8 |
| size validated in this scope | WS-STAT round 2 | 5.2, 8 |
| per-type fresh-seed confirmation error | WS-STAT round 2 | 1.3, 5.3, 8 |
| D3 power at W 64 with seed heterogeneity | WS-STAT round 2 | 5.4 |
| contrast checks (kappa-4 size; late-learning NO DIFFERENT; power under learning) | WS-STAT round 3 | 5.4, 8 |
| CAM-improved variant registration(s) | the lead, after WS-CAMV and cam60 | 2.3 |
| protocol_sha256 | Phase 3 build | 4.1, 8 |
| training_code_trees, proposal_commit, approval, registration | the lead | 8 |
| salt commitments (train, eval, confirm) | evaluator init-salts receipt | 3.2, 8 |
| train pool content sha256 and seed-list commitment | pool build | 3.3, 8 |
| minted seed-list commitments and pool sha256s (eval; confirm) | the lead, from each mint receipt | 6.7, 8 |
| WS-REV review of the final draft | WS-REV | 6.6, 7 |
| lane allocation and disk plan | the lead | 4.5, 7, 8 |
| ~~v3 sha; v3 power and FPR on A v2; A2-thermal reference~~ | filled from WS-DX E2 (DISCOVERY_PROTOCOL 8.10) in revision 2 | 5.1 |

## 11. Revision log: revision 1 (9ab2a664e) to revision 2

### 11.1 WS-REV's review (REV_PHASE3_DRAFT, a2d4c1512)

| REV item | finding | resolution in revision 2 |
|---|---|---|
| overall 1 | confirmation on fresh worlds with the same checkpoints is not independent (72-86% re-confirm; per-claim 0.8-3.1%); the 5 x 4 x alpha^2 bound is invalid | confirmation = independent replication with fresh seeds 60-64 re-trained from scratch (D6-106 item 1; 1.3, 5.3); the bound is removed; the residual error is a WS-STAT round 2 slot; the conditional cost is budgeted (4.4) |
| overall 2 | the AUC-only TOST accepts late-only differences of 0.06-0.17; O4 misreports | NO DIFFERENT = the AUC TOST AND a TOST at every claim checkpoint (1.4.2, 1.4.4); estimate.py shows the late-only limit falls to 0.010-0.028; O4 rewritten to require that both arms learn (1.8) |
| 1 (floor) | NO DIFFERENT + NEITHER-LEARNS is a floor result, not an answer | the floor rule (1.4.3): NOT ANSWERED (floor) overrides every verdict; O3 rewritten; in the registry (`floor_rule`, `scope_if_answered`, `does_not_establish`) |
| 1 / (c) wording | section 0 and the registry hypothesis said "per type" | the confirmatory question is A2-intake only (0, 1.1, registry `hypothesis`, `confirmatory_scope`); F2 named "reported, objective-limited, not confirmatory" |
| 2 (CRN) | y_k and y_0 share no keys under the current driver | no CRN assumed; y_0 = the D3 frozen-control table with the calibrated keying; tags and labels specified; reuse across checkpoints; build item with a bit-identity test (1.4.1, 7 item 9d, registry `initial_weights_baseline`) |
| 2 (Holm vs CI) | state that the Holm p and the unadjusted CI95 agree in direction | stated (1.4.4) |
| 2 (m*) | E2's MDE is at W 32, homogeneous seeds | provisional 0.15 from 8.10; m* at W 64 with heterogeneity stays a WS-STAT round 2 slot (1.4.3) |
| 3 (missing checks) | confirmation FWER with shared seeds; NO DIFFERENT under late learning; contrast power under learning; kappa-4 contrast size | shared seeds are no longer used; the fresh-seed confirmation error is a round 2 slot; the other three are the WS-STAT round 3 slot (5.4; D6-106 item 8) |
| 4 (sealing) | the launcher should refuse on the mint receipt; amend O1 | the launcher refuses on each role's mint receipt (3.4, registry `learner_side`); O1 amendment listed (9.2) |
| 4 (O2) | CAM's code runs inside the verifier process | D6-106 item 7: separate learner process with only LEARNER_BATCH_KEYS; no-privileged-path test and bit-equivalence test as build items and prerequisite (6.2, 7) |
| 4 (partition) | "novel to the learner" | in 3.1 and the registry (`novelty`, `region_partition`) |
| 5 (cuts) | step 4 contradicts ruling (e); step 5 changes the primary weights; step 6 makes the question unanswerable | removed; the allowed cuts are the optional arm, the extensions, D1/D2 and the packed CAM rate; then delay, not cut (4.6, D6-106 item 3) |
| 5 (disk) | the archive is a hard prerequisite | stated (4.7; 7 item 7), with the confirmation's extra disk |
| 6 (registry) | p-value / TOST definitions, margin units, floor rule, mandatory confirmation, tau bound, hypothesis wording; the cut list should not be in the entry | all added; the cut list removed; Holm removed from the discovery rule (8) |
| 7 (Phase 2 findings) | S-small seed variance reappears in the confirmation | addressed by fresh-seed confirmation (1.3) |
| (a) | DISCOVERY_PROTOCOL 9 still per-seed | noted as superseded for confirmatory use (1.3); amendment listed (9.2) |
| nice to have | linear-axis AUC and level contrasts at every checkpoint; learning-scenario power | added as secondaries (1.6 item 4); power under learning is in the round 3 slot |
| slots filled by E2 | v3 sha, reference, FPR, MDE | filled (5.1; registry `verifier`, `calibration`) |

### 11.2 Lead rulings (D6-106)

| item | ruling | where |
|---|---|---|
| 1 | confirmation = independent fresh-seed replication; conditional cost; no independence bound; Holm only for contrasts | 1.3, 4.4, 5.3, 8 |
| 2 | NO DIFFERENT needs the AUC TOST and the checkpoint-wise TOSTs; floor = NOT ANSWERED; O4 | 1.4.2-1.4.4, 1.8, 8 |
| 3 | allowed cuts only; delay rather than cut; the cut list is not in the registry | 4.6, 8 |
| 4 | the confirmatory question is A2-intake only | 0, 1.1, 1.7, 8 |
| 5 | initial-weights baseline tables and keys; build item | 1.4.1, 7, 8 |
| 6 | registry: floor rule, p-value and TOST definitions, margin units, mandatory confirmation; no cut list; re-validated | 8, 11.3 |
| 7 | sealing: O1 amended (mint after training); refusal on the mint receipt; O2 separate learner process plus test | 3.4, 6.2, 7, 9.2 |
| 8 | WS-STAT dependencies: round 3 for the contrast checks; round 2 for m*, power and the confirmation error | 5.4, 7, 10 |
| 9 | DISCOVERY_PROTOCOL 9 superseded for confirmatory use; amendment listed | 1.3, 9.2 |

### 11.3 Registry validation (revision 2)

* **Entry checks:** `entry_kind` = learning; `validate_entry` = [] (no problems).
* **Temporary registry:** `validate_registry` on the 5-entry temporary registry is ok, with no duplicates, no missing
  superseded ids and no entry with problems.
* **Criteria fingerprint** of the entry as printed in section 8:
  21e7015950d840669756c218346c1d583638dfa721648382069f9cee571481d2. It changes when any slot is filled, as it should.
* **Test module:** a copy of `tests/test_evalx_registry.py` with `REG` pointed at the temporary registry gives
  5 passed, 1 skipped (the proposals test, pointed at no file); the unmodified module on the repository's registry gives 6 passed.
* **Negative checks** on the same entry: removing `seeds.learner_seeds`, `seeds.sealed_eval_world_seeds` or
  `seeds.train_world_seeds`, emptying the sealed `sha256_commitment`, or removing `statistics.decision` each produces the
  validator's expected problem.
* **Slots:** the entry carries 18 distinct slot strings. They satisfy the validator's non-empty checks only as
  placeholders. The registration commit must replace every one, and the lead's registration check should refuse any
  entry that still contains `[[SLOT`.
