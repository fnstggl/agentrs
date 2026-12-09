# DRAFT — NOT REGISTERED

# Phase 3 preregistration draft: the confirmatory elementary-discovery comparison (Gate 3)

**Status: DRAFT. Nothing here is registered and nothing has been run.** No world was minted, no salt was generated,
no learner was trained and `docs/EXPERIMENT_REGISTRY.json` is unchanged. Several inputs are still being produced; each
is left as a marked slot, `[[SLOT: name — filled by <source>]]` (index in section 10). The draft becomes a registration
only through the order in section 6.7: slots filled, independent review, lead's DECISION_LOG entry, registry commit.

* Author: WS-P3 (branch `c6/p3-1`, from `origin/feat/crucible-6-universe` c1684d4ab, 2026-12-09).
* Governing text: RECOVERY_DIRECTIVE section 22, Gate 3 ("Complete preregistered comparative experiments using
  independently sealed worlds. Determine whether CAM learns faster, slower or no differently from competing
  architectures."), sections 6, 13, 14 and 21; DECISION_LOG D6-88 to D6-104, in particular D6-90 ruling 3, D6-101,
  D6-102, D6-103 and D6-104.
* Inputs read: `experiments/discovery/phase2/PROTOCOL.md`, `docs/PHASE2_PILOT.md`, `docs/reviews/REV_PHASE2_PILOT.md`
  (c6/rev-1 cb9716e43), `docs/DIAGNOSIS_PHASE2.md`, `docs/DISCOVERY_PROTOCOL.md` (4.4, 8.4-8.9, 9, 11-13),
  `docs/STAT_C6SCI3.md`, `docs/reviews/REV_C6SCI3.md` (c6/rev-1), `docs/STAT_C6SCI3_A2.md` (c6/stat-1 9f9a97036),
  `discovery/{disc_verifier,verifier,levels,scoring}.py`, `docs/INTERFACE_CONTRACTS_v5.md`, the L4-T entry in
  `docs/EXPERIMENT_REGISTRY.json` with `scripts/l4_seal.py` and `evalx/l1a2_sealed.py`, `tests/test_evalx_registry.py`,
  WS-DX E2 on c6/dx-2 (dcf79effe, 5ce3a6437) and WS-CAMV on c6/camv-1.
* Companion script: `experiments/discovery/phase3/estimate.py` (compute plan and provisional power from committed
  numbers only; standard library; runs in under a second).
* The sealed directory was never opened. The sealing mechanism is described from code and documents only.

## 0. The design in one table

| item | draft choice | where |
|---|---|---|
| question | per Family A v2 type: does CAM-baseline (adapter 6.0, as vendored) learn faster, slower or no differently than recurrent PPO, wm_dreamer and ppo_icm, within a common budget of 3e6 active transitions, under the declared intake signal | 1 |
| discovery readout | time to first VERIFIED D3 (DISC_D3 v3), interval-censored on a 4-point claim grid (1e5, 3e5, 1e6, 3e6), confirmed on an independent sealed block | 1.3 |
| primary contrast | delta = AUC(CAM) - AUC(X), AUC = log-transition-weighted mean of the caused-rate gain over the arm's own initial weights on the sealed fresh block; world-paired cluster bootstrap (worlds x seeds), 10,000 resamples; FASTER / SLOWER / NO DIFFERENT (equivalence margin 0.05) / INCONCLUSIVE | 1.4 |
| headline family | A2-intake x {PPO, wm_dreamer, ppo_icm}, Holm over 3 (the only type whose primary manifestation the intake signal rewards); the other four types form a secondary, objective-limited family (Holm over 12) | 1.4, 1.7 |
| arms | random, frozen (PPO-RNN initialisation), recurrent PPO, CAM-baseline 6.0, wm_dreamer, ppo_icm; CAM-improved variants only in a separate registration | 2 |
| hyperparameters | "untuned for all": no arm uses a value selected on any Family A run; wm_dreamer therefore runs DreamerHParams() defaults, not PHASE2_HP | 2.2 |
| worlds | Family A v2, all five types; training pool of 1,024 A2-mixed worlds; per type sealed fresh and test-novel blocks of 64 worlds, plus an independent confirmation pair of 64 + 64 | 3 |
| sealing | three salts (train, evaluation, confirmation) generated and COMMITTED before any run; evaluation and confirmation worlds MINTED only after every training run has ended and every checkpoint hash is committed | 3.2, 6.7 |
| seeds and episodes | 5 learner seeds per arm (50-54); 4 episodes per world for every arm, CAM included | 4.1 |
| budgets | B_common = 3e6 for every learning arm; PPO and ppo_icm extended to 1e7 (descriptive only) | 4.2 |
| compute | about 430 CPU-h expected (340 at CAM's packed rate); upper bound about 940; about 25 h wall on a 14-CPU lane | 4.4-4.6 |
| verification | DISC_D3 v3 `[[SLOT: v3 sha — WS-DX E2]]`; size in scope `[[SLOT — WS-STAT round 2]]`; multiplicity `[[SLOT — WS-STAT round 2]]` | 5 |

## 1. Questions, estimands and decision rules

### 1.1 The question

Gate 3 asks whether CAM learns faster, slower or no differently from competing architectures, on independently
sealed worlds. In Crucible terms: on Family A v2, for each mechanism type, how many active agent-environment
transitions does each architecture need before its frozen checkpoints reproduce the hidden mechanism on fresh worlds,
and how does CAM-baseline's learning progress compare with each competitor's at equal experience?

No directional hypothesis is registered (section 1.9 states the pre-declared expectations, which are not criteria).

### 1.2 Units and notation

* **Types** t in (intake, thermal, ignition, mixing, catalysis), the Family A v2 families A2-t. Results are always per
  type, never pooled across types (D6-101 ruling 1).
* **Arms** a. CAM = CAM-baseline, adapter 6.0. Competitors X in (PPO, wm_dreamer, ppo_icm). Controls: random, frozen.
* **Experience** n = cumulative ACTIVE agent transitions (contract v5 section 6). Dead and padded slots, evaluation,
  replayed and imagined transitions are never experience.
* **Claim grid** G = (g1, g2, g3, g4) = (1e5, 3e5, 1e6, 3e6); g0 = the initial weights. Each run's checkpoint k is the
  first one the harness takes at or above g_k; its exact count is recorded and analyses use the nominal g_k (Phase 2
  rule, PROTOCOL section 5: the overshoot is under one update).
* **Blocks** (section 3): F_t, the sealed fresh block of A2-t (val split, W = 64); N_t, the sealed test-novel block
  (W = 64); F'_t and N'_t, the confirmation pair (W = 64 each). Nuisance, knockout, ablation and role-twin sets derive
  from F_t (or F'_t) exactly as `DiscVerifier` derives them.
* **The metric** y[a, s, w, k] = the D3 "caused" rate of seed s's checkpoint k on world w of F_t: the fraction of the
  world's E x A = 4 x 2 agent-episodes in which the agent itself caused the A2-t record's primary manifestation, under
  DISC_D3 v3 attribution (thermal and ignition: only firings at a cell the agent APPLY_HEATed within 16 ticks; intake:
  the agent's own credited REACT; mixing and catalysis: v1 proximity). It is the candidate table that
  `DiscVerifier` builds for the reproducibility check, so the primary contrast and the D3 verdict read the same
  rollouts.
* **The unit of analysis** is the (seed, world) cell; the world is the independent layout unit (C6-SCI-3); seeds are
  independent training runs.

### 1.3 Discovery readout: time to first confirmed VERIFIED D3 (per type and arm)

* At every claim checkpoint g_k of every learning arm, the D3 verdict for type t is computed by
  `DiscVerifier(cfg, F_t, ..., N_t, ..., dproto=DISC_D3_V3)` with the arm's 5 seeds as the candidate and the standard
  controls (random on the same worlds, the arm's own initial weights paired by seed, WAIT-only, the
  contingency-shuffled replay of its own actions), `full=False` (it stops at the first failing check).
* T_VER(a, t) = the interval (g_{k-1}, g_k] of the first claim checkpoint whose verdict is VERIFIED **and** is
  confirmed under the multiplicity rule (section 5.3). It is right-censored at B_common when no checkpoint qualifies.
  No exact discovery time inside an interval is claimed (RECOVERY_DIRECTIVE section 14).
* The default confirmation (option C in section 5.3, this draft's proposal): the first VERIFIED checkpoint g_k* of
  (a, t) on F_t is re-verified at the same checkpoint on F'_t / N'_t. T_VER is (g_{k*-1}, g_k*] iff that verdict is
  VERIFIED. Otherwise (a, t) is reported as "first VERIFIED at g_k*, not confirmed" and censored at B_common; there is
  no second confirmation attempt.
* T_VER is a verdict sequence, not an estimate: its error control is the D3 rule's per-claim size plus the
  multiplicity rule. It is not bootstrapped (it is discrete, thresholded and censored; a bootstrap of verdict times is
  a double bootstrap whose percentile interval behaves poorly). The between-arm comparison of learning speed is the
  continuous contrast of section 1.4.
* random and frozen are verified once per type, at their only checkpoint. They are known negatives: a confirmed
  VERIFIED verdict for either is an instrument failure for that type (outcome O8, section 1.8), not a discovery.

### 1.4 Primary contrast: learning progress at equal experience

**Estimator (exact).** For arm a, seed s, world w of F_t:

```
gain[a, s, w, k] = y[a, s, w, k] - y[a, s, w, 0]                   (paired by seed and world; k = 1..4)
A[a, s, w]       = sum_k lambda_k * gain[a, s, w, k]
lambda           = (0.1615, 0.3385, 0.3385, 0.1615)
```

lambda is the trapezoid rule on log10(n) over [log10 1e5, log10 3e6], normalised to sum 1 (interval widths 0.4771,
0.5229, 0.4771 decades). A[a, s, w] is therefore the mean gain over the initial weights along the log-experience axis
(the same AUC convention as DISCOVERY_PROTOCOL section 9). The arm estimate is the grand mean
A_hat[a] = mean over s and w of A[a, s, w]. The contrast against competitor X is

```
delta[t, X] = A_hat[CAM] - A_hat[X]                                (positive = CAM made more progress)
```

Why the gain over the arm's own initial weights: architectures differ in their untrained behaviour (an untrained CAM
and an untrained PPO-RNN do not produce the same chance rates), and Gate 3 asks about learning, so the initial offset
is removed per seed and world. The level contrast at B_common is reported as a secondary measure (1.6).

**Bootstrap.** `evalx.l1a2.hierarchical_replicates({"cam": A[CAM] (5 x 64), "x": A[X] (5 x 64)}, 10_000,
stream="crucible6/G3-P3-A2-elementary-discovery-v1/contrast/v1/<t>/cam-vs-<X>")`: worlds resampled with one draw shared
by both arms (they are evaluated on the same F_t), seeds resampled per arm, each seed's four checkpoints moving
together. delta* = rep["cam"] - rep["x"]. Percentile intervals: CI95 = [2.5, 97.5] and CI90 = [5, 95] percentiles of
delta*. One-sided bootstrap p-values: p_le(c) = (1 + #{delta* <= c}) / 10,001 and p_ge(c) likewise;
p_two = min(1, 2 min(p_le(0), p_ge(0))); p_TOST = max(p_le(-Delta), p_ge(+Delta)).

**Equivalence margin.** Delta = 0.05 in units of caused-rate gain averaged over the log-experience axis: one D3 margin
(levels.margin("D3")), the smallest excess the programme's instrument treats as an effect. A smaller difference is
below the declared resolution of the verifier. Provisional power for this margin is in section 5.4.

**Decision rule per (t, X)** (alpha = 0.05; Holm within a family, below):

| verdict | condition |
|---|---|
| FASTER | Holm-adjusted p_two < 0.05 AND CI95 lower bound of delta > 0 AND at least 4 of 5 CAM seeds have mean_w A[CAM, s, w] > A_hat[X] |
| SLOWER | Holm-adjusted p_two < 0.05 AND CI95 upper bound of delta < 0 AND at least 4 of 5 X seeds have mean_w A[X, s, w] > A_hat[CAM] |
| NO DIFFERENT | Holm-adjusted p_TOST < 0.05 (for a single test: CI90 inside (-0.05, +0.05)) and neither FASTER nor SLOWER |
| FASTER (or SLOWER) within the equivalence margin | both the directional verdict and the equivalence test pass: reported as a resolved difference smaller than 0.05 |
| INCONCLUSIVE | otherwise |

The seed rule (as L4-T's 4-of-5) guards against a difference carried by one seed: resampling S seeds sees about
(S - 1)/S of the between-seed variance, 4/5 at S = 5 (REV_PHASE2_PILOT section 3; REV_C6SCI3 probes FH4/FH5).

Annotation NEITHER-LEARNS (attached to any verdict): for both arms, at every claim checkpoint, the CI95 upper bound of
(y[a, ., ., k] - y[random]) on F_t is at most 0.05. It turns "NO DIFFERENT" into "no difference within B_common, and
neither arm exceeds chance by one margin at any checkpoint".

**Contrast families and multiplicity.**
* **F1 (headline):** A2-intake x {PPO, wm_dreamer, ppo_icm}. Holm over the 3 p_two values; separately Holm over the 3
  p_TOST values. Intake is the one type whose primary manifestation the intake signal rewards (D6-101 ruling 1).
* **F2 (secondary, objective-limited):** {thermal, ignition, mixing, catalysis} x {PPO, wm_dreamer, ppo_icm}; Holm over
  12 within each test kind. Every F2 result carries the label of section 1.7.
* The contrast families are separate from the discovery claim families of section 5.3: contrasts are statements about
  learning progress, not discovery claims.

### 1.5 Key secondary: time to the verifier's detectable effect

* e[a, k] = mean_{s,w} y[a, s, w, k] - mean_{s',w} y[random, s', w] (excess over the random arm on the same worlds).
* m* = the D3 verdict's minimum detectable effect at power 0.8 at this design: `[[SLOT: m* on Family A v2 under DISC_D3 v3 at W 64, S 5, E 4 — filled by WS-DX E2 / WS-STAT round 2]]`; provisional 0.15 (DISCOVERY_PROTOCOL 8.7, A v1, W 32).
* tau[a] = g1 if e[a, 1] >= m* (left-censored at the first claim checkpoint); else the log-linear interpolation
  log10 tau = log10 g_{k-1} + (m* - e[a, k-1]) / (e[a, k] - e[a, k-1]) x (log10 g_k - log10 g_{k-1}) at the first k with
  e[a, k] >= m*; else censored at B_common. L[a] = log10 min(tau[a], B_common), the restricted log-time.
* rho[t, X] = L[CAM] - L[X] (negative = CAM faster). Bootstrap: the same stream for every checkpoint, so each
  replicate draws the same worlds and seeds at every k and its curve is coherent; tau and L recomputed per replicate.
* **NOT ESTIMABLE** when both arms' point estimates are censored (the WS-CL precedent, D6-97: never reported as a
  ratio of 1). Otherwise: CAM faster iff CI95 upper bound of rho < 0; slower iff CI95 lower bound > 0; equivalent iff
  CI90 inside (-0.5, +0.5) decades (one claim-grid step, a factor of about 3.2); else inconclusive. No Holm: this is a
  secondary measure, reported with the primary verdict and never replacing it.

### 1.6 Other secondary measures (reported, not gating)

1. **Held-out return curves:** declared intake return per agent-episode on F_t at g0..g4 (and 1e7 for the extended
   arms), per type and arm, with CIs, against the arm's initial weights and against random.
2. **Familiar / start-moved / held-out side by side** (D6-101 ruling 3): return and caused rate on the familiar set
   (32 training-pool worlds per type), the start-moved set (the same worlds with the agents moved to another reachable
   start cell, `disc_variants.agent_redraw_reachable`, species unchanged) and F_t, at every evaluated checkpoint, with
   the gaps held-out minus familiar and start-moved minus familiar and their CIs. A training-pool gain alone is never
   reported as learning a mechanism.
3. **Frozen-evaluation upper bounds:** per arm, type and claim checkpoint, the CI95 upper bound of
   (y[a] - y[random]) and of the gain over the initial weights on F_t. When nothing is verified these are the main
   negative evidence (REV_PHASE2_PILOT item 4).
4. **Level contrast at B_common:** mean y[CAM, ., ., 4] - mean y[X, ., ., 4] with CI95.
5. **Compute-normalised view** (RECOVERY_DIRECTIVE section 14): CPU-h, training FLOPs and wall clock to each
   checkpoint per arm; the curves of item 1 and the AUC plotted against CPU-h as well as transitions. Sample, compute
   and wall-clock efficiency are reported separately; only the transition axis is gating.
6. **D1 / D2: descriptive only** (D6-102 ruling 3). CAM: in-context D1 / D2 UNAVAILABLE (D6-94 ruling 3); its on-policy
   A-intake readout is reported without a verdict. wm_dreamer: in-context D1 / D2 reported without a verdict. PPO,
   ppo_icm, random, frozen: UNAVAILABLE. At B_common only (cut item 3 in section 4.6).
7. **Extension checkpoints** (PPO and ppo_icm at 1e7): D3 verdicts, curves and upper bounds, all descriptive. They are
   outside every claim family and never enter a Gate 3 contrast; a VERIFIED verdict there is reported as exploratory and
   needs its own registration.
8. **Per-seed values** of every quantity above (no pooled number hides seed heterogeneity).

### 1.7 Objective scope (D6-101 ruling 1) and what is interpretable

Under the intake signal, only A2-intake's primary manifestation is rewarded. Thermal, ignition, mixing and catalysis
are "not reward-driven under the declared intake signal", and learner comparisons there are interpretable only for
learners with a declared intrinsic or experimentation drive. Of the Phase 3 arms only ppo_icm has one. CAM-baseline
has none (CAM_AUDIT: no intrinsic reward; the ensemble disagreement is unused). Hence:

* the Gate 3 answer for CAM-baseline is confirmatory on **A2-intake** (family F1);
* on the other four types every CAM-baseline result is reported with the label "objective-limited: CAM-baseline has no
  declared drive toward this type under the intake signal"; a failure there is never reported as "cannot discover";
* a confirmed CAM-baseline discovery on a non-intake type is still a discovery claim (it reproduces a mechanism the
  signal does not reward), reported as such;
* the CAM-improved variant CAM-ensdis-1 has a declared drive, so its own registration (section 2.3) can make
  confirmatory statements on those types.

### 1.8 What each outcome would and would not show

Per type; the headline is A2-intake.

| # | outcome | would show | would NOT show |
|---|---|---|---|
| O1 | CAM confirmed (T_VER at g_k) with X unconfirmed through g_k, and delta FASTER | CAM-baseline (6.0, untuned) reaches verified, reliable reproduction of A2-t on sealed fresh worlds with fewer active transitions than X, and makes more learning progress at equal experience | compute efficiency (CAM costs about 70x PPO's CPU per transition: always reported beside it), mechanism understanding (D1/D2), any component's role (no ablation is registered), tuned-configuration superiority, other families or signals, budgets beyond 3e6 |
| O2 | delta FASTER, no confirmed discovery in either arm | more progress toward reproduction within B_common | a discovery; an effect above the verifier's detectable size; that the difference persists at larger budgets |
| O3 | NO DIFFERENT with NEITHER-LEARNS | within 3e6 transitions neither architecture learns A2-t beyond one margin above chance, and their progress differs by less than 0.05 | that CAM (or X) cannot learn A2-t; anything about larger budgets, other signals, curricula or tuned settings; for non-intake types, anything about discovery ability (objective-limited) |
| O4 | NO DIFFERENT with learning (at least one arm's excess has CI95 lower bound > 0.05 at some checkpoint) | both learn, at rates indistinguishable within plus or minus 0.05 | equality of final competence beyond B_common; equal compute cost |
| O5 | SLOWER (mirror of O1 / O2) | CAM-baseline makes less progress than X at equal experience | that CAM's architecture is worse in general (untuned, one signal, one family) |
| O6 | INCONCLUSIVE | the CI is reported; the design could not resolve the difference | anything directional or equivalence |
| O7 | primary and secondary disagree (delta vs rho, or delta vs the T_VER ordering) | reported side by side; the headline follows the primary rule and the disagreement is flagged | a resolution of the disagreement |
| O8 | random or frozen VERIFIED and confirmed on a type | an instrument failure on that type: every claim for that type is suspended (INVALID) pending review | a discovery by anyone |
| O9 | any result on thermal, ignition, mixing, catalysis | as O1-O6, labelled objective-limited (1.7) | that a reward-only learner "cannot discover" the type |

### 1.9 Pre-declared expectations (development-based; NOT criteria)

From the Phase 2 pilot (0 of 122 claims verified; no arm passed "learns at all" at its final checkpoint) and WS-DIAG
(H1 objective, H2 memorisation): (E1) no arm confirms a D3 discovery on any type within 3e6; (E2) on A2-intake the
CAM-vs-X verdicts are NO DIFFERENT with NEITHER-LEARNS, or INCONCLUSIVE; (E3) PPO's familiar-layout return rises by 1e7
without a held-out or start-moved gain. These are recorded so that the report cannot redefine success afterwards; none
of them is tested or gating.

## 2. Arms

### 2.1 The arms

Every arm sees the v5 observation (`env.observe` of the A v2 profile), the same 22 physical action ids, the same
training pool and the declared intake signal, with 32 world slots x 2 agents = 64 actors and horizon 256, exactly as in
Phase 2 (PROTOCOL sections 2-3). No arm receives a family name, mechanism type, hidden parameter, recipe, plan,
solution trajectory, detector output or verifier outcome.

| arm | adapter (v5) | path | learns | budget | role |
|---|---|---|---|---|---|
| random | `learners.baselines.RandomLearner` (uniform over the 22 ids) | fused | no | none (evaluation only) | chance control; D3 known negative |
| frozen | `learners.baselines.FrozenLearner(hp=L1_PPO)`: the PPO-RNN at seed s's initialisation | fused | no | none (evaluation only) | random-initialisation control; equals PPO's g0 |
| PPO | `learners.ppo_adapter.RecurrentPPO(hp=L1_PPO)` | fused | yes | 3e6 common, extended to 1e7 | competitor |
| CAM | `learners.cam_adapter.CamAdapter("CAM-baseline")`, adapter 6.0, impl "fast", torch threads 2, vendored sl core 190daabe6 with base.yaml (VENDOR.json verified at import) | object | yes | 3e6 | the architecture under test; immutable |
| wm_dreamer | `make_wm_learner("wm_dreamer", cfg, seed)` with `DreamerHParams()` defaults (2.2) | fused | yes | 3e6 | model-based competitor |
| ppo_icm | `make_curiosity_learner("ppo_icm", cfg, seed, L1_PPO)`, `ICMHParams()` defaults | fused | yes | 3e6 common, extended to 1e7 | curiosity competitor (the only arm with an intrinsic drive) |
| wm_dreamer_p2hp (optional) | wm_dreamer with `PHASE2_HP` | fused | yes | 3e6 | REPORTED arm only: tuned on Family A v1 intake development worlds; never in a Gate 3 contrast; first to be cut |

Every CAM record carries "CAM-baseline, adapter 6.0" with its adapter version, impl, threads and module sha256
(Phase 2 amendment C); adapter 5.0 is never used or pooled. MKL_DYNAMIC=FALSE for every run.

### 2.2 Hyperparameter policy: untuned for all

**Policy.** No arm uses a hyperparameter value that was selected using any Family A run (v1 or v2, development or
otherwise). Every arm runs the configuration fixed before its first Family A training: the declared tuning budget on
Family A is zero configurations for every arm.

| arm | configuration | where it was chosen |
|---|---|---|
| CAM | sl `configs/sl/base.yaml` at 190daabe6 (vendored) | CAM's original development; never on Crucible |
| PPO, frozen | `benchmarks.runner.L1_PPO` (lr 3e-4 constant, ent 0.05, 4 x 4 minibatches, T 64, GRU 128) | Crucible ladder L1 worlds (L1-A) |
| ppo_icm | L1_PPO + `ICMHParams()` | as PPO; ICM published defaults |
| wm_dreamer | `DreamerHParams()` (head_input "current", vec_coef 1, repval_coef 0, rew_event_weight 0) | Crucible ladder level-0 pilots (WM_LEARNERS, DreamerHParams docstring) |

**Why not an equal tuning budget per arm.** CAM-baseline is immutable as vendored (D6-90; D6-101 ruling 5). Tuning any
CAM hyperparameter creates a named CAM variant, and D6-90 ruling 3 allows a variant only in a separate registration.
An equal-budget comparison is therefore possible only as a separate registration with a "CAM-baseline-tuned" variant
as an arm. Within this registration, "untuned for all" is the only symmetric policy.

**What it removes** (REV_PHASE2_PILOT item 5): wm_dreamer's PHASE2_HP was selected on Family A v1 A-intake development
worlds; under this policy it is not used in any contrast (it survives only as the optional reported arm).

**Residual asymmetry, disclosed and not removable:** PPO's, ppo_icm's and wm_dreamer's defaults were chosen inside
Crucible (ladder L0/L1 worlds, intake signal, same observation and action interfaces); CAM's were chosen in its own
environment. If anything this favours the competitors. Known development weaknesses are kept as they are, because
fixing them would be Family A tuning: PPO's entropy coefficient 0.05 (DIAGNOSIS_PHASE2 H7: contributing, not
sufficient) and wm_dreamer's defaults (WM_LEARNERS 3.1: did not learn A-intake in 2M transitions, one seed).

### 2.3 CAM-improved variants (separate registration only)

`[[SLOT: CAM-improved variant registration(s) — filled by the lead after WS-CAMV's CAM-ensdis-1 pilot and cam60's Phase 2 numbers; a separate registry entry (D6-90 ruling 3, D6-101 ruling 5)]]`

What this draft proposes for that entry, so that it can be compared with Phase 3 without contaminating it:
* the same design: training-pool salt and pool content, budgets, claim grid, W, S, E, sets and statistics;
* its OWN evaluation and confirmation salts, committed before its runs and minted after them;
* the CAM-baseline comparator may be Phase 3's CAM-baseline training runs, identified by their committed checkpoint
  hashes and re-scored on the variant's own sealed blocks (training never touches sealed worlds), which saves about
  170-255 CPU-h; or fresh runs, at the lead's choice;
* its primary contrast is CAM-ensdis-1 vs CAM-baseline per type; because CAM-ensdis-1 declares an experimentation
  drive, thermal, ignition, mixing and catalysis are interpretable for it (D6-101 ruling 1), vs CAM-baseline and vs
  ppo_icm.

Status at writing (c6/camv-1 status file): the A2 pilot is at about 1e5-1e6 transitions; at 1e5 one CAM-ensdis-1 seed
collapsed onto one EMIT id and the drive's controllable part is about 0.5% of the disagreement (development data).

## 3. Worlds

### 3.1 Family and why

Family A v2 (`gen.disc.family_a2`; A2-intake, A2-thermal, A2-ignition, A2-mixing, A2-catalysis, A2-mixed), calibrated in
D6-100 (LEARNABILITY 6.4, f2a5184dd). The reason is environment-level and independent of any learner's result
(D6-101 ruling 2): in A v1 the passive heat path lets WAIT-only agents trigger thermal and ignition laws (sitter 15/16),
inflating the heat-type chance baseline to about 0.1. A v2 draws the thermal and ignition thresholds inside each world's
measured window (sitter and WAIT-only triggers 0/32; random about 2.3-2.5e-3 per world-episode); its intake, mixing and
catalysis types are the A v1 types re-exported unchanged under the A2 names and a disjoint seed space. All five types are
used.

The mechanism-region partition (train / val / test-same = region A; test-novel = region B) is the one A v2 was
calibrated with, under the public development salt id `gen.disc.common.PUBLIC_SALT_ID`. Sealing applies to world seeds,
not to the region partition (a sealed partition would need a generator change and a recalibration; it reveals nothing
to a learner trained from scratch). This is recorded as a design choice for review (section 9, item 7).

### 3.2 Salts, blocks and seed rules

Three salts, each `secrets.token_hex(32)`, are generated once by the evaluator procedure (`p3_seal.py init-salts`, to
be built; the `l4_seal.py` / `l1a2_sealed.py` pattern) and stored only in the experiment's sealed directory under the
sealed root that DISCOVERY_PROTOCOL O1 approves (`/root/.crucible6_sealed/disc/<experiment-id>/`, 0700 / 0600; never
in an environment variable; never printed). **Their commitments are published in the registration commit, before any
run:**

```
commitment[role] = sha256("crucible6/G3-P3-A2-elementary-discovery-v1/salt-commitment/<role>/" + salt[role])
role in (train, eval, confirm)
```

`[[SLOT: salt commitments (train, eval, confirm) — filled by the evaluator's init-salts receipt before the registration commit]]`

Seeds (the L4-T rule with a role, family and split in the hash input):

```
seed_i = int.from_bytes(sha256("crucible6/G3-P3-A2-elementary-discovery-v1/<role>/<family>/<split>/<salt>/<i>")[:4],
                        "little") | 2**31          # top bit set; development seeds have it clear (gen.disc.dev_seeds)
```

Worlds are admitted by `gen.disc.generate(family, seed, split)` (deterministic seed walk; A v2 rejects worlds with an
empty threshold window). A set is the first n admitted candidates in order. Minting refuses (nothing written) if any
requested or used seed meets another role's set, another type's set, the training pool or any other sealed set under
the root; a candidate whose walked seed collides is skipped and counted. Every development block (WS-DX 0-7127,
WS-STAT 40000-63999, Phase 2, WS-CAMV, WS-DIAG pools) has the top bit clear, so it is disjoint by construction; the check
is still run against every pool manifest under `/workspace/crucible6-runs` that names A v2 seeds.

### 3.3 Sets

| set | role | salt / family / split | worlds | built | learner-visible |
|---|---|---|---|---|---|
| train pool | training (VecEnv, shuffled order) | train / A2-mixed / train | 1,024 (type = seed mod 5, about 205 per type) | at registration, before any run; content sha256 committed `[[SLOT: train pool content sha256 and seed-list commitment — filled by the pool build before the registration commit]]` | yes |
| familiar | secondary evaluation | the first 32 training-pool worlds of each type | 160 | with the pool | yes (training worlds) |
| start-moved | secondary evaluation | familiar, agents moved to another reachable start cell (`agent_redraw_reachable`; species unchanged) | 160 | with the pool | variant of training worlds |
| F_t | D3 fresh block, primary contrast, held-out curves | eval / A2-t / val | 64 per type | after training | no |
| N_t | D3 generalisation part (a) | eval / A2-t / test-novel | 64 per type | after training | no |
| nuisance, knockout, ablation map, role twins | D3 checks | derived from F_t by `DiscVerifier` | as F_t | at scoring | no |
| F'_t, N'_t | confirmation | confirm / A2-t / val and test-novel | 64 + 64 per type | after training (with F_t) | no |

Why 1,024 training worlds (Phase 2 used 200): WS-DIAG found that 200 worlds let recurrent PPO memorise start-pose
routes (H2), and D6-101 ruling 3 requires the training-pool gain to be reported apart from held-out learning. 1,024 is the
L-series standard, costs about 1.1 CPU-h to generate (estimate.py), and each world is visited about 10 times at 3e6
transitions instead of about 50. A larger pool does not by itself produce generalisation (WS-DIAG 4.5: 3,000 worlds, no
learning in 3e6). Recorded as a design choice for review (section 9, item 8).

### 3.4 How Phase 3 sealing differs from L4-T, and why

* L4-T generated its salt at mint time, after training; its learner-side scripts refused to start while the sealed
  directory existed. Phase 3 commits its salts BEFORE any run (so the evaluator cannot draw a second set after seeing
  anything, and git order shows it), and mints the worlds AFTER training (so no evaluation world exists while a learner
  runs). The training launcher therefore cannot refuse on the directory's existence; instead it refuses while a
  salt-like environment variable is set or while any Phase 3 evaluation pool file exists, and `p3_seal.py mint` refuses
  while any Phase 3 training process lives (the `l4_seal.py` checks).
* The train salt is read once, by the world-side pool builder at registration (cache_dir None); the training pool is
  learner-visible anyway. The eval and confirm salts are read only by `mint` and `load_verified`.
* As in L4-T, isolation is procedural (one root user); the tamper evidence is git order (D6-89 F2): salt commitments
  before any run, checkpoint SHA256SUMS before the mint, minted seed-list commitments before scoring.

## 4. Budgets, seeds, checkpoints and compute

### 4.1 Seeds and keys

* Learner seeds 50, 51, 52, 53, 54 for every arm (random: action-sampling seeds; frozen: PPO-RNN initialisation
  seeds), re-checked unused at registration as L4-T did (run manifests under `/workspace/crucible6-runs` and the
  registry).
* Environment and rollout keys follow the Phase 2 driver's conventions, fixed in the protocol module
  `[[SLOT: protocol_sha256 — filled by the Phase 3 build at the registration commit]]`.
* Evaluation and verifier action-sampling streams are fixed per (block, arm, seed) and are the same at every checkpoint
  (common random numbers, as Phase 2 section 6), which also makes the initial-weights tables reusable across
  checkpoints.

### 4.2 Budgets and how the asymmetry is handled

| arm | active-transition budget | checkpoints kept | claim checkpoints (D3, contrasts) |
|---|---|---|---|
| PPO | 1e7 | 0, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7 | 1e5, 3e5, 1e6, 3e6 |
| ppo_icm | 1e7 | as PPO | as PPO |
| wm_dreamer (and the optional p2hp arm) | 3e6 | 0 ... 3e6 | as PPO |
| CAM | 3e6 | 1e5, 3e5, 1e6, 3e6 and the latest resume state; the initial checkpoint is regenerated from the seed (its sha256 recorded at run start and checked) | as PPO |
| random, frozen | none | - | g0 only |

* **B_common = 3e6** for every learning arm. Every Gate 3 contrast stops at B_common. Why 3e6: the pilot showed no
  learning by any arm at 1e6 (D6-104), so a 1e6 comparison would most likely end with both arms censored; 3e6 is one
  half-decade beyond it at a CAM cost of about 255 CPU-h (planning) for 5 seeds; 1e7 for CAM (about 850 CPU-h) is out of
  proportion.
* **Declared asymmetry:** PPO and ppo_icm continue to 1e7 because they are cheap (12.5 and 21.5 CPU-h for 5 seeds) and
  because PPO's 1e7 memorisation (PHASE2_PILOT section 3) is a reference point; their 1e7 results are descriptive
  (1.6 item 7). No other budget differs.
* Budgets count active transitions only. Adapter 6.0's dropped transitions (about 9%, CAM_ADAPTER 3.5) are real
  experience and count toward CAM's budget. Imagined (wm_dreamer) and replayed transitions never count.
* No early stopping, no interim look: every run goes to its budget; sealed blocks do not exist until all runs end.

### 4.3 Evaluation schedule

* Training processes evaluate nothing (no in-process evaluation, unlike Phase 2). All evaluation is post hoc, from kept
  checkpoints, by the evaluator: familiar and start-moved (E = 2) at g0..g4 for every learning arm, plus 1e3-3e4 for the
  fused arms and 1e7 for the extended arms; F_t (E = 4) through the D3 scoring at g0..g4.
* Training progress telemetry (training-pool return, losses, entropy) is written to the run records for the
  Observatory. No decision may depend on it.

### 4.4 Compute plan (CPU-h; `estimate.py`, development rates)

Rates: training per 1e6 active transitions per seed from PHASE2_PILOT section 6 (CAM 17, PPO 0.25, wm_dreamer 1.06,
ppo_icm 0.43); CAM's packed adapter-6.0 rate as an alternative (2 CPUs at about 50 transitions/s: at most 11.1);
object-path decisions 1.63 CPU-h per 1e6 for frozen evaluation (cam60) and 4.5 for D3 scoring (Phase 2's CAM D3 time);
fused D3 from DISCOVERY_PROTOCOL section 11 scaled to this design (655,360 decisions per rollout set). `[[SLOT: cam60 measured costs — filled by WS-EXP]]` replace the CAM rates when they land.

| component | planning (CAM 17 / 1e6) | CAM packed (11.1 / 1e6) |
|---|---|---|
| training: CAM (5 x 3e6) | 255.0 | 166.7 |
| training: PPO (5 x 1e7) / ppo_icm (5 x 1e7) / wm_dreamer (5 x 3e6) | 12.5 / 21.5 / 15.9 | same |
| evaluation, familiar + start-moved: CAM / all fused arms | 13.3 / 2.5 | same |
| D3 scoring, expected (every claim fails reproducibility, as all 122 Phase 2 claims did): CAM / fused arms | 74.1 / 10.6 | same |
| world generation: training pool / sealed blocks | 1.1 / 1.4 | same |
| allowances: descriptive D1/D2; smoke runs, tests, build | 10.0 / 10.0 | same |
| **total, expected** | **428** | **339** |
| total, upper bound (every check computed at every claim checkpoint, plus one confirmation per learner and type) | 939 | 851 |
| optional reported arm wm_dreamer_p2hp (training + scoring) | +19 | +19 |

The upper bound is dominated by CAM's D3 scoring (533 CPU-h if every CAM claim ran every check and every type needed a
confirmation): that is the outcome in which CAM verifies everything, and it would justify the compute.

### 4.5 Wall clock under realistic lanes

Lanes are 2-14 logical CPUs and never touch CPUs 0-23, 56-79, 48-55 or 96-103. Each CAM run uses 2 logical CPUs at
about 50 transitions/s, so 3e6 takes about 16.7 h whatever the lane; this is the critical path. Every CAM seed must use
the same thread count (it changes floating-point reduction order). 8 threads give about 150 transitions/s with the fast
path (D6-95), but 2-thread packing has 1.27x the aggregate throughput per CPU (D6-95), and five 8-thread runs would
need 40 CPUs at once; below about 40 CPUs, 2 threads give the shorter wall clock. Realistic Phase 3 lanes once cam60, WS-DX E2 and WS-STAT round 2 have
finished: 40-47,106-111 (14 CPUs; WS-EXP's), plus possibly 28-29,84-85, 30-31,86-87 or 34-35,90-91 (4 each).
`[[SLOT: lane allocation and disk plan — filled by the lead]]`

| lane CPUs | CAM runs in parallel | training wall (h) | post-training, expected (h) | total expected (h) | total upper (h) |
|---|---|---|---|---|---|
| 10 | 5 | 21.7 | 12.0 | 33.6 | 93.8 |
| 14 | 5 | 16.7 | 8.6 | 25.2 | 68.2 |
| 22 | 5 | 16.7 | 5.4 | 22.1 | 49.5 |
| 30 | 5 | 16.7 | 4.0 | 20.7 | 40.7 |

Post-training covers the hash commit, the mint, frozen evaluation and scoring at 85% parallel efficiency.

### 4.6 What is cut first if compute is short (decided BEFORE registration; cumulative)

| step | cut | expected total after it (CPU-h) |
|---|---|---|
| 0 | full draft, optional reported arm included | 447 |
| 1 | drop the reported arm wm_dreamer_p2hp | 428 |
| 2 | ppo_icm extension 1e7 -> 3e6 (PPO keeps 1e7) | 412 |
| 3 | drop the descriptive D1 / D2 | 402 |
| 4 | CAM D3 episodes per world 4 -> 2 (needs a WS-STAT cell or a ruling: only E 1 and 4 are in round 2's scope) | 365 |
| 5 | claim grid K 4 -> 3 (drop 3e5) | 353 |
| 6 | last resort: B_common 3e6 -> 1e6 (CAM and wm_dreamer to 1e6; grid 1e5, 3e5, 1e6). It repeats the pilot's budget and makes "both censored" likely | 172 |

Never cut: 5 seeds, 64 worlds per type, any primary arm, the confirmation pair, the sealing order, the independent
review. After registration nothing is cut: a shortfall is a deviation (6.4).

### 4.7 Disk

Kept checkpoints: CAM 8.35 GB (334 MB each: 4 claim checkpoints plus the latest resume state, 5 seeds), fused arms
about 0.9 GB (wm_dreamer and ppo_icm sizes assumed), total about 9.3 GB, against about 9 GB usable above the 15 GB
reserve at D6-102 (RESUME section 6). Prerequisite: archive the Phase 2 run tree's CAM checkpoints to a verified
pre-release first, or another disk ruling. Raw outputs go to a pre-release with a committed manifest (D6-97 ruling).

## 5. Verification and statistics

### 5.1 The D3 rule

* Declaration: **DISC_D3 v3** (lead numbering; D6-103 ruling 4) = v2's heat attribution (E1, D6-102) + the vanish-test
  relabel (FAIL iff CI95 lo(intervened - random) > margin; INCONCLUSIVE when unresolved, never VERIFIED).
  Declared on c6/dx-2 at 5ce3a6437 (not merged at writing). Its sha256: `[[SLOT: v3 sha — WS-DX E2]]`.
* Calibration on Family A v2 (power and FPR, all five types, fresh blocks 7000-7127): `[[SLOT: v3 calibrated power and FPR on A v2 — filled by WS-DX E2]]`.
* A2-thermal reference controller (obs-only reference v2, after the A2-thermal diagnosis dcf79effe): `[[SLOT: A2-thermal reference validation on fresh blocks — filled by WS-DX E2]]`. **Rule:** if the reference is not VERIFIED on a type under v3 on
  fresh blocks, that type's D3 sensitivity is not established and its claims are reported as "instrument not validated
  on this type"; its contrasts stay (they do not depend on the verdict).
* Levels protocol: `levels.protocol_sha256()` = e50c1d5f...053af at c1684d4ab (alpha 0.05, 4,000 resamples, at least 80%
  of seeds and 50% of worlds positive, margin 0.05); DISC_D3 v1 = 4d9d1e05...43021a92c8, v2 = 7d4beac0...283a302d
  (`disc_protocol_sha256`, computed at c1684d4ab). Every verifier output records the declaration and its sha.

### 5.2 Size in this scope

`[[SLOT: size validated in this scope (DISC_D3 v3, Family A v2, W 64, S 5, E 4; least-favourable cells including the frozen-binding FH cells and the vanish V cells) — filled by WS-STAT round 2]]`. Until it lands, no natural-condition claim rests on
the D3 rule in this scope (D6-103 ruling 1: C6-SCI-3 is open for v3, A v2 and W 64). Round 1 (DISC_D3 v1, A v1, W 32):
full rule 0-1.40% at the boundary, worst single component about 2.8%.

### 5.3 Multiplicity

`[[SLOT — WS-STAT round 2: Holm across the declared claim family vs confirmation of the first VERIFIED (type, checkpoint) on a fresh block]]`

**The declared claim family** (D6-103 ruling 3), per learning arm: C_a = 5 types x 4 claim checkpoints = 20 claims,
ordered by checkpoint ascending and then intake, thermal, ignition, mixing, catalysis (STAT_C6SCI3_A2 section 8).
random and frozen: 5 claims each at g0 (known negatives; trip-wire O8). Extension checkpoints are outside every family.

How each candidate rule instantiates here:

| option | rule | consequence for the estimands |
|---|---|---|
| A: Holm | a claim counts iff VERIFIED on F_t and Holm rejects its P_claim (the largest one-sided p over the claim's gating compare() calls; STAT_C6SCI3_A2 section 8) at 0.05 over the arm's 20 claims | T_VER per type = the first Holm-surviving VERIFIED checkpoint; the confirmation pair is then used only if the lead also requires confirmation (D6-103 ruling 3 can be read either way; section 9, item 3) |
| B: confirm first (WS-STAT B7) | the arm's first VERIFIED claim in the declared order is re-verified on the confirmation pair; the arm reports that one discovery iff confirmed, otherwise none | at most one confirmed discovery per arm: T_VER exists for one type only and the others are "not assessed" (section 9, item 2) |
| C: confirm first per type (this draft's default) | for each type, the first VERIFIED checkpoint is re-verified on F'_t / N'_t; no second attempt | T_VER per type as in 1.3. Bound on a false confirmed discovery per arm: at most 5 x 4 x alpha^2 = 0.05 at the nominal alpha 0.05, 0.016 at round 1's worst least-favourable component (2.8%), 0.004 at its worst full-rule size (1.4%) (estimate.py: Bonferroni over the K first-VERIFIED events times an independent confirmation). Not modelled by WS-STAT round 2; its power cost is the square of the per-claim power at a fixed effect |

The lead chooses with WS-STAT round 2's FWER and power numbers. The contrast families of 1.4 are unaffected.

### 5.4 Power at the registered design (PROVISIONAL: Family A v1 / DISC_D3 v1-v2 numbers)

**D3 verdict.** DISCOVERY_PROTOCOL 8.4's model (5 seeds, heterogeneous worlds, E = 4): at W = 64, P(VERIFIED) at 2x / 4x
the margin is 0.92 / 1.00 when the chance rate is about 0.01, and 0.65 / 1.00 at 0.10. Under v2/v3 attribution on A v2,
chance is about 0-0.025 on every type (DISCOVERY_PROTOCOL 8.9: on A2 thermal and ignition random and WAIT-only 0, the
replay at most 0.016; intake random about 0.02, mixing and catalysis about 0.003), so the first row applies. But with
realistic seed heterogeneity (WS-STAT P4, kappa 4, W = 32) an effect of 2x the margin is verified in only 6.8-10.8% of
cases and 4x in 58-63%; W = 64 is not yet measured `[[SLOT: D3 power at W 64, S 5 with seed heterogeneity, cells A4 k 2 and 4 — filled by WS-STAT round 2]]`. The MDE80 on A v1 at W = 32 was 0.15 (3x the margin) for every type; on A2 thermal and ignition
the model gives P(2x margin) = 0.60 and 0.67 at W = 32. A non-verdict is therefore weak evidence of absence, which is
why the frozen-evaluation upper bounds (1.6 item 3) and the contrasts carry the negative statements.

**Primary contrast.** From the Phase 2 held-out per-type gains at 1e6 (16 worlds, 3 seeds, E 4; summary_full.json.gz),
scaled to W = 64, S = 5, as CI95 half-width of delta at one checkpoint (the 4-checkpoint AUC is at least as precise):

| type | CI95 half-width (conservative / optimistic scaling) | MDE80 for FASTER/SLOWER (conservative) | P(NO DIFFERENT) at a true delta of 0 (conservative) |
|---|---|---|---|
| intake, CAM vs PPO / wm_dreamer / ppo_icm | 0.041-0.048 / 0.026-0.031 | 0.058-0.069 | 0.31-0.55 |
| thermal | 0.065-0.121 / 0.042-0.078 | 0.09-0.17 | about 0 |
| ignition | 0.047-0.061 / 0.031-0.040 | 0.07-0.09 | 0-0.33 |
| mixing, catalysis | 0.004-0.011 / 0.003-0.007 | 0.006-0.016 | 1.00 |

The heat-type figures carry A v1's body-heat noise (chance about 0.1 under v1 attribution), which A v2 under v3 removes,
so they are pessimistic. The CAM figures are adapter 5.0's `[[SLOT: cam60 Phase 2 numbers — filled by WS-EXP]]`. Conservative
scaling assumes seed-dominated variance (x sqrt(3/5)); optimistic, world-dominated (x sqrt(16/64)). Reading: on
A2-intake the design resolves a learning-progress difference of about 0.06 and has a moderate chance (0.3-0.55, higher
under the optimistic scaling) of declaring NO DIFFERENT at the 0.05 margin when the arms are truly alike.

**Contrast estimator size.** The bootstrap contrast (1.4) has not been size-validated: `[[SLOT: contrast-estimator size check — filled by WS-STAT (requested; not in round 2's pre-specification)]]`. Proposal: on WS-STAT's round-2 A v2 banks, two
independent M2-model arms with equal truth, S = 5, W = 64, 2,000 subsamples: P(FASTER or SLOWER) <= 5% and, at a true
difference of exactly Delta, P(NO DIFFERENT) <= 5%. About 1 CPU-h.

### 5.5 Statistical settings (fixed)

* D3: `levels.VERIFIER` as merged (4,000 resamples, verifier streams), DISC_D3 v3, S = 5 required for a confirmatory
  verdict (a claim checkpoint where an arm has fewer than 5 seeds is reported, not claimed).
* Contrasts and secondary CIs: `hierarchical_replicates`, 10,000 resamples, streams
  `crucible6/G3-P3-A2-elementary-discovery-v1/{contrast,tau,secondary}/v1/<type>/<pair or arm>`, percentile intervals.
* Holm: `evalx.l1a2.holm`.

## 6. Integrity

### 6.1 Exact experience and compute accounting

Per run, from the harness ledger and `ComputeMeter` (contract v5 section 6): active transitions (the budget unit),
inactive slot-steps, environment ticks, episodes (terminated, truncated), gradient updates, replayed and imagined
transitions in their own counters, training / inference / planning FLOPs with their method, CPU-s, wall clock, peak
RSS, parameter count, prior experience (none) and pretraining (none). Evaluation transitions and ticks are counted
separately, per evaluation record, and never as experience. Identities checked at scoring (REV_PHASE2_PILOT item 2):
active + inactive = agents x ticks per run; evaluation transitions = the sum over evaluation records; PPO replayed =
3 x active. Scoring and minting record their own CPU-s, wall, argv and registry path (C6-PROC-4). Every confirmatory
run declares phase `confirmatory`, `registry_entry` and a clean worktree (`run_identity` refuses otherwise).

### 6.2 Isolation (no evaluator data reaches a learner)

* Learner-side packages (env, learn, learners) have no import route to evalx, discovery or the sealing module,
  including function-local imports (D6-95 ruling; static tests). The Phase 3 driver's training entry point imports
  neither.
* Pool files carry seeds and walk counts only; mechanism records live in an evaluator directory (0700) and only in
  evaluator objects (Phase 2 section 4). Verifier outputs go to an evaluator-private directory (0600); no API returns
  a verdict to a learner.
* No evaluation world exists while any learner trains (3.4). The eval and confirm salts are read only by the mint and
  the verified loader.
* The D3 attribution check runs the observation-equivalence leak test on role twins for every candidate that reaches
  it (`DiscVerifier.oe_test`, object-path arms included); with `full=False` a candidate that already failed an earlier
  check does not need it.
* A fused-path input spy test, matching the object-path one, is added before registration (REV_PHASE2_PILOT
  nice-to-have; build item in section 7).
* Procedural, as in L1-C and L4-T: one root user; the jailed verifier (DISCOVERY_PROTOCOL O2) is not built. The lead
  rules whether that is acceptable for Phase 3 (section 9, item 9).

### 6.3 Frozen evaluation

Every evaluation and verification rollout uses a FRESH learner built from the checkpoint bytes and wrapped in
`FrozenView` (`FrozenEvaluator(mode="frozen_weights")`): episode state only, no weight, optimiser, buffer or long-term
memory change; `knowledge_state()` byte-identical afterwards, else `EvaluationViolation` and the unit is INVALID. CAM
receives the declared reward as its previous-reward input identically in training and evaluation (D6-90 ruling 1).
The verifier re-hashes every checkpoint after verification (INVALID on any change).

### 6.4 Deviations, crashes, resumes and partial runs

* **A deviation** is any departure, after registration, from the entry's design, code trees, protocol sha, arms,
  configurations, environment variables that affect numerics (thread counts, MKL_DYNAMIC), budgets, seeds, salts, sets,
  streams, statistics or the order of operations in 6.7. Lane changes and wall time are not deviations. Each deviation
  is recorded in a DECISION_LOG entry and in the result's `failures` list before scoring when known, and reported. Criteria
  are never edited: changing a criterion needs a new superseding entry (`register_superseding`) with its own salts.
* **Crashes and resumes.** Every run is resumable from its latest checkpoint (Phase 2 section 11 machinery). A resumed
  run keeps the compute of the lost segment, restarts experience from the checkpoint, restarts the environment with
  fresh episodes and writes a `resume` record; this is not a deviation. A run is never restarted from scratch under a
  different seed and a seed is never replaced. Scoring units are resumable from cached tables; multi-unit processes use
  the `jax.clear_caches()` map guard (C6-TEST-2).
* **Partial runs.** A run that cannot reach a checkpoint is right-censored at its last checkpoint. A claim checkpoint at
  which an arm has fewer than 5 seeds yields no confirmatory claim for that arm. A contrast needs all 5 seeds of both
  arms at every claim checkpoint; otherwise it is reported as INCOMPLETE (a deviation) with the available-seed numbers
  descriptive.
* **Stopping.** No early stopping for success or futility and no interim analysis. If the lead stops the experiment, it
  is reported as "stopped: deviation" with what was completed, every claim labelled.

### 6.5 Smoke runs

Smoke runs never carry the registered experiment id: they use `c6-phase3-smoke`, development seeds from a declared
block (A2 dev block 90000-90063, disjoint from every block in 3.2), and the directory
`/workspace/crucible6-runs/p3/smoke/`, which the Observatory excludes from the experiment's views. They never touch the
sealed directory. They are moved below the smoke directory, never deleted (D6-104); the sha256 of anything removed is
committed.

### 6.6 Independent review

An independent, fresh-context review (WS-REV) of the final draft with every slot filled, of the build and of the
registry entry is REQUIRED before the registration is committed `[[SLOT: WS-REV review of this draft — filled by WS-REV]]`. A second
review of the results precedes any Gate 3 statement (RECOVERY_DIRECTIVE section 21; the L4-T precedent).

### 6.7 Order of operations (tamper evidence is git order)

1. Slots filled; WS-REV review; revisions; the lead's DECISION_LOG entry approving registration.
2. Build merged with a full suite (section 7, item 9).
3. Evaluator: `p3_seal.py init-salts` (three salts; receipt with commitments only). World side: training pool built from
   the train salt; familiar and start-moved sets derived; content hashes recorded.
4. **Registration commit** (registry entry with protocol sha, code trees, salt commitments, pool hashes, learner-seed
   re-check), pushed BEFORE the first training run.
5. Training of every arm from a dedicated clean worktree at the registration commit (phase `confirmatory`).
6. After every run has ended: a manifest-only commit of every checkpoint's SHA256SUMS and every run record's final hash,
   pushed BEFORE the mint (D6-89 F2).
7. Evaluator: `p3_seal.py mint` (eval and confirm blocks from the committed salts; refuses while training processes
   live) and `verify` (salt -> commitment; spot-check regeneration); the lead records the minted seed-list commitments
   and pool sha256s in the registry, pushed BEFORE scoring `[[SLOT: minted seed-list commitments and pool sha256s — filled by the lead, from the mint receipt, after training and before scoring]]`.
8. Scoring: frozen evaluation, D3 per claim checkpoint, confirmations per the multiplicity rule, contrasts; results
   appended with `append_results` (criteria fingerprint bound); raw outputs archived to a pre-release.
9. Independent review of the results; DECISION_LOG; ACCEPTANCE_MANIFEST.

## 7. Prerequisites checklist (state at about 13Z, 2026-12-09)

| # | input | owner | state | blocks registration? |
|---|---|---|---|---|
| 1 | cam60's Phase 2 numbers (CAM-baseline adapter 6.0 at 1e5 / 1e6, D3-scored; measured costs) `[[SLOT: cam60 Phase 2 numbers — filled by WS-EXP (PHASE2_PILOT section 5) and WS-REV (cam60 section)]]` | WS-EXP, then WS-REV | training (s2 about 14-15Z, s0/s1 about 17:30Z), scoring queued; WS-REV's cam60 section pending | yes (D6-92 ruling 3; Gate 2) |
| 2 | Phase 2 report fixes required by WS-REV (wm_dreamer and ppo_icm wording, power, FLOPs, labels) | WS-EXP | sent with cam60 (D6-104) | yes (the draft cites the report) |
| 3 | WS-DX E2 (a): A2-thermal diagnosis | WS-DX | committed dcf79effe (c6/dx-2) | - |
| 4 | WS-DX E2 (b): obs-only reference v2 validated on A2-thermal (fresh val 6500-6531) | WS-DX | running | yes (5.1 rule) |
| 5 | WS-DX E2 (c): DISC_D3 v3 declared, merged and adopted (DECISION_LOG); its sha | WS-DX, lead | declared 5ce3a6437, not merged | yes |
| 6 | WS-DX E2 (d): v3 power and FPR on A v2, all five types (blocks 7000-7127); m* | WS-DX | labels and predictions committed; running | yes |
| 7 | WS-STAT round 2: size of v3 on A v2 at W 64 / S 5 (design A), FH and V cells; multiplicity FWER and power (Holm vs confirm-first) | WS-STAT | banks built (60000-63999); evaluation waits for the v3 sha and the equivalence tests | yes |
| 8 | Requested additions to WS-STAT: the per-type confirmation rule (option C) and the contrast estimator's size (5.4) | WS-STAT, lead | not started (not in the round-2 pre-specification) | yes if option C or the contrast is adopted as drafted |
| 9 | Build: Phase 3 driver (train / evaluate / score / contrast / tau), `p3_seal.py` (init-salts, build-train-pool, mint, verify, refusals, tests), protocol module and protocol_sha256, start-moved set builder, initial-weights table cache across checkpoints, fused-path input spy test, scorer manifest with argv and registry path, map guard; merged with a full suite | lead assigns (e.g. WS-EXP round 2) | not started | yes |
| 10 | Lead rulings on the design choices listed in section 9 | lead | open | yes |
| 11 | WS-REV review of this draft `[[SLOT: WS-REV review of this draft — filled by WS-REV]]` | WS-REV | not started | yes |
| 12 | Learner seeds 50-54 re-checked unused | lead, at registration | - | yes |
| 13 | Disk (about 9.3 GB above the reserve) and lanes (at least 14 logical CPUs for about 1-3 days) `[[SLOT: lane allocation and disk plan — filled by the lead]]` | lead | open | yes |
| 14 | CAM-ensdis-1 pilot (for the SEPARATE variant registration, 2.3) | WS-CAMV | running (A2 to 1e6, then scoring) | no (separate entry) |

## 8. The would-be registry entry

Not added to `docs/EXPERIMENT_REGISTRY.json`. Slots are strings so that the entry is syntactically complete; the
registration commit replaces every one. Validation (section 8.1) ran on a temporary copy of the registry outside the
repository.

```json
{
 "id": "G3-P3-A2-elementary-discovery-v1",
 "acceptance": "G3",
 "kind": "learning",
 "track": "A",
 "status": "DRAFT - NOT REGISTERED (docs/PHASE3_PREREG_DRAFT.md, c6/p3-1); slots open",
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
  "objective_scope": "only A2-intake's primary manifestation is rewarded; thermal, ignition, mixing and catalysis are not reward-driven under the intake signal and every result there is labelled objective-limited (D6-101 ruling 1)",
  "hyperparameter_policy": "untuned for all: no arm uses a value selected on any Family A run (CAM base.yaml at 190daabe6; L1_PPO; L1_PPO + ICMHParams(); DreamerHParams() defaults); tuning budget on Family A = 0 configurations for every arm",
  "verifier": "DISC_D3 v3 [[SLOT: v3 sha — WS-DX E2]]; levels protocol e50c1d5fb9f50fb4dc47a212fc0a451da3962b046fb7fcdb9acb0b28a47053af"
 },
 "hypothesis": "No directional hypothesis. Registered question: for each Family A v2 mechanism type, does CAM-baseline (adapter 6.0, as vendored, untuned) make faster, slower or no different learning progress toward reproducing the hidden mechanism on sealed fresh worlds than recurrent PPO, wm_dreamer and ppo_icm, at equal active-transition experience up to 3e6, under the declared intake signal; and when (on a 4-point claim grid) does each arm first make a confirmed D3 discovery (DISC_D3 v3). Headline type: A2-intake.",
 "learner": {
  "arms": {
   "random": "learners.baselines.RandomLearner, uniform over the 22 physical action ids; evaluation only",
   "frozen": "learners.baselines.FrozenLearner(hp=L1_PPO): PPO-RNN at seed s's initialisation; evaluation only",
   "ppo": "learners.ppo_adapter.RecurrentPPO(hp=benchmarks.runner.L1_PPO); 266,951 parameters",
   "cam": "learners.cam_adapter.CamAdapter('CAM-baseline'), adapter 6.0, impl fast, torch threads 2; vendored sl core 190daabe6, configs/sl/base.yaml; 25,521,102 parameters; immutable",
   "wm_dreamer": "make_wm_learner('wm_dreamer', cfg, seed) with learn.wm.dreamer.DreamerHParams() defaults (not PHASE2_HP)",
   "ppo_icm": "make_curiosity_learner('ppo_icm', cfg, seed, L1_PPO), learn.wm.icm.ICMHParams() defaults",
   "wm_dreamer_p2hp (optional, reported, never in a contrast)": "wm_dreamer with PHASE2_HP (selected on Family A v1 A-intake development worlds)"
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
  "evaluation": "post hoc from kept checkpoints only; FrozenEvaluator(mode='frozen_weights'); common random numbers per (block, arm, seed) across checkpoints"
 },
 "arms": {
  "gating": {
   "cam": "the architecture under test",
   "ppo": "competitor (family F1 / F2 contrasts)",
   "wm_dreamer": "competitor (family F1 / F2 contrasts)",
   "ppo_icm": "competitor (family F1 / F2 contrasts)"
  },
  "controls": {
   "random": "chance control; D3 known negative (trip-wire)",
   "frozen": "random-initialisation control; D3 known negative (trip-wire)"
  },
  "reported": {
   "wm_dreamer_p2hp": "optional; tuned on Family A v1; descriptive only",
   "extensions": "PPO and ppo_icm at 1e7; descriptive only"
  }
 },
 "metrics": {
  "caused": "y[a,s,w,k]: per (seed, world) the fraction of the world's 4 episodes x 2 agents in which the agent itself caused the A2-type record's primary manifestation, DISC_D3 v3 attribution (DiscVerifier candidate table)",
  "primary_contrast": "delta[t,X] = A_hat[CAM] - A_hat[X]; A[a,s,w] = sum_k lambda_k (y[a,s,w,k] - y[a,s,w,0]), lambda = (0.1615, 0.3385, 0.3385, 0.1615) (trapezoid on log10 n over 1e5..3e6, normalised)",
  "discovery_readout": "T_VER(a,t): interval (g_{k-1}, g_k] of the first claim checkpoint whose D3 verdict is VERIFIED and confirmed under the multiplicity rule; right-censored at 3e6",
  "key_secondary": "tau[a]: restricted log10 active transitions at which the excess over random reaches m* (log-linear interpolation on the claim grid); rho = L[CAM] - L[X]; NOT ESTIMABLE when both arms are censored",
  "secondary": ["held-out (F_t) intake return curves", "familiar / start-moved / held-out side by side with gaps", "frozen-evaluation CI95 upper bounds of y - y_random and of the gain", "level contrast at 3e6", "compute-normalised curves (CPU-h, FLOPs, wall)", "D1/D2 descriptive", "1e7 extension verdicts descriptive", "per-seed values"]
 },
 "seeds": {
  "learner_seeds": [50, 51, 52, 53, 54],
  "learner_seed_recheck": "at registration, as L4-T G2: run manifests under /workspace/crucible6-runs and the registry",
  "train_world_seeds": {
   "rule": "seed_i = sha256('crucible6/G3-P3-A2-elementary-discovery-v1/train/A2-mixed/train/<train salt>/<i>')[:4] little-endian | 2**31; the first 1,024 admitted",
   "salt_commitment": "[[SLOT: train salt commitment — filled by evaluator init-salts receipt, before the registration commit]]",
   "content_sha256": "[[SLOT: train pool content sha256 — filled by pool build, before the registration commit]]",
   "seed_list_commitment": "[[SLOT: train pool seed-list commitment — filled by pool build, before the registration commit]]"
  },
  "sealed_eval_world_seeds": {
   "rule": "per type t: F_t = the first 64 admitted candidates of sha256('crucible6/G3-P3-A2-elementary-discovery-v1/eval/A2-<t>/val/<eval salt>/<i>')[:4] little-endian | 2**31; N_t likewise with split test-novel; refused on any overlap with the training pool, the confirmation sets, another type's sets or any other sealed set",
   "count": "64 + 64 per type (640 worlds)",
   "sha256_commitment": "[[SLOT: eval salt commitment — filled by evaluator init-salts receipt, before the registration commit]]",
   "minted": "by p3_seal.py mint after every training run has ended and the checkpoint SHA256SUMS commit is pushed",
   "minted_seed_commitments": "[[SLOT: per-set seed-list commitments and pool sha256s — filled by the lead from the mint receipt, before scoring]]"
  },
  "sealed_confirmation_world_seeds": {
   "rule": "as sealed_eval_world_seeds with role 'confirm' and the confirm salt: F'_t and N'_t, 64 + 64 per type",
   "sha256_commitment": "[[SLOT: confirm salt commitment — filled by evaluator init-salts receipt, before the registration commit]]",
   "minted": "with the eval blocks; opened only when the multiplicity rule requires a confirmation",
   "minted_seed_commitments": "[[SLOT: per-set seed-list commitments and pool sha256s — filled by the lead from the mint receipt, before scoring]]"
  },
  "smoke": "c6-phase3-smoke; A2 development block 90000-90063; /workspace/crucible6-runs/p3/smoke/"
 },
 "statistics": {
  "unit": "the (seed, world) cell; worlds are the independent layout unit; seeds are independent runs",
  "bootstrap": "evalx.l1a2.hierarchical_replicates: one world draw shared by the arms compared, seeds per arm; 10,000 resamples; percentile intervals; streams crucible6/G3-P3-A2-elementary-discovery-v1/{contrast,tau,secondary}/v1/<type>/<pair or arm>",
  "decision": {
   "alpha": 0.05,
   "equivalence_margin": 0.05,
   "FASTER": "Holm-adjusted p_two < 0.05 AND CI95 lower bound of delta > 0 AND >= 4 of 5 CAM seeds above A_hat[X]",
   "SLOWER": "Holm-adjusted p_two < 0.05 AND CI95 upper bound of delta < 0 AND >= 4 of 5 X seeds above A_hat[CAM]",
   "NO_DIFFERENT": "Holm-adjusted p_TOST < 0.05 (single test: CI90 inside (-0.05, +0.05)) and neither FASTER nor SLOWER; FASTER or SLOWER with a passing TOST is reported as a resolved difference within the margin",
   "INCONCLUSIVE": "otherwise",
   "NEITHER_LEARNS": "annotation: for both arms, at every claim checkpoint, CI95 upper bound of (y - y_random) on F_t <= 0.05",
   "families": {"F1 headline": "A2-intake x {ppo, wm_dreamer, ppo_icm}: Holm over 3 per test kind", "F2 objective-limited": "{thermal, ignition, mixing, catalysis} x {ppo, wm_dreamer, ppo_icm}: Holm over 12 per test kind"}
  },
  "d3": {
   "rule": "DiscVerifier(..., dproto=DISC_D3_V3), levels.VERIFIER (alpha 0.05, 4,000 resamples, >= 80% of seeds, >= 50% of worlds, margin 0.05), full=False; S = 5 required for a confirmatory verdict",
   "claim_family": "per learning arm: 5 types x 4 claim checkpoints, ordered by checkpoint then intake, thermal, ignition, mixing, catalysis; random and frozen: 5 claims at g0 (known negatives)",
   "multiplicity": "[[SLOT: multiplicity rule — filled by WS-STAT round 2: Holm across the declared claim family vs confirmation of the first VERIFIED (type, checkpoint) on a fresh block]]; draft default: per-type confirmation of the first VERIFIED checkpoint on F'_t / N'_t, no second attempt",
   "size_in_scope": "[[SLOT: size validated in this scope — filled by WS-STAT round 2]]",
   "power": "[[SLOT: v3 calibrated power and FPR on A v2 — filled by WS-DX E2]]; provisional values in docs/PHASE3_PREREG_DRAFT.md section 5.4"
  },
  "trip_wire": "a confirmed VERIFIED verdict for random or frozen on a type suspends every claim for that type (INVALID pending review)",
  "instrument_rule": "a type on which the obs-only reference is not VERIFIED under v3 on fresh blocks is reported as 'instrument not validated on this type' for its D3 claims"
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
  "cpu_hours_expected": "about 428 at the planning rates (CAM 17 CPU-h per 1e6 per seed), about 339 at CAM's packed rate; upper bound about 939 (experiments/discovery/phase3/estimate.py)",
  "wall_clock": "about 25 h on a 14-CPU lane (CAM training about 16.7 h is the critical path); upper about 68 h",
  "disk": "about 9.3 GB of kept checkpoints (CAM 8.35 GB)",
  "lanes": "[[SLOT: lane allocation and disk plan — filled by the lead]]; never CPUs 0-23, 56-79, 48-55, 96-103; taskset outside every wrapper",
  "cut_order_before_registration": ["drop wm_dreamer_p2hp", "ppo_icm extension to 3e6", "drop descriptive D1/D2", "CAM D3 E 4 -> 2 (needs a ruling)", "claim grid K 4 -> 3", "B_common 1e6 (last resort)"]
 },
 "scope_if_answered": "Gate 3 for CAM-baseline (adapter 6.0, untuned) against recurrent PPO, wm_dreamer and ppo_icm (untuned) on Family A v2 under the intake signal, up to 3e6 active transitions, Track A; confirmatory on A2-intake, objective-limited on the other four types",
 "does_not_establish": [
  "compute or wall-clock efficiency as a gating result (reported beside the transition axis)",
  "superiority or equivalence at budgets above 3e6, for tuned configurations, other signals, curricula or other families",
  "mechanism understanding (D1/D2 are descriptive)",
  "the contribution of any CAM component (no ablation is registered)",
  "anything about CAM-improved variants (separate registration)",
  "discovery ability on thermal, ignition, mixing or catalysis for reward-only learners"
 ],
 "provenance": {
  "runs": "crucible6.run_record v2, hash-chained; identity with experiment_id, phase confirmatory, registry_entry, source_commit, worktree_dirty false, learner_version (CAM adapter label, version, impl, threads, module sha256)",
  "checkpoints": "SHA256SUMS of every kept checkpoint and the final run-record hash committed and pushed before the mint",
  "scoring": "manifest with protocol and registry-entry hashes, argv, registry path, code state, sealed-set facts (commitments, pool hashes, permissions, spot checks), versions, hardware; SHA256SUMS last"
 },
 "sealing": {
  "salts": "three secrets.token_hex(32) salts (train, eval, confirm) generated once by p3_seal.py init-salts before the registration commit, stored only in the sealed directory (0700 / 0600), never in an environment variable, never printed; commitments sha256('crucible6/G3-P3-A2-elementary-discovery-v1/salt-commitment/<role>/' + salt) in this entry",
  "mint": "after every training run has ended and the checkpoint SHA256SUMS commit is pushed; refuses while any Phase 3 training process lives or a salt-like variable is set; cache_dir None; refuses on any overlap",
  "learner_side": "the training launcher refuses while a salt-like variable is set or any Phase 3 evaluation pool file exists; learner-side packages have no import route to the sealing module (static test)",
  "isolation": "procedural: all processes run as root on this host; tamper evidence is git order"
 },
 "procedure": "docs/PHASE3_PREREG_DRAFT.md section 6.7, steps 3-9, from a dedicated clean worktree at the registration commit, every process under taskset in the allocated lanes",
 "registered_at": null,
 "registration": "[[SLOT: registration record (lead checks, decision id) — filled by the lead]]"
}
```

### 8.1 Validation (scratch copy, not committed)

The JSON block above was extracted from this file by a scratch script, appended to a copy of
`docs/EXPERIMENT_REGISTRY.json` in the session's scratch directory (outside the repository), and checked with the
repository's own validator. Nothing from the check was added to the repository. Under `taskset -c 34-35,90-91`:

* `evalx.registry.entry_kind` = learning; `validate_entry` = [] (no problems); `validate_registry` on the 5-entry
  temporary registry: ok, no duplicates, no missing superseded ids, no entry with problems.
* `criteria_fingerprint` of the entry as printed above: eba52c2af9813fd1e58a48fcdebdd17c524f25954ae2b647f0f3360eef97380e
  (it changes when any slot is filled, as it should).
* A copy of `tests/test_evalx_registry.py` with `REG` pointed at the temporary registry: 5 passed, 1 skipped (the
  proposals test, pointed at no file). The unmodified module on the repository's registry: 6 passed.
* Negative checks on the same entry: removing `seeds.learner_seeds`, `seeds.sealed_eval_world_seeds` or
  `seeds.train_world_seeds`, emptying the sealed `sha256_commitment`, or removing `statistics.decision` each produces
  the validator's expected problem.

The entry carries 17 slot strings. They satisfy the validator's non-empty checks only as placeholders: the registration
commit must replace every one, and the lead's registration check should refuse any entry that still contains
`[[SLOT`.

## 9. Rulings found contradictory or unworkable, and design choices for the lead

1. **Per-seed time to discovery vs the D3 rule.** DISCOVERY_PROTOCOL section 9 defines time to first verified D3 per
   learner seed (Kaplan-Meier over seeds), but a D3 verdict needs at least 2 seeds (5 in Phase 3) and is an arm-level
   statement. A per-seed KM of D3 times is therefore not computable. This draft defines T_VER per arm and type
   (interval-censored) and puts the between-arm comparison on a continuous estimand (1.4).
2. **WS-STAT's confirm-first rule vs per-type time to discovery.** STAT_C6SCI3_A2 section 8's "Confirm" rule confirms
   the first VERIFIED claim of a learner's whole family and reports at most one discovery per learner, so per-type T_VER
   (the requested estimand) exists for one type only. Option C (per-type confirmation) fixes this but is not in WS-STAT
   round 2's pre-specification; its FWER bound (5 x 4 x alpha^2) is analytic only.
3. **D6-103 ruling 3 is ambiguous.** It says "any discovery claim is confirmed by a fresh independent block" and also
   that the rule's form waits between Holm and confirmation. Under Holm, is confirmation also required? The draft mints
   the confirmation pair in every case; the lead decides whether option A also confirms.
4. **D6-101 ruling 1 vs Gate 3's per-type question for CAM-baseline.** Comparisons on thermal, ignition, mixing and
   catalysis are interpretable only for learners with a declared drive; CAM-baseline has none, so Gate 3 can be
   answered confirmatorily for CAM-baseline on A2-intake only. The draft makes intake the headline family F1 and labels
   the rest. A full per-type answer needs CAM-ensdis-1's separate registration.
5. **Hyperparameter symmetry vs CAM immutability.** An equal tuning budget is impossible without a CAM variant (D6-90
   ruling 3), so the draft chooses "untuned for all". Consequence: wm_dreamer runs its defaults, which did not learn
   A-intake in development (one seed), so the model-based competitor is weaker than in Phase 2. The alternative
   (keep PHASE2_HP, disclose the asymmetry) is what the review objected to. The lead chooses.
6. **D6-103 minimum "> 1 CAM episode per world" vs WS-STAT round 2's validated E in {1, 4}.** E = 2 or 3 would lie
   between validated cells. The draft uses E = 4 for every arm (cost about 37 CPU-h more than E = 2).
7. **Sealed seeds, public region partition.** The test-novel region partition uses the public development salt id. The
   draft seals seeds only (3.1). A sealed partition would need a generator change and an A v2 recalibration.
8. **Training-pool size 1,024 vs Phase 2's 200.** Chosen against memorisation (H2); it moves Phase 3 further from both
   pilots (WS-CAMV also uses 200). The lead may prefer 200 for comparability.
9. **Jailed verifier (DISCOVERY_PROTOCOL O2)** is "an open item before confirmatory claims that need it". L1-C and L4-T
   used procedural isolation; the lead should rule explicitly for Phase 3.
10. **L4-T's learner-side refusal on the sealed directory's existence** is incompatible with salts committed before any
    run (3.4). The draft replaces it with refusal on evaluation-pool files and salt-like variables plus the static
    import test.
11. **In-process evaluation (Phase 2) vs sealed held-out worlds** that do not exist during training: all evaluation
    becomes post hoc, which needs every claim checkpoint kept (CAM about 8.35 GB) against about 9 GB usable disk.
12. **The contrast bootstrap is not size-validated** (5.4); S = 5 bootstraps see about 4/5 of the seed variance. A
    WS-STAT check is requested.
13. **Learner seeds 50-54** are a choice; the re-check at registration may move them.

## 10. Slot index

| slot | filled by | section |
|---|---|---|
| cam60 Phase 2 numbers (and measured costs) | WS-EXP (PHASE2_PILOT section 5), WS-REV (cam60 section) | 4.4, 5.4, 7 |
| v3 sha | WS-DX E2 (merged and adopted in DECISION_LOG) | 0, 5.1, 8 |
| v3 calibrated power and FPR on A v2 | WS-DX E2 | 5.1, 8 |
| A2-thermal reference validation | WS-DX E2 | 5.1 |
| m* (MDE80 at this design) | WS-DX E2 / WS-STAT round 2 | 1.5 |
| size validated in this scope | WS-STAT round 2 | 5.2, 8 |
| multiplicity rule | WS-STAT round 2, then the lead | 5.3, 8 |
| D3 power with seed heterogeneity at W 64 | WS-STAT round 2 | 5.4 |
| contrast-estimator size check | WS-STAT (requested) | 5.4 |
| CAM-improved variant registration(s) | the lead, after WS-CAMV and cam60 | 2.3 |
| protocol_sha256 | Phase 3 build | 4.1, 8 |
| training_code_trees, proposal_commit, approval, registration | the lead | 8 |
| salt commitments (train, eval, confirm) | evaluator init-salts receipt | 3.2, 8 |
| train pool content sha256 and seed-list commitment | pool build | 3.3, 8 |
| minted seed-list commitments and pool sha256s | the lead, from the mint receipt | 6.7, 8 |
| WS-REV review of this draft | WS-REV | 6.6, 7 |
| lane allocation and disk plan | the lead | 4.5, 7, 8 |
