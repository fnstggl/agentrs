# ADV-CAM on VMWM (SYN-MECH): implementability, CAM-scale cost, CAM integration path, deployment failure modes

Reviewer: ADV-CAM (Round 4, session 2; CPU 97, 1 thread). I wrote no design and no Round-1 proposal.
Design under review: `reviews/R3/SYN-MECH/DESIGN.md` (sha256 `59616ed5…ae321`, committed in 2c741a9da), mainly §1.1,
§1.9-§1.12, §3, §5.9-§5.10, §7. CAM Live was read only as source at c8db8c48a (`git show`, scratchpad copies). Nothing
live was touched. Evidence tags as in README rule 5. "Check" = a script in `reviews/R4/checks/`; every number from a
check is [EMP-ours: ADV-CAM], synthetic, single reviewer, not yet independently rerun.

## 1. Restatement (what VMWM claims and stakes itself on, as it bears on CAM)

- VMWM accumulates per-variable mechanism versions (weighted NIG templates over role-bound features), routes them
  online with a sticky per-variable filter (no windows, no task ids), and spawns new versions only when a fresh model
  beats a widened null (known versions × reliability grid, re-estimated variance, drift tracker, contamination). Sleep
  phases merge, split, grow features and self-calibrate the spawn threshold. Planning uses particle CEM with a risk
  penalty, an identification bonus and action dithering (§1.4-§1.10).
- Assumptions it names: S1 the variables are given; S2 piecewise-stationary versions + drift / reliability episodes;
  S3 bounded in-degree over a screened pool; S4 sequential ignorability of the agent's own actions; S5 positivity;
  S6 approximate well-specification (§1.1). It calls S1 "the main CAM risk" (§1.1, §7.6).
- CAM path (§7): C0 measure whether CAM's typed fields show sparse in-degree and recurring versions, else fall back to
  Stage B; C1 VMWM behind a prediction interface on REHAB-A's research world, learning from observed transitions, not
  bootstrapped targets; C2 a `mech` agent scoring the 6 proposals by particle rollouts, compared with REHAB-A's seven
  conditions + `mech_reset`; C3 persistence and lineage; item 10: `mech` ≥ `cam_live` + 0.25 and ≥ `parametric` + 0.15
  normalised return, `mech_reset` loses ≥ 0.20, restart bitwise, revisited families within 0.03 (informative regime,
  40 episodes per family, 5 sealed seeds); no advantage predicted in the sparse regime.

## 2. Pre-registration audit

- **No frozen hash was given.** The predictions live inside DESIGN.md, which was committed once (2c741a9da, 23:23 UTC),
  after the CD-SUITE check had run (`checks/cd_suite.json` 23:17). That §5 was written before the check is therefore
  the authors' statement, not verifiable from the repository. I record the current hash above as the reference for
  Round 5.
- **Post-hoc amendments, all disclosed:** §1.4 step 3 threshold changed from 5 nats to τ_new + log R_eff (A1); young
  versions get lag-free retractable commits (A2); the sleep-phase merge becomes required (A3); CD-SUITE becomes
  experiment 1 (A4). P-CD-5 stays refuted as recorded. This is good practice.
- **CAM predictions (§7.5) are weak as tests:**
  1. *Not decidable at the stated power.* REHAB-A's A2 (5 seeds, same environment) gives 95 % half-widths of ±0.29 to
     ±0.82 on normalised return per condition and ±0.14 to ±0.72 on paired differences (paired sd ≈ 0.31) [EMP-ours: REHAB-A,
     `cam_rehab/A/RESULTS.md` §2]. "≥ `parametric` + 0.15" with 5 seeds will almost surely be inconclusive.
  2. *Confounded by authority.* `cam_live` acts under the betting gate, which in A2 withheld +0.55 [0.29, 0.81] of
     its own learned improvement; `mech` acts at full authority (§7.3 does not route its scores through LCL's tilt).
     "`mech` ≥ `cam_live` + 0.25" would be met by authority alone.
  3. *Missing the decisive comparator.* kNN retrieval matched the parametric learner in A2 (−0.06 [−0.45, 0.33]);
     §7.5 does not compare `mech` with `retrieval`, REX-CAM or a history-conditioned MLP at matched bytes.
  4. *The world is VMWM's own model class.* REHAB-A's environment is `clr.worlds.WorldFamily` with 4 typed state
     variables, 2-d actions, sparse parents and a typed mechanism library [CODE
     cam_rehab/common/camrehab/envs.py:23-26, 59]; normalised return 1 is a true-model planner. S1-S3 hold there by
     construction, so success there says little about CAM.
  5. *Unfalsifiable rules.* C0's "if CAM's effect data are not factorable into typed fields with in-degree ≤ 3" has no
     statistic, data source or threshold, and on REHAB-A's world it is true by construction. "No advantage in the
     sparse regime" is satisfied by every learner, since success is impossible there (`envs.py:80-87`).

## 3. Objections (strongest first), with counterexamples

### O1. CAM's data violate S1, S4 and the likelihood family; the proposed C0/C1 test bed cannot show it

What CAM actually records [CODE `cam_live/src/cam_live/` at c8db8c48a]:
- Typed fields exist only as `Quantity(name, value, unit, kind)` with a *free-form dotted metric key*
  (`contracts.py:197-204`), attached to observations produced by specific tool calls: `action.ok/seconds/money`,
  `detail.*`, `tools.available` (`agent.py:362-405`); `discord.members.approximate`, `…presence…`, `…channels.count`,
  `…channel.messages`, `…invites.uses`, `…events.interested`, `…identity.*` (`harness/discord.py:1235-1330`).
- Their kinds are mostly COUNT and BINARY, plus TIME_TO_EVENT (right-censored) and CATEGORICAL (`contracts.py:98-104`).
  VMWM's templates are Gaussian-conjugate (§1.3).
- A variable is observed only when the agent calls the tool that reads it (event-driven, irregular, partially
  observed). VMWM's step is "observe every variable's transition s_t → s_{t+1}".
- Actions are text tool calls (`ActionSpec`) embedded as e_a ∈ R^768. VMWM needs low-dimensional typed action roles.
- Tool observations default to `Trust.UNTRUSTED` (`contracts.py:207-212, 241-249`). Only `VerifiedOutcome` and
  verifier-measured `OutcomeObservation` are signed (`contracts.py:390-400, 498-511`). §7.2's "each update is an
  observed transition, independent of bootstrapped value targets" is true, but those transitions are neither verified
  outcomes nor bootstrapped targets: they are a third, untrusted class that Part 6 item 2 requires to be separated.
- S4 fails in CAM: ~70 % of executed actions come from the frozen LLM reading a prompt (own records, carried notes,
  page text, mean 28 k tokens) that carries outcome-relevant information absent from any typed variable (AUDIT-1
  summary item 1, §3). The policy is then confounded with hidden state, and G7(a) does not apply. G7(b)'s bound is
  not controlled, because the LLM policy is a sharp function of that hidden text.
- REHAB-A's world hands VMWM what CAM does not have: 4 typed real-valued variables, 2-d actions, and the public
  family label in `begin_episode` (`envs.py:115`). If `mech` uses that label, the routing problem that is VMWM's thesis
  (§0) is not exercised; if it ignores it, that must be pre-registered. The goal arrives as a typed vector
  (variable j, threshold, direction; `envs.py:88-89`) that `mech` can turn into a reward function, while CAM's learned
  values must learn it from verified outcomes.

**A CAM-native alternative exists in the pinned source.** `diagnostics/world.py` (`LabWorld`, master-owned, labelled
diagnostic) emits CAM-contract observations with typed count quantities (`lab.adopters.new/total`, `lab.probe.*`,
`lab.budget.remaining`), exponential outcome delays of 1 h to 3 days (`world.py:49, 100`), a delayed dependency
(`lab.unlock`, `:14, 122`), a noisy TV (`lab.noise`, `:15, 172-174`), an optional mechanism change (`change_at_s`,
`:60, 119`) and a signing verifier (`:325-371`). C0 and C1 should run there, through CAM's own contracts, in
addition to REHAB-A's world.

### O2. Rare-event and silent streams (CAM's live regime) break the change core's timing; its lifecycle is too slow for CAM's data rate

Check `ADV-CAM_on_VMWM_rare_counts.py` runs SYN-MECH's own change-core prototype (`VMWMCore`, imported read-only,
constants unchanged) on one count variable with exogenous actions A/B, F = 2, 3,000 steps, seeds 0-4:

| stream | versions | spawns / switches | drift episodes | A-effect estimate (truth) | steps to half the effect after onset: VMWM / cum. LS / RLS 0.98 |
|---|---|---|---|---|---|
| rare counts, stationary (p_A = 0.05) | 1 in 5/5 | 0 / 0 | 0 | 0.0097-0.0123 (0.0115) | — |
| Gaussian control, same moments | 1 in 5/5 | 0 / 0 | 0 | 0.0097-0.0128 | — |
| 2,000 silent steps (y ≡ 0), then p_A = 0.10 | 1, 3, 1, 1, 1 | seed 1: 2 / 62 | **1 in 5/5, entered at t = 434 while y ≡ 0** | 0.0060-0.0160 (0.0229) | **540, never, 614, 554, 777** / never in 1,000 / 15-178 |
| same, Gaussian noise after onset | 1-2 | ≤ 1 / up to 90 | 1-3 | 0.0007-0.0306 | 163-370 / never / 18-95 |

[EMP-ours: ADV-CAM]. Reading:
- **What survives.** On stationary zero-inflated counts the widened null is quiet (5/5 seeds: 1 version, no switch, no
  drift) and the effect estimate is unbiased. The success steps are committed at weight ≈ 1. Rare events alone do not
  cause false spawns.
- **What fails.**
  - A stretch of exact zeros, which is CAM's live regime (0 verified positives in 717 batches, AUDIT-1), starts a
    false drift episode in 5/5 seeds. The forgetting tracker's own variance collapses faster than the stationary
    template's, so it wins on exact zeros. Commits are then suspended for ~1,600 steps.
  - When an action starts working, VMWM needs 540-777 steps to reach half the true effect (one seed never does,
    with 3 versions and 62 switches). A forgetting RLS needs 15-178 steps. At 218 decisions per live run (AUDIT-1
    run 22), that is 2.5-3.6 runs before the planner would prefer the action that now works.
  - Cumulative least squares (REHAB-B's forgetting-1.0 head) never gets there within 1,000 steps. Stage B's
    "forgetting 1.0 only in stationary compatible regimes" matters here too.
- The prototype has no sleep phase, A2 or templates (SYN-MECH §5.9). The designed repair for averaging regimes is the
  sleep-phase split, which runs every T_sleep = 500 committed transitions.

**Lifecycle at CAM's data rate** (DESIGN constants; check `ADV-CAM_on_VMWM_cost.py`, `lifecycle`): with probability
p_obs that a variable is observed in a decision, compiling a template needs 200/p_obs commits (0.9 runs at p_obs = 1,
9.2 runs at 0.1). The first sleep phase needs 500/p_obs decisions (2.3-23 runs). Sealing needs a mature template
idle for 2,000 steps. A3 makes the sleep-phase merge *required* against duplicates, yet at CAM rates it runs a
handful of times per lineage. P-CD-5's detection delay of 6-8 observations becomes 60-80 decisions at p_obs = 0.1.
[THM-ours arithmetic; p_obs is [HYP]].

### O3. The CAM path does not pass through REHAB-B's operator and gives VMWM action authority it has not earned

- **Writes.** §7 never mentions REHAB-B's `LearningOperator`. VMWM writes, at every step or every sleep phase:
  template statistics (commits, retractions, flushes on spawn), filter and hazard state, candidates, the population
  prior, its own spawn threshold (self-calibration), feature admissions, merges and splits, archive entries, seals,
  and the evidence log. None is declared as a pathway with a write set and validators. §1.12 exempts the routing
  state from integrity on purpose. Under Part 6 item 3 each of these must be a declared pathway, or REHAB-B's bypass
  detector (sha256 of every registered entry, `cam_rehab/B/README.md` §1) will flag them.
  - Self-calibration of τ_new is the learner writing the gate on its own plasticity. It needs a validator, e.g.
    monotone or bounded, and logged.
  - Sleep is a multi-object transaction. Rollback means a full library snapshot, or an evidence-log truncation
    point.
- **Authority.** Three VMWM mechanisms change *executed actions*:
  - dithering (ζ = 0.1 of actions perturbed, §1.9);
  - the identification bonus (§1.10);
  - the `mech` scorer acting at full authority (§7.3).

  In CAM, learned values act only through LCL's tilt with α from betting tests, and exploration only through the
  bounded `probe_rate` / `explore_rate` channels with exact logged propensities (`predict/lcl.py:35-46, 103-104`; "evidence
  earned by experiments never confers ordinary authority"). Dithering and the identification bonus must therefore
  be requests to CAM's experiment channel, not actions of their own. Those channels also give VMWM what S4 lacks: the
  logged propensity μ(a) and the prior-independent `q_div` component (`lcl.py:48-56`) allow importance-weighted
  interventional statistics for the do-only template copy VMWM already keeps.
- §7.6 does say "never by raising alpha" for live CAM; the research conditions must say the same (a `mech_gated` arm).

### O4. Compute and memory: feasible only with typed fields and a frozen low-dimensional action code

Check `ADV-CAM_on_VMWM_cost.py` (measured primitives, F = 37…801, nP = 21; per observed transition, all variables;
state by DESIGN §3's own formula without the log) [EMP-ours: ADV-CAM for times; THM-ours arithmetic for bytes]:

| mapping of CAM data onto VMWM ([HYP]) | J | F | ms per transition (young / compiled) | persistent state (young / compiled) |
|---|---|---|---|---|
| REHAB-A world (what REHAB-C would run) | 4 | 37 | 3.5 / 1.8 | 1.2 / 0.3 MB |
| CAM typed quantities, action as frozen 16-d code | 30 | 51 | 38 / 19 | 17 / 4 MB |
| CAM typed quantities, raw 768-d action embedding | 30 | 801 | 203,790 / 75,988 | 3.9 / 0.9 GB |
| CAM latent φ_v coordinates as variables | 128 | 51 | 160 / 82 | 74 / 19 MB |
| CAM latent b coordinates, 768-d action | 768 | 801 | 5.2·10^6 / 1.9·10^6 | 99 / 22 GB |

- Typed fields with a frozen ≤ 16-d action code are cheap next to an LLM decision.
- Raw action embeddings or latent coordinates are infeasible. Latent coordinates are also implausible under S1-S3:
  a learned latent is a dense mixture of the typed causes.
- The CD-SUITE prototype's drift trackers solve an F×F system per parent set per step (0.82 s at F = 801 versus 9 ms
  for the O(F²) information form). Phase 5 must implement the design's O(F²) form.
- The design does not specify the action code. It must be a frozen, hashed projection (REHAB-B `FeatureSnapshot`
  semantics). Otherwise every template's statistics live over a drifting basis, which is AUDIT-1 finding 6 again.

### Further deployment failure modes (not executed)

- **Delayed and out-of-order outcomes.** CAM's outcomes arrive at `horizon_s` and through the verifier, hours to days
  later. VMWM's fixed-lag commit (W = 20) and forward filter assume observations arrive in time order. Censored
  TIME_TO_EVENT outcomes are outside the likelihood. Out-of-order commits and retractions must be specified.
- **Mixed batches.** Per-example routing is batch-invariant by construction (§4). This holds.
- **Restarts.** The filter, pending buffer and log are persisted (P-B11-1). This is compatible with REHAB-B's
  `save_full` if every VMWM object is registered. Not specified.

## 4. Guarantees that survive at CAM scope

- **G1** (template = batch weighted NIG, tolerance): holds for typed real-valued fields given the learned assignment.
  For COUNT/BINARY kinds it is exact for the Gaussian surrogate only.
- **G2** (sealed invariance, bit under a pinned environment): by construction. At CAM data rates a template reaches
  "mature and idle 2,000 steps" after many runs, so G2 covers little of what CAM learns early.
- **G3/G3b** (routing-conditional bounds): hold as stated. In CAM the routing error is dominated by S1/S4 violations,
  which G3b's TV term absorbs without bounding.
- **G4/G5/G9**: hold for spawns. The false *drift* entry under silence (O2) is a separate e-test that G4 does not
  cover.
- **G7(a)** does not apply under CAM's LLM policy unless the logged propensities are used (O3).
- **G8** needs the factorisation.
- No retention guarantee reaches CAM's decision level. Stage F's question (do learned parameters change verified
  returns?) is untested.

## 5. Minimal decisive experiment (Round 5, CAM lens)

**Separate VMWM from REX-CAM and from MLP + replay at matched total persistent bytes, where S1 is not given.**
- **Environments.**
  - (a) CAM's own `LabWorld` through CAM contracts: typed count quantities, hours-to-days delays, noisy TV,
    `change_at_s` > 0.
  - (b) REHAB-A's world with the family label withheld from all learners.
- **Arms**, matched decisions and bytes:
  - `mech` (full authority, diagnostic);
  - `mech_gated` (VMWM's U through LCL's tilt with betting-test α);
  - REX-CAM;
  - MLP + replay with the last-4-transition history (B-MLP-H);
  - kNN retrieval;
  - `mech_reset`;
  - `cam_live`.
- **Metrics.**
  - held-out verified success and normalised return;
  - decisions to recover after `change_at_s`;
  - versions and switches per 10^3 decisions in silent phases;
  - number of decisions whose executed action changed because of VMWM (`mech_gated`).
- **Pre-registered criteria**, ≥ 20 sealed seeds; A2's paired sd ≈ 0.31 implies n ≈ 20 for a ±0.15 half-width.
  - Success: `mech` − max(REX-CAM, B-MLP-H, retrieval) ≥ +0.15 with a paired 95 % CI > 0 on (a) and (b); `mech_reset`
    loses ≥ 0.20; post-change recovery ≤ 2× forgetting RLS; ≤ 1 false version per 10^3 silent decisions.
  - Refuted: the paired CI includes 0 on both environments, or B-MLP-H is within 1.5× of VMWM's median NMSE (SYN-MECH
    kill criterion 2).

## 6. Verdict

**Do not take the CAM path as written (§7). Proceed with named changes.**

The benchmark-family prototype (§6) is reasonable and its compute is fine at the sizes it names. The CAM path tests
VMWM where its assumptions hold by construction and omits the comparisons that matter.

Required before any CAM experiment:
1. C0 as a pre-registered statistic (parent-set posterior concentration, in-degree, version recurrence) on LabWorld
   and REHAB-A's world without family labels.
2. Every VMWM write path declared in REHAB-B's operator. τ self-calibration gets a validator.
3. Dithering and identification routed through CAM's probe/experiment channels with logged propensities. A
   `mech_gated` arm.
4. A frozen ≤ 16-d action code, hashed.
5. Count/binary likelihoods, or at least a variance floor, for the change core. This is the fix for the false drift
   under silence. Out-of-order and delayed commits specified.
6. `retrieval`, REX-CAM and B-MLP-H as comparators. ≥ 20 seeds, or a dev-seed power analysis.

Worth implementing first: the change core with these fixes on LabWorld (C0 + O2 in one cheap run), then `mech_gated`
on REHAB-A's world.

REHAB-C (`cam_rehab/C`, running at the time of writing) plans a "VMWM C0 gate" and item-10 arms (its PROGRESS.md
Next 1-2). Items 1, 3 and 6 above should reach it before it registers its manifests.
