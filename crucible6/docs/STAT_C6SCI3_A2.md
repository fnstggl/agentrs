# C6-SCI-3 round 2: empirical size of DISC_D3 v3 on Family A v2 (WS-STAT)

Status: **PRE-SPECIFICATION**, committed before any Family A v2 bank is built. DEVELOPMENT data only.
Author: WS-STAT, independent of WS-DX.
Governing text:
* the lead's round-2 brief, 2026-12-09;
* DECISION_LOG D6-100 (Family A v2 calibrated), D6-101 (A v2 for Phase 3; heat attribution E1) and D6-102 (DISC_D3 v2
  merged);
* docs/STAT_C6SCI3.md (round 1).

**Round 1 is fixed while WS-REV reviews c6/stat-1 at 3b7459679.** Nothing in docs/STAT_C6SCI3.md or in the existing
`crucible6.statval` behaviour changes. Round-2 code lives in new modules (`statval/a2_*`). The round-1 tests must keep
passing unchanged.

**Naming (lead, round-2 brief).**
* The declaration validated in round 1 (sha256 4d9d1e05, whose own string reads "disc-d3/v2 (R1)") is **DISC_D3 v1**
  in the DECISION_LOG numbering. Round 1's scope is therefore "DISC_D3 v1, Family A v1". An erratum to the round-1
  document can follow the review.
* `disc_verifier.DISC_D3_V2` is **v2**: E1 heat attribution, D6-102.
* **v3** = v2 + the round-1 proposal 3. The learner-level vanish test FAILs only when CI95 lo(intervened - random) >
  margin; otherwise it is INCONCLUSIVE when it does not PASS. Phase 3 cites v3.

## 1. What is tested

* **The rule.** DISC_D3 **v3**, exactly as WS-DX declares and the lead merges it: sha256
  0c94adfdb7b40c145bb141c3015f7a49f3214b3761111a082755218027f934df (R10).
  * Its sha256 is recorded here when the lead sends it. The harness then asserts it at start-up.
  * Everything is imported, never re-implemented: `verifier.compare`, `disc_verifier.vanish_test` (v3 rule),
    `hierarchical_replicates`, `holm`, `_intervention_summary`, the stateful v2 heat-attribution detector, and the
    controllers' numpy attribution twin.
* **Routing.** As in round 1, a new assembly path mirrors `DiscVerifier(dproto=DISC_D3_V3).verify`. A test requires
  equality on real A v2 world sets:
  * the same verdict;
  * every check status;
  * every p-value and CI bound;
  * a VERIFIED path and a vanish-INCONCLUSIVE path both exercised.
* **No evaluation runs before the v3 declaration is merged.**
* **Code base of the bank.** The bank is built with the v2 attribution code (c6/dx-2 f867fe9a9; its discovery sources
  equal b2ca59db4). At evaluation, the harness compares the sha256 of `disc_metric.py`, `rollout.py` and
  `gen/disc/*.py` between that code and v3's merge commit.
  * If any differs, the affected bank parts are rebuilt, or the difference is shown not to touch attribution, the
    rollout or the A v2 generator (diff recorded), before evaluation.
  * v3 must not change the attribution. If it does, it is not v3 as briefed, and I stop and report.
* **Not tested:** D1 / D2, the N19.6 tester natural mode, families other than A v2, W other than 32 and 64.

## 2. Hypotheses

As in round 1 (sections 2 and 7 of STAT_C6SCI3.md), on Family A v2 under DISC_D3 v3.

* **H0_rep** (reproducibility): min over controls of (mu_cand - mu_c) <= m = 0.05.
  * Size at the boundary is P(VERIFIED | min_c delta_c = m).
  * The null cell is k = 0.
  * Each control is also tested at its own least-favourable configuration (LFC).
* **H0_vanish** (the learner-level ablation): mu_ablated - mu_random >= m, i.e. an effect above chance survives
  do(trigger actions := WAIT). The rule must not PASS that check.
  * v3 changes only FAIL vs INCONCLUSIVE, not PASS, so this size is the same quantity under v2 and v3. It is measured
    under v3, by import.
* **Family-level** (section 8): with a declared claim family of (type, checkpoint) pairs, the probability that a
  learner with no effect beyond the boundary anywhere is reported as having discovered something.

## 3. Changes from round 1, with reasons (all fixed before any A v2 bank)

| # | change | reason |
|---|---|---|
| B1 | Design points: **A** = W 64, S 5, E in {4, 1} (Phase 3 minimums, lead's adoption of proposal 4); **C** = W 32, S 3, E 4 (comparability with round 1's P5) | Phase 3 scope |
| B2 | Family A v2 (A2-*) under the v2 / v3 heat attribution; banks in block 60000-63999 only | brief; WS-DX keeps E2 outside that range |
| B3 | M3 on natural A v2 worlds is declared unreachable (section 11 reports the natural banks' WAIT and random rates as the check). Thermal and ignition: under v2 a heat-type firing is credited only at a cell the agent heated by APPLY_HEAT, so a passive policy is credited 0 by construction (WS-DX E1: passive sitter 0.00). Intake needs the agent's own REACT. Natural mixing and catalysis worlds have no self-firing deposits. | brief: "say if it can't be reached" |
| B4 | The vanish test's own size is measured on WS-DX's `passive_set` adversarial worlds for **mixing and catalysis**, where proximity attribution keeps a passive path. Thermal and ignition passive worlds are unreachable by construction under v2 (B3) and are not built. | round-1 proposal 3; brief |
| B5 | Subsamples per cell: 1,000 at k = 1 and in the LFC, stress and half-bank cells; 500 at k = 0; 300 for power (1,000 for the multiplicity pools). Every check computed for i < 250, the verdict-preserving short cut after. An UNRESOLVED primary cell is extended once to 4,000. | Budget (about 10 CPU-h for the round). Round 1's largest rates (<= 3.25% at n 2,000) are decided at n 1,000 by the same CP rule; the extension rule covers the rest. |
| B6 | Thermal candidate-model sources (obs_only and its replay patterns, ablation, knockout, novel, nuisance) are built only after WS-DX's E2 lands and the lead says so. Thermal control tables (random, WAIT, lab) are built now. | WS-DX may change the obs-only reference on A2-thermal |
| B7 | Multiplicity: the family-wise error under two rules (Holm across the family; confirmation of the first VERIFIED on an independent block), with its power cost | brief; round-1 proposal 2 |
| B9 | (pre-run amendment, during the bank build, before any thermal or ignition bank part or any evaluation) The thermal and ignition banks hold **256** worlds per split (block 60000-60255), not 512. The other types keep 512. The half-bank cells then hold 128 worlds per half. | A v2 heat-type generation was measured at about 8 CPU-s per world (16.3 CPU-s for 2 A2-thermal worlds; 5 and 15 tries of privileged window probes). So 512 + 512 worlds would cost about 2.3 CPU-h per type for generation alone and break the round's 10 CPU-h budget. Drawing W = 64 with replacement from 256 worlds stays a valid plug-in. Rarer layouts (below 1/256) are less represented, and the half-banks report bank-level variability. |
| B8 | The record of every subsample adds the claim-level p-value P_claim (section 8) and every compare p-value | needed for B7 |

Kept from round 1:
* the candidate models M1 (WS-DX's weak positive, exactly) and M2 (learner-like);
* the plug-in sampling: worlds i.i.d. with replacement, control episodes i.i.d. from per-world pools, candidate draws
  fresh;
* the exact boundary solve;
* frozen = the random table;
* the stress tilts and half-banks;
* the bars and the Clopper-Pearson classification;
* gating checks that are not statistical set to PASS (lab, OE, utility, novelty), with the exact lab reported beside.

## 3b. Amendments after the round-1 review (WS-REV REV_C6SCI3.md; lead D6-103), committed before any round-2 evaluation

These amend sections 5-8. Where they conflict with the earlier text, they win.

| # | amendment | reason |
|---|---|---|
| R1 | **Frozen control = a learner's initial-weights behaviour**, not the random table. Per cell, the frozen arm is an independent model draw with its own S seeds, seed-paired with the candidate by position, as `compare` pairs it. Per seed, competence pi_f ~ Beta(x_f kappa_f, (1 - x_f) kappa_f) (x_f when kappa_f = inf). E_f episodes x 2 agents per (seed, world): an agent-episode is competent with probability pi_f (obs_only's outcome), else a random-pool outcome. Test-novel and nuisance use OV / RV and OU / RU. Its exact truth enters the boundary solve. **Every cell:** x_f = 0, i.e. chance-level, with its own episodes; E_f = the candidate's E for M2 (1 CAM-like, 4 fused) and 4 for M1. **FH cells (least-favourable, frozen binding):** x_f = 0.05; kappa_f in {inf, 4}; E_f in {4, 1}; at design A (S 5, W 64) and design C (S 3, W 32). The candidate is M2 kappa 4 with E = E_f, solved so that delta_frozen = m, so the frozen control binds. | Review section 4 / FH4: frozen = random is not conservative for Phase 2's frozen control. FH4 (S 3, kappa 4) read 4.05-4.80%. |
| R2 | **Least-favourable cells at every declared S.** The L-cells (random, WAIT-only, replay) and G-cells (test-novel vs random, WAIT-only) run for A1, A4 (S 5) **and C4 (S 3)**. The FH cells run at S 5 and S 3 (R1). | Review section 5.2 |
| R3 | **Extension rule** (the only one). A primary or least-favourable cell whose Clopper-Pearson interval straddles its bar (lo <= bar < hi) is re-run at n = 8,000 on an **independent stream**: labels `crucible6/statval/a2/v1/ext/<type>/<cell>/<i>`, bootstrap streams `statval-a2-v1-ext-...`, stored as `<cell>+ext`. It is classified on those 8,000 subsamples only; the original n is reported beside it. The secondary 3.75% statement uses the same subsamples as the classification. There is no extension in any other case, including for multiplicity. The section-3 text "extended once to 4,000" is replaced by this. | Review section 1, problem 1a |
| R4 | **Infeasible cells.** A cell whose target cannot be reached is reported INFEASIBLE with its objective values (g at x = 0 and at x_max), is not run, and is excluded from the type's verdict. This covers: the target above the excess reachable at x_max; the excess at x = 0 already above the target; for M3P, the survival boundary outside q in [0, 0.5]. A tilt cell whose top chance decile carries no chance mass is reported "not applicable". The type's verdict then reads "VALIDATED for the constructible cells; not constructible: <cells>". | Review section 1, problem 1b |
| R5 | **Scope line in every output.** Every evaluation chunk's metadata and the report name: the rule as "DISC_D3 v3" (lead numbering) with its sha256; the levels protocol sha256; "Family A v2 (A2-<type>, gen.disc family_a2, block 60000-63999)"; and per cell W, S, the candidate's E, the controls' E (4) and the frozen E_f. The bank manifests name the DISC_D3 v2 attribution sha that built them. | Review section 7; D6-103 |
| R6 | **Budget tiers.** **Tier 1** (always run): A1, A4, A5 and C4 at k 0 and 1; the multiplicity pools (A4, C4 at k 2 and 4); every L, G and FH cell; V cells; the dependence sensitivity. **Tier 2** (only with the lead's budget approval; otherwise reported "not run: budget"): A2, A3; A1 and A5 power; the stress and half-bank cells. The type verdict rests on tier 1. | The A v2 heat-type generation cost (B9) |
| R8 | (after the mixing bank's summary, before any evaluation) **M3P has two routes.** The pre-specified route keeps the obs_only share at 0.5 and solves the sitter share q in [0, 0.5]. When the obs_only half alone already survives the ablation above the margin, a second route applies: sitter share 0 and the obs_only share solved in [0, 0.5]. This happens on passive mixing worlds, where obs_only's ablated runs are credited by proximity (0.349) against random 0.077 on the same worlds, so the first route's excess at q = 0 is already +0.098. Both routes put E[ablated] - E[random] exactly at the margin while the candidate's unablated effect is real (mixing: 0.327 against 0.077). Otherwise R4 applies. | Without it the vanish null (proposal 3) is not constructible where it is reachable |
| R9 | (lead's ruling after the Phase 3 draft, c6/p3-1 9ab2a664e sections 4 and 9; before any evaluation) **Per-type confirmation, the rule Phase 3 uses.** For each type, its first VERIFIED checkpoint on the 4-point grid (1e5, 3e5, 1e6, 3e6) is re-verified on an independent fresh block. That type's discovery is reported iff the confirmation is VERIFIED, with no second attempt. **Confirmation is mandatory for every discovery claim**; Holm applies across the declared family of comparative contrasts and is not an alternative to confirmation (D6-103 ruling 3, clarified). It is evaluated at the Phase 3 design (A4: W 64, S 5, E 4; C4 kept for comparison) from the same pools as section 8, with the same families, scenarios and dependence sensitivity. Reported: the family-wise error **per arm** (5 types x 4 checkpoints) and **across the 6 arms** (the independence formula 1 - prod(1 - p_arm); an upper bound under the positive dependence of a shared sealed block; computed for 6 arms x 4 checkpoints, and for the draft's 4 learning arms + random and frozen at 1 checkpoint), against the draft's analytic bound 5 x 4 x alpha^2 (alpha = the measured per-claim size); and the power cost per type. The base, Holm and confirm-first rows stay for comparison. It needs no further subsamples (one confirmation draw per type and family already exists), so it adds nothing to the approved 12.8 CPU-h. | Phase 3 confirms per type; confirm-first allows one discovery per arm |
| R10 | (lead's GO, 2026-12-09 ~12:15Z; before any evaluation) **The rule and the candidate-model sources.** (a) **The rule is DISC_D3 v3, declaration sha256 0c94adfdb7b40c145bb141c3015f7a49f3214b3761111a082755218027f934df** (c6/dx-2 1adb878b5, merged into c6/stat-1 as bf5998017; the sha was recomputed here). Between the bank's code (f867fe9a9) and 1adb878b5, the attribution detector, `rollout.py`, `gen/disc`, `disc_variants`, `reference_policies` and `evalx` are byte-unchanged, and the DISC_D3_V2 sha is the same (7d4beac0). So every control part of the bank stands under v3. (b) **Candidate-model sources from WS-DX's reference v2** (`obs_only_v2`, E = 4 episodes per (world, slot); per-episode species order, plateau 6, reserve one heat), which DX's E2 power runs used for **all five types** (`disc_e2._ref_overrides`; `e2-power` covers every type). New bank arrays: O2, OV2, OU2, OA2, OK2 [N, A, 4] and P2 [4, N, 4, A], beside the unchanged reference-v1 arrays; the evaluation uses reference v2. **M1** is then DX's E2 weak positive exactly (masks per (seed, world, slot, episode)); **M2** and R1's frozen arm draw a competent agent-episode's outcome from the 4 reference-v2 episodes of that (world, slot). **Zero by construction, checked:** OK2 (the cause species is absent, so the law cannot fire) for every type, and OA2 for intake, thermal and ignition (intake credits only the agent's own REACT; v2 heat attribution only a cell the agent APPLY_HEATed). Each is checked on the bank's first 16 worlds; any non-zero stops the build. OA2 is rolled out for mixing and catalysis (proximity attribution). Replay pattern 00 = WAIT (identity asserted in every bank so far). **The M3P passive-world cells keep reference v1:** there it is a construction for the vanish null, not a learner model. The world sets are now persisted (`worldsets.pkl`), so later rebuilds do not regenerate A v2 heat-type worlds. (c) **Cost.** About 3.5 CPU-h, of which 1.7 is regenerating the 256 + 256 thermal and ignition worlds (8-11 CPU-s per world, not persisted in the first build). The evaluation measured cheaper than estimated (0.107 s per full W-64 subsample, not 0.18). Projected round 2 is about 14.5 CPU-h against about 14.3 approved; it is reported if it runs higher. | Lead's GO: DX's E2 found the A2-thermal failure in the old reference |
| R7 | **Further tests before evaluation.** (a) v1 and v2 attribution give equal random, controller and ablated tables on non-heat types (A v1 intake and mixing, A v2 catalysis), so round 1's non-heat results carry over to v2 on A v1 (review addendum item 3). (b) The v3 equivalence test runs on A v2 worlds, including S 3 and a fused candidate whose frozen arm differs from random. | Review, nice-to-have and addendum |

**Scope of round 2 for the heat types (D6-103: "round 2 must also cover the heat types under the v2 attribution").**
* Thermal and ignition are covered **on Family A v2**, the Phase 3 family. Thermal's candidate-model sources are held
  until WS-DX's E2 (B6).
* The heat types on **Family A v1** under v2 attribution are not in this round. They would need the round-1 heat-type
  arms re-rolled with the v2 detector, about 1 CPU-h per type. That is the lead's call.
* Non-heat types on A v1 carry over to v2 by R7(a), if that test passes.

**Lead's rulings on the banks-built report (2026-12-09, after the banks, before any evaluation).**
1. **Budget.** Tiers 1 and 2 are both approved (about +2 CPU-h). Round 2 totals about 12.8 CPU-h. Tier 2 is
   therefore run; its stress and half-bank cells belong to the scope Phase 3 will cite.
2. **Heat types on Family A v1 under DISC_D3 v2/v3: declined.** Their size stays **UNVALIDATED**, and no claim may be
   made in that scope. R7(a) passed (v1 and v2 give equal tables on non-heat types), so round 1 carries over to v2 for
   intake, mixing and catalysis **on A v1 only**.
3. Thermal candidate sources stay held until WS-DX's E2. DISC_D3 v3: nothing runs before its sha arrives and the v3
   equivalence tests pass.

**Phase 3 requires S >= 5 (D6-103).** Design A is the Phase 3 scope. Design C (S 3) is kept for comparison with
round 1 and for the R2 / R1 least-favourable cells.

## 4. Banks

For each type t in {intake, thermal, ignition, mixing, catalysis}:
* fresh = `DM.family_set(f"A2-{t}", 512, "val", start=60000)`;
* novel = `DM.family_set(f"A2-{t}", 512, "test-novel", start=60000)`;
* nuisance = `DV.nuisance_set(fresh)`;
* knockout = `DV.knockout_set(fresh)`.

Every rollout goes through `DiscVerifier(cfg, fresh, ..., novel, ..., dproto=DISC_D3_V2)` and its
episode / table / replay machinery. Controllers are read with `attribution="v2"` (`caused_heat`), checked equal to
`ControllerArm.table(..., attribution="v2")`.

**Arms built now (all five types):**

| arm | sets | stored |
|---|---|---|
| random | fresh: seeds 1000-1015; novel, nuisance: 1000-1007; ablation map and knockout, keyed as fresh: 1000-1007 | per (world, episode, agent) |
| wait_only | fresh, novel, nuisance | per (world, agent) |
| lab | fresh | per world |

**Candidate-model sources: intake, ignition, mixing, catalysis now; thermal after E2:**
* obs_only on fresh, ablation, knockout, novel and nuisance;
* replay of obs_only by slot pattern {00, 10, 01, 11} (the replay control).

**Passive worlds (mixing, catalysis):**
* P = `DV.passive_set(fresh)`;
* random on P (seeds 1000-1007);
* obs_only and the sitter on P, each with and without the ablation map.

All bank parts are atomic, resumable npz files. The same runtime checks as round 1 apply: pool extraction equals
`DiscVerifier.table`, WAIT and replay are identical across E, and replay 00 equals WAIT.

The committed evidence is compact: the banks plus int8 records, under 3.2 MB.

## 5. Candidate models

Notation, models and truths are as in round 1, section 5, over the A v2 bank (M1, M2; the seed effect
Beta(x kappa, (1 - x) kappa)).

**M3P** (passive_set, mixing and catalysis): per (seed, world, slot), obs_only with probability 0.5, the sitter with
probability q, else nothing.
* Controller semantics.
* The ablation reads the ablated runs of the same arm.
* The chance arm is random on P.
* q solves E[ablated] - E[random] = m exactly, which places the survival boundary.
* If no q in [0, 0.5] reaches it, the cell is infeasible and reported as such.

## 6. Cells per type

Here x is solved per cell, k is the excess in margins, and "LFC" means each control at its own boundary.

| cell | design | model | kappa | S | W | k (subsamples) | role |
|---|---|---|---|---|---|---|---|
| A1 | A | M1 | inf | 5 | 64 | 0 (500), 1 (1,000), 2 and 4 (300) | primary |
| A2 | A | M1 | 4 | 5 | 64 | 0 (500), 1 (1,000) | primary |
| A3 | A | M2, E 4 | inf | 5 | 64 | 0 (500), 1 (1,000), 2 and 4 (300) | primary |
| A4 | A | M2, E 4 | 4 | 5 | 64 | 0 (500), 1 (1,250 = 1,000 + 250 confirmation pool), 2 and 4 (1,000 each, the multiplicity power pools) | primary |
| A5 | A | M2, E 1 (CAM-like) | 4 | 5 | 64 | 0 (500), 1 (1,000), 2 (300) | primary |
| C4 | C | M2, E 4 | 4 | 3 | 32 | 0 (500), 1 (1,250), 2 and 4 (1,000) | primary (comparability) |
| L-A1, L-A4 | A | | | | | each control's own boundary: random, wait_only, replay; and the test-novel compare vs random, wait_only (1,000 each) | primary (LFC) |
| T-up-A4, T-down-A4 | A | M2 | 4 | 5 | 64 | k 1 with the top chance decile x3 / x1/3 (1,000); not applicable without chance mass | stress |
| H1-A4, H2-A4 | A | M2 | 4 | 5 | 64 | k 1 on the even / odd half-bank (1,000) | bank variability |
| V-A, V-C (mixing, catalysis) | A / C | M3P | inf | 5 / 3 | 64 / 32 | survival boundary (2,000); quantity P(ablation vanish PASS) | primary (vanish LFC) |

Thermal cells wait for its sources (B6). If the lead closes the round before E2 lands, thermal is reported as not run.

## 7. Decision rules

Unchanged from round 1, section 7.
* Bars: 1% at k = 0; 5% at k = 1, in the LFC cells and in V.
* Secondary statement at 3.75% (1.5 x the effective nominal 2.5%).
* Classification by the Clopper-Pearson interval: HOLDS iff hi <= bar; VIOLATED iff lo > bar; otherwise UNRESOLVED,
  extended once to 4,000.
* **Per type:** VALIDATED iff every primary cell HOLDS; FAILS if any primary cell is VIOLATED.
* **V cells:** the vanish test is validated on passive worlds iff V HOLDS for mixing and catalysis.
* **A VIOLATED primary cell fails DISC_D3 v3 on A v2.** Round 1's correction list (section 8 there) applies, as
  proposals.

## 8. Multiplicity (B7): family-wise error and power cost

**Claim family.** One learner: (type, checkpoint) for the 5 types x K checkpoints, K in {1, 4}, in the declared order
(checkpoints ascending, then types in the order intake, thermal, ignition, mixing, catalysis).

**Claim p-value.** P_claim = the largest `p_one_sided` over every test in the claim's gating compare() calls:
* reproducibility vs random, frozen, wait_only and replay;
* test-novel and nuisance generalization vs random, frozen and wait_only.

This is the intersection-union p-value of the compare-based gates.

**The three rules.**
* **Base.** Report every VERIFIED claim (no correction).
* **Holm.** A claim is reported iff it is VERIFIED and Holm rejects it at alpha_family = 0.05 over the family's m
  P_claim values. Intersecting with VERIFIED only removes rejections.
* **Confirm.** The first VERIFIED claim in the declared order is re-verified on an independent subsample of the same
  cell: same truth, fresh worlds, fresh candidate and control draws, taken from the confirmation pool. The family
  reports that one discovery iff the confirmation is VERIFIED; otherwise it reports nothing.

**Families.**
1. **Independent claims (primary).** A family's claims are disjoint subsamples of the boundary cells: worlds,
   controls and candidate draws all independent across checkpoints.
   * Under positive dependence between checkpoints this is an upper bound on the union probability.
   * Families: 250 per model (A4 and C4) at K = 4.
2. **Shared worlds and controls (sensitivity).** 200 families of the A4 model at K = 4. Per type, one world draw and
   one set of control tables are shared by the K checkpoints; the candidate draws are independent per checkpoint.

**Scenarios.**
* **Global null:** every claim at k = 1.
* **Power:** one type has k in {2, 4} at every checkpoint, each type in turn, and the others sit at k = 1. Power is
  P(a correct discovery is reported).

**Reported:** FWER and power per rule, with Clopper-Pearson intervals. A rule is recommended for natural-condition
claims if its FWER CP upper bound is <= 5% under the global null. Among such rules, the one with the higher power is
named first.

## 9. Budget, order and reproduction

* **Lane:** CPUs 34-35 and 90-91. Every chain runs under `taskset -c <cpu>` OUTSIDE every wrapper (bash, timeout,
  python). One process per logical CPU, 1 thread each.
* **Order:** this document → harness and tests → bank (controls, then candidate sources; thermal sources only on the
  lead's word) → report to the lead → wait for v3 → equivalence test against v3 → evaluation → report.
* **Estimated cost:** bank about 5-6 CPU-h, evaluation about 3.5-4 CPU-h. I tell the lead before exceeding 10 CPU-h.
* **Results and reproduction** go in section 11, without changing sections 1-10.

## 10. (reserved)

## 11. Results

Not yet run.
