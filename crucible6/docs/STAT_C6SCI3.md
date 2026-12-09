# C6-SCI-3: empirical size of the Family A D3 rule under layout-level dependence (WS-STAT)

Status: **PRE-SPECIFICATION**, written and committed before any bank rollout or size evaluation. DEVELOPMENT data
only. Author: WS-STAT, an independent statistical reviewer; WS-DX wrote the verifier, not this.
Governing text: RECOVERY_DIRECTIVE.md section 13; DECISION_LOG D6-55, D6-58, D6-61, D6-62 and D6-94 (ruling 4);
DISCOVERY_PROTOCOL.md section 12; reviews/M4_N19_5_T5C_REVIEW.md.

**What was looked at before this text was written.** Plumbing and timing only. No size or rejection rate was
computed.
* Timing: A-thermal val worlds at block 40000-40031. I saw the chance rates there (random 0.075, WAIT 0.031,
  obs_only 0.81).
* Plumbing: A-thermal and A-intake val/test-novel worlds at block 41000-41007. I checked that WAIT and replay episodes
  are identical across the E copies, that every agent is alive at t = 0, and that per-episode extraction equals
  `DiscVerifier.table`. I also saw that thermal random play is unchanged by the APPLY_HEAT ablation.

Neither block is used below. The bank uses block 50000.

## 1. What is tested

The registered D3 rule exactly as implemented at feat 07375c725. It is imported, never re-implemented:
* `discovery/disc_verifier.DISC_D3` (disc-d3/v2, `disc_protocol_sha256` = 4d9d1e05...21a92c8);
* `levels.VERIFIER` (`protocol_sha256` = e50c1d5f...053af);
* `verifier.compare`, used for reproducibility and for both generalization parts;
* `disc_verifier.vanish_test`, used for both learner-level interventions;
* `evalx.l1a2.hierarchical_replicates` and `holm`: the world-cluster x seed bootstrap, 4,000 resamples, alpha 0.05,
  CI95, the 80%-of-seeds rule and the 50%-of-worlds rule (ties count against the candidate);
* `verifier._intervention_summary`, for the world-level lab.

The harness asserts both sha256 values at start-up.

`DiscVerifier.verify` decides which table enters which test, with which pairing and which stream. The harness mirrors
that orchestration in `statval.rule.assemble`. A test runs both on a real world set and requires them to agree:
* the same verdict;
* the same check statuses;
* every p-value and CI bound equal.

That makes the decision validated here the same decision Phase 2 uses.

**Not tested** (each stays unvalidated, so no natural-condition claim may rest on it):
* D1 / D2 (`compare(ties="exclude")`, section 12 item 5);
* the candidate detector;
* the discovery-efficiency statistics;
* D4 / D5;
* Family A v2 and the other families.

## 2. Hypotheses

Let F be the family generator's distribution of fresh val worlds for one mechanism type. Let mu_X = E_world E_seed
of arm X's per-(seed, world) caused rate, and m = 0.05.
* Reproducibility null H0_rep: min over controls c of (mu_cand - mu_c) <= m.
* The rule's **size at the boundary** is P(VERIFIED | min_c delta_c = k m) at k = 1. The null cell is k = 0.
* Learner-level intervention null (thermal, ignition) H0_vanish: mu_ablated - mu_random >= m, i.e. an effect above
  chance survives do(trigger actions := WAIT). The rule must then not PASS that check.

## 3. Critique of the section 12 design, and amendments (made before any run)

| # | WS-DX section 12 | problem | amendment |
|---|---|---|---|
| A1 | 2,000 banks of 32 worlds sampled WITHOUT replacement from a 512-world bank | (a) This estimates size under the bank's empirical distribution F^, not under F. Its Monte Carlo CI is conditional on the bank. (b) Sampling without replacement shrinks the variance of a 32-world mean by (512 - 32) / (512 - 1) = 0.94. The bootstrap does not know that, so the validation leans towards passing. | Draw worlds i.i.d. WITH replacement from the bank (the plug-in for fresh i.i.d. draws). Without replacement is kept as a sensitivity cell. Bank-level variability is reported on two disjoint half-banks. Every Monte Carlo CI is labelled conditional on the bank. |
| A2 | per world and seed, the bank's caused rates of 5 seeds | If every subsample reuses the bank's seeds, seed-level and episode-level variability are absent from the validation while the bootstrap resamples seeds. That makes the rule look conservative for a spurious reason. | Per-world episode pools for the stochastic controls (fresh random: 16 seeds = 64 episodes; other sets: 8 seeds = 32). Every subsample draws each control seed's 4 episodes i.i.d. from the world's pool. Candidate seeds, masks and competence are drawn afresh in every subsample. |
| A3 | claims at 0x/1x/2x/4x the margin "by interpolation on the grid" of p | Interpolating between hash-masked runs does not put the truth on the margin: the realised masks are part of the bank. | Candidates are built from real per-(world, slot) and per-agent-episode outcomes. The mixing parameter is solved exactly (bisection, 1e-9) so that the population excess equals k m. The population is the expectation under the subsampling scheme, which is computable in closed form. |
| A4 | VERIFIED rate at "excess over the strongest control = margin" | The rule is an intersection-union over controls, sets and checks. Its size is governed by the least-favourable configuration: one component at its boundary, the others far inside the alternative. When several controls sit near the margin together, the VERIFIED rate understates that size. | Report the full rule at the strongest-control boundary (WS-DX's quantity). Also report each reproducibility control's LFC test at that control's own boundary, read from compare()'s output fields: pass_c^LFC = (p_c < alpha) and (CI95 lo - m > 0) and the seed rule and the world rule. In the LFC, Holm reduces to p_c < alpha for the boundary control. |
| A5 | weak positives = reference controllers masked per (seed, world, slot) | This is the T5c lesson (D6-61 F1): the validation model must match the use. Controller arms have one episode per (world, slot), no seed effect, and zeros where they do not act. Fused learners have E = 4, CAM has E = 1, and learner seeds differ persistently and behave by chance when not competent. Percentile-bootstrap size depends on all of this. Phase 2 learners have 3 seeds, not 5. | Three candidate models, all built from real outcomes (section 5). Seed heterogeneity kappa is in {inf, 4}. S is in {5, 3}. |
| A6 | concentration stress over-representing high-chance layouts | In thermal and ignition, the natural-condition threat is a learner whose effect runs through the metabolic-heat path (standing next to deposits). Only the learner-level ablation catches it. That check's own null is not in the plan. | Model M3: obs_only + sitter at the survival boundary, for thermal and ignition. |
| A7 | over-representation only (worst 10%) | A percentile bootstrap is most at risk from a RARE heavy tail that is often absent from 32 worlds. | Both tilts of the top chance decile: x3 and x1/3. |
| A8 | per-type bars | Per-claim size does not bound the error of "this learner discovered something" over 5 types and K checkpoints. | Report the across-type FWER at the joint boundary. State the checkpoint multiplicity and propose a rule (section 9). |
| A9 | bars 5% (boundary) and 1% (null) | At the LFC the binding criterion is CI95 lo > m, a one-sided 2.5% percentile test, stricter than Holm's 5%. 5% is the declared alpha, i.e. the error rate a VERIFIED verdict claims. Point estimates must not decide. | Keep 5% and 1% as the primary bars, decided by Clopper-Pearson intervals (section 7). Report against the effective nominal 2.5% with D6-55's 1.5x tolerance (3.75%) as a secondary statement. Report the bootstrap component alone (p and CI conditions, without the seed and world rules) as a diagnostic, so that any reliance on the heuristic rules is visible. |
| A10 | D2 discrimination validation | Out of budget this round. | D1 / D2 natural-condition claims stay blocked. |
| A11 | (pre-run amendment, committed b22a3b045 at 06:52Z during the bank build, before any evaluation) | A4's logic applies to every component of the intersection-union, including the test-novel generalization compare. Its own boundary is not covered by the reproducibility cells, and the test-novel worlds are a different world distribution (region B). | LFC cells G-P1 / G-P4: that compare alone, with the boundary placed on the test-novel bank against random and against WAIT-only. The nuisance set is a relabelled, redrawn copy of the fresh worlds and is not given separate cells. |

## 4. Banks

For each type t (intake, thermal, ignition, mixing, catalysis):
* fresh = `DM.family_set(f"A-{t}", 512, "val", start=50000)`;
* novel = `DM.family_set(f"A-{t}", 512, "test-novel", start=50000)`;
* nuisance = `DV.nuisance_set(fresh)`;
* knockout = `DV.knockout_set(fresh)`.

Block 50000-50511 is disjoint from every block in use (0-63, 200-231, 500-963, 2000-2031, 3000-3127, 4000-4131,
5000-5327, 6000+ for Phase 2, 9000+ for continual, 40000-41007 for this work's plumbing).

One `DiscVerifier(cfg, fresh, ..., novel, ...)` runs over the whole bank, with T = horizon (256) and E = 4. Every
rollout goes through its `episode` / `table`, `ControllerArm` and `replay_arm` machinery.

| arm | sets | stored |
|---|---|---|
| random (RandomPolicy, tag "random") | fresh: seeds 1000-1015; novel, nuisance: 1000-1007; fresh with the ablation map and knockout, both keyed as fresh (`pair_with`): 1000-1007 | caused per (world, episode, agent) |
| wait_only (seed 0) | fresh, novel, nuisance | per (world, agent); identical across E (asserted) |
| obs_only `ControllerArm` | fresh, fresh + ablation map, knockout, novel, nuisance | caused per (world, slot) |
| replay of obs_only, by slot pattern {00, 10, 01, 11} (`replay_arm` with a fixed mask), bank derangement as `replay_arm` draws it | fresh | per (pattern, world, agent); identical across E (asserted) |
| sitter `ControllerArm` (thermal, ignition) | fresh, + ablation map, knockout, novel, nuisance; replay patterns {10, 01} | as above |
| lab (`DM.lab_interventions`, chunks of 16 worlds) | fresh | cause / null / absent per world |

Runtime assertions:
* per-episode extraction equals `DiscVerifier.table` for the first seed of each pool;
* replay pattern 00 equals the WAIT arm.

The bank (compressed npz, expected well under 5 MB) is committed with its SHA256SUMS. A reviewer can then re-run the
evaluation without rollouts.

## 5. Candidate models (per subsample; numpy PCG64 seeded by sha256 of `crucible6/statval/v1/<type>/<cell>/<i>`)

Notation:
* O[w, j] is obs_only's caused flag (slot j), with OA, OK, OU, OV for the ablated, knockout, nuisance and novel
  versions;
* R[w, k, a] is the random pool;
* P[w, pattern, a] is the replay;
* SI* is the sitter;
* WT is WAIT.

Seed effect: p_s (or pi_s) = x when kappa = inf, else Beta(x kappa, (1 - x) kappa), so that E = x.

Plug-in convention: a world drawn twice is two independent units (independent masks and episodes). The source world
of a replay is "another world": its candidate draws are independent. This drops the cross-world coupling that the
derangement creates inside a real 32-world set; that coupling makes the real test more conservative, so the omission
biases this validation towards over-stating size.

* **M1, the WS-DX weak positive, exactly** (controller semantics, 1 episode per slot):
  * mask[s, i, j] ~ Bernoulli(p_s), shared with the world's ablation, knockout and nuisance variants (as
    `ControllerArm.mask` shares by alias);
  * cand = mean_j mask O; abl / ko / nuisance likewise with OA / OK / OU; novel uses independent masks and OV;
  * replay[s, i] = mean_a P[w_i, (m0 + 2 m1), a], with (m0, m1) the source world's independent mask;
  * the truth uses E[p_s^2] = x^2 + x(1 - x)/(kappa + 1).
* **M2, learner-like** (E_c = 4 fused, or 1 CAM-like object path; 2 agents):
  * each agent-episode is competent with probability pi_s, giving O[w, a]; otherwise it is a random-policy outcome
    R[w, k, a] from the paired pool (k < 32);
  * ablation and knockout use OA / OK and the same k in the key-paired RA / RK pools;
  * replay: a competent source agent-episode gives the single-slot replay P[w, slot-a-only, a]; otherwise a fresh
    random outcome;
  * novel and nuisance: independent competence draws, OV / RV and OU / RU.
* **M3, passive-path null** (thermal, ignition; controller semantics):
  * per (s, i, j): obs_only with probability p_o = 0.5, the sitter with probability q, else nothing;
  * variants as M1; replay per slot from single-slot patterns, or WAIT;
  * q is solved so that E[ablated] - E[random] = m exactly (the survival boundary).
* **Controls:**
  * random: S seeds, each the mean of 4 episodes drawn i.i.d. from the world's pool;
  * frozen = the random table, as disc_study does for reference arms;
  * wait_only: [1, W];
  * replay as above.
* **Boundary:** x solves min_c delta_c(x) = k m. Per-control cells solve delta_c(x) = m. The population is the bank
  under the cell's world weights. Monotonicity is checked on a 101-point grid. An infeasible target (x > 1) is
  reported and not run.

## 6. Cells (per type; W = 32 worlds i.i.d. from the bank; streams `crucible6/discovery/verify/disc/statval-v1-<type>-<cell>-<i>/cand/...` as in verify)

| cell | model | kappa | S | k (subsamples) | role |
|---|---|---|---|---|---|
| P1 | M1 | inf | 5 | 0, 1 (2,000); 2, 4 (500) | primary (WS-DX's case) |
| P2 | M1 | 4 | 5 | 0, 1 (2,000); 2 (500) | primary |
| P3 | M2, E_c 4 | inf | 5 | 0, 1 (2,000); 2, 4 (500) | primary |
| P4 | M2, E_c 4 | 4 | 5 | 0, 1 (2,000); 2, 4 (500) | primary |
| P5 | M2, E_c 4 | 4 | 3 | 0, 1 (2,000); 2 (500) | primary (Phase 2 seeds) |
| P6 | M2, E_c 1 | 4 | 3 | 0, 1 (2,000); 2 (500) | primary (CAM-like) |
| P7 | M3 | inf | 5 | survival boundary (2,000) | primary, thermal and ignition |
| L-P1, L-P4 | P1, P4 | | | each control's own boundary: random, wait_only, replay (2,000; reproducibility only) | primary (LFC) |
| G-P1, G-P4 | P1, P4 | | | the test-novel generalization compare at its own boundary vs random and vs wait_only (2,000; that compare only; A11) | primary (LFC) |
| T-up, T-down | P1, P4 | | | k 1 with the top chance decile (score max(random pool mean, WAIT)) weighted x3 / x1/3, boundary re-solved (2,000) | stress; not applicable when the decile carries no chance mass |
| H1, H2 | P1, P4 | | | k 1 on the even / odd half-bank (2,000) | bank variability |
| NR | P1 | | | k 1, worlds without replacement (2,000) | WS-DX's sampling, sensitivity |

## 7. Decision rules (fixed now)

* **Primary quantity:** P(VERIFIED) under the statistical rule. The world-level lab, observation-equivalence, utility
  and novelty are set to PASS, so the figure is an upper bound on the exact rule's size. The exact rule, with the lab
  computed on the subsample's worlds, is reported beside it.
* **Per cell:** the rate with its Clopper-Pearson 95% interval [lo, hi].
  * HOLDS iff hi <= bar.
  * VIOLATED iff lo > bar.
  * Otherwise UNRESOLVED. An UNRESOLVED primary cell is extended once to 8,000 subsamples (fresh indices) and
    reclassified. If it is still unresolved it is reported as not validated.
* **Bars:**
  * k = 0: 1%;
  * k = 1, the LFC cells and P7: 5%;
  * secondary statement: 3.75% (1.5 x the effective nominal 2.5%).
* **Per type:**
  * **VALIDATED** iff every primary cell of the type HOLDS;
  * **FAILS** if any primary cell is VIOLATED;
  * otherwise NOT VALIDATED (unresolved).
* Stress, half-bank and NR cells do not decide the verdict. A VIOLATED cell there restricts the validated scope, and
  that is stated.
* **The procedure FAILS C6-SCI-3 validation** if any primary k = 1 cell is VIOLATED, any k = 0 cell is VIOLATED,
  or the equivalence test fails. If the equivalence test fails, nothing is validated.
* **Reported beside the verdict:**
  * power (k = 2, 4) and the INCONCLUSIVE share;
  * component pass rates (each reproducibility control, the vanish tests, both generalization parts, the lab);
  * the bootstrap-only component;
  * the across-type FWER at the joint boundary, computed per subsample index over the 5 independent banks.
* **Validated scope**, if it holds:
  * Family A v1, DISC_D3 v2, W = 32, S in {3, 5}, E in {1, 4};
  * candidate structures M1-M3;
  * effects judged against the bank's world distribution.

## 8. Corrections (only if a primary cell is VIOLATED, budget permitting; proposals until ruled)

1. W = 64 on the violated cells (the bank supports it).
2. A stricter lower percentile nu for the CI rule.
   * nu is the largest value on {2.0, 1.5, 1.0, 0.5, 0.25} for which every violated cell's CP upper bound is <= 5% on
     half-bank H1.
   * It is validated on H2 with fresh indices.
   * `compare` hard-codes the 2.5 / 97.5 percentiles, so this is evaluated by re-reading the same
     `hierarchical_replicates` stream. Using it would need a DISC_D3 change, i.e. a new DECISION_LOG entry by the
     lead.
   * WS-STAT does not edit the verifier.

## 9. Multiplicity (reported; proposal for the lead)

A natural-condition claim must declare its claim family (types x checkpoints x candidates) before scoring. Either:
* the family is controlled by Bonferroni/Holm across it (alpha / |family| per D3 verdict); or
* the first VERIFIED (type, checkpoint) is confirmed on an independent fresh world block before it is reported as a
  discovery.

The second protects KM time-to-first-discovery (section 9 of the protocol), where any false VERIFIED at an early
checkpoint becomes a false discovery time.

## 10. Budget, resumability, reproduction

* Lane: CPUs 34-35 and 90-91, one process per logical CPU, 1 thread each.
* Estimated cost: about 4 CPU-h for the bank and 4-5 CPU-h for the evaluation.
* Disk: under 100 MB in /workspace/crucible6-runs/stat.
* State: the bank is written as one npz per part and the evaluation as chunks of 250 subsamples, both atomic
  (`os.replace`). A rerun skips finished parts.
* Commands, seeds and hashes are in section 11, which is filled in after the run without changing sections 1-10.

## 11. Results

Not yet run.
