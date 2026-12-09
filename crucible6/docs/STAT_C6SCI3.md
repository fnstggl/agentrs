# C6-SCI-3: empirical size of the Family A D3 rule under layout-level dependence (WS-STAT)

Status: pre-specification committed ea5d0552d (06:06Z) before any bank rollout or size evaluation; results in sections 11-13; **errata in section 14 (2026-12-09, after the independent review)**. DEVELOPMENT data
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

## 11. Results (filled in after the run; sections 1-10 unchanged except the two pre-run amendments recorded there)

**Run.** DEVELOPMENT data. Bank: code 737b31e07, 06:24-08:27Z. Evaluation: code 2b196d94a (A11 and the verdict-
preserving short cut, both committed before the first evaluation chunk at 07:37Z), 07:37-09:05Z. CPUs 34, 35, 90, 91,
one process each. Cost: bank 6.5 CPU-h, evaluation 3.4 CPU-h, tests / timing / plumbing / duplicated work about
0.8 CPU-h; total about 10.7 CPU-h. Disk 54 MB. Evidence: `evidence/raw/STAT-C6SCI3-20261209/` (banks with manifests,
per-cell solutions, an int8 record of every subsample's verdict and components, `results.json`, `results.md`,
`SHA256SUMS`; 3.2 MB).

### 11.1 The real banks are strongly layout-clustered

Each row covers 512 fresh val worlds; the rates are per agent-episode.

| type | random | worlds with random 0 | random mass in top 10% of worlds | WAIT | worlds where WAIT triggers | obs_only | sitter (ablated) |
|---|---|---|---|---|---|---|---|
| intake | 0.024 | 34% | 48% | 0 | 0% | 0.99 | - |
| thermal | 0.085 | 25% | 41% | 0.049 | 9.6% | 0.82 | 0.058 (0.058) |
| ignition | 0.080 | 29% | 45% | 0.059 | 10.7% | 0.82 | 0.062 (0.062) |
| mixing | 0.003 | 86% | 87% | 0 | 0% | 0.92 | - |
| catalysis | 0.002 | 88% | 88% | 0 | 0% | 0.83 | - |

Further observations:
* The random arm's thermal and ignition triggers are passive: the APPLY_HEAT ablation leaves them at 0.083 / 0.078.
* The lab passed in every world (do(cause) 1.0, null 0.0, cause removed 0.0).
* Replaying nothing equals WAIT in every world (asserted).

### 11.2 Size at the null and at the boundary (Clopper-Pearson 95%, conditional on the bank; n = 2,000 per cell)

**Full rule at the strongest-control boundary (k = 1), P(VERIFIED) in %.** The binding control is random in every
cell.

| cell | intake | thermal | ignition | mixing | catalysis |
|---|---|---|---|---|---|
| P1 M1 kappa inf S5 (WS-DX's case) | 0.00 [0.00, 0.18] | 0.00 [0.00, 0.18] | 0.00 [0.00, 0.18] | 0.00 [0.00, 0.18] | 0.00 [0.00, 0.18] |
| P2 M1 kappa 4 S5 | 0.40 [0.17, 0.79] | 0.50 [0.24, 0.92] | 0.75 [0.42, 1.23] | 0.25 [0.08, 0.58] | 0.15 [0.03, 0.44] |
| P3 M2 E4 kappa inf S5 | 0.00 [0.00, 0.18] | 0.00 [0.00, 0.18] | 0.00 [0.00, 0.18] | 0.00 [0.00, 0.18] | 0.00 [0.00, 0.18] |
| P4 M2 E4 kappa 4 S5 | 0.40 [0.17, 0.79] | 0.35 [0.14, 0.72] | 0.35 [0.14, 0.72] | 0.30 [0.11, 0.65] | 0.40 [0.17, 0.79] |
| P5 M2 E4 kappa 4 S3 (Phase 2 seeds) | 1.40 [0.93, 2.02] | 0.80 [0.46, 1.30] | 1.05 [0.65, 1.60] | 0.85 [0.50, 1.36] | 0.70 [0.38, 1.17] |
| P6 M2 E1 kappa 4 S3 (CAM-like) | 0.55 [0.27, 0.98] | 0.45 [0.21, 0.85] | 0.15 [0.03, 0.44] | 0.30 [0.11, 0.65] | 0.45 [0.21, 0.85] |

* **Null (k = 0).** Every cell is 0.00-0.05%, upper bounds <= 0.28%.
* **Exact rule** (lab computed on the subsample's worlds). It is identical to the statistical rule wherever the lab
  passed, which was every world.
* **Bootstrap component alone** (p and CI conditions, no seed or world rule) for the binding control at k = 1: at most
  1.8% (intake P5).

**Least-favourable configuration (each control at its own boundary).** Reproducibility controls (L-cells) and the
test-novel generalization compare (G-cells, A11). Worst cell per type, in %:

| type | worst LFC cell | rate |
|---|---|---|
| intake | G-P4 random | 1.25 [0.81, 1.84] |
| thermal | G-P1 WAIT-only | 3.25 [2.52, 4.12] (n 2,000); 2.60 [2.26, 2.97] (n 8,000) |
| ignition | L-P1 WAIT-only | 2.60 [1.95, 3.40] (n 2,000); 2.81 [2.46, 3.20] (n 8,000) |
| mixing | G-P4 random | 1.35 [0.89, 1.96] |
| catalysis | L-P4 random | 1.05 [0.65, 1.60] |

* Every LFC cell against random, frozen or the replay is <= 1.85%.
* Only the single-seed WAIT-only control in thermal and ignition, whose mass sits in about 10% of the layouts, reaches
  the effective nominal 2.5%. Four cells were at 2.60-3.25% at n = 2,000.
* Those four cells HOLD under the primary 5% bar. One of them (thermal G-P1 WAIT-only, upper bound 4.12%) was
  UNRESOLVED under the secondary 3.75% bar.
* All four were then extended to 8,000 subsamples. This was a post-hoc diagnostic; it changes no classification. They
  read 2.41-2.81%, every upper bound <= 3.20%. The WAIT-only test therefore runs at about its effective nominal level,
  not above it.

**Stress and bank checks (full rule, k = 1).**
* Top chance decile over-represented x3 (T-up) and under-represented x1/3 (T-down) for P1 and P4: every cell <= 0.65%.
  * In ignition, T-up makes WAIT the binding control; the bootstrap-only component there is 2.1-2.35%.
  * Mixing and catalysis have chance mass, so their tilts ran.
* Half-banks H1 / H2: <= 0.90%. Sampling without replacement (NR): 0.00%. The bank halves agree within Monte Carlo
  error (largest gap 0.6 points), so bank-level variability is small at this resolution.

**Classification.**
* 151 of 151 classified cells HOLD the primary bars (5% at the boundary and in the LFC, 1% at the null). None is
  VIOLATED and none is UNRESOLVED.
* **Not run (infeasible, pre-specified handling).**
  * P7 (M3, the passive-path null), thermal and ignition. On natural v1 worlds no available passive policy beats the
    random arm: sitter 0.058 / 0.062 and WAIT 0.049 / 0.059, against random 0.085 / 0.080. The survival boundary
    (ablated excess = +margin) is unreachable even at sitter share 0.5 (objective -0.10).
  * Ignition P3-P6 at k = 0. At x = 0 the M2 candidate already exceeds every control by 0.0003, the sampling
    difference between its 32-episode chance pool and the controls' 64-episode pool, so the exact-zero null is just
    below x = 0. The k = 1 cells of the same models bound it.

**Per-type verdict (section 7): intake, thermal, ignition, mixing and catalysis are all VALIDATED.**

### 11.3 Power, multiplicity and the vanish test (reported, not gating)

**Power at k = 2 / k = 4**, P(VERIFIED) in %:

| model | k = 2 | k = 4 |
|---|---|---|
| P1 (WS-DX weak positive) | 1.2-12.6 | 79-100 |
| P3 (homogeneous learner-like) | 31-98 | 100 |
| P4 (kappa 4) | 6.8-10.8 | 58-63 |
| P5 (S = 3) | 5.8-8.2 | - |
| P6 (CAM-like) | 2.0-4.4 | - |

* With realistic seed heterogeneity or 3 seeds, an effect of twice the margin is VERIFIED less than 11% of the time
  at W = 32. A natural-condition "not verified" is therefore weak evidence of absence.
* The INCONCLUSIVE share was 0 in every power cell: the checks fail together.

**Across-type FWER at the joint boundary** (any of the 5 types VERIFIED, independent banks), in %:

| cell | FWER |
|---|---|
| P1, P3 | 0.00 |
| P2 | 2.00 [1.43, 2.71] |
| P4 | 1.80 [1.26, 2.48] |
| P6 | 1.85 [1.31, 2.54] |
| P5 | 4.75 [3.86, 5.78] |

* Per claim the rule holds. A learner-level statement such as "discovered at least one Family A mechanism", made at
  one checkpoint with 3 seeds, already sits at the 5% edge.
* Over K checkpoints of a learning curve (scoring.py verifies every checkpoint) the FWER grows further. This is the
  open multiplicity issue (section 9).

**Vanish test labelling.** Consider true causal candidates that pass reproducibility in the CAM-like cells (P6, k 2).
The trigger-action ablation FAILs 6 of 25 in thermal and 6 of 31 in ignition.
* The chance part of the ablated run equals random, but with S = 3 and E = 1 the CI95 upper bound of
  intervened - random exceeds the margin.
* The rule then labels sampling noise as "an effect survives the intervention", i.e. a REJECTED true positive.
* This does not affect size, which only VERIFIED verdicts determine.

## 12. Verdict

**The registered D3 rule holds its nominal error rates under layout-level dependence on real Family A v1 banks.**
Scope: DISC_D3 v2, sha256 4d9d1e05; W = 32; S in {3, 5}; E in {1, 4}; candidate structures M1 and M2.
* The world-cluster x seed bootstrap, with the 80%-of-seeds and 50%-of-worlds rules, keeps P(VERIFIED) at the
  boundary at 0-1.4% for the full rule. That is well under the declared 5% and the effective nominal 2.5%.
* Each component test stays at or below about 2.8% at its own least-favourable boundary.
* The null is never passed.
* Layout clustering is real (11.1), but at the world unit it does not inflate size. The rule is conservative, mainly
  because of the seed and world rules and the conjunction with generalization.

No size correction is needed for the validated scope.

**Not validated by this work**, so any claim resting on one of these is not supported:
1. the learner-level vanish test's own size (P7 infeasible on natural banks);
2. D1 / D2 statistics;
3. the nuisance-set generalization compare at its own boundary;
4. the C6-SCI-3 tester natural mode (N19.6, still disabled per D6-62);
5. Family A v2 and the other families;
6. W other than 32;
7. multiplicity across types, candidates and checkpoints.

**Proposed for the lead** (WS-STAT edits none of the following):
* **Closure.** C6-SCI-3 may be closed for the D3 rule within the scope above, after the independent re-review that
  RECOVERY_DIRECTIVE section 13 and D6-94 require. It stays open for the tester natural mode and for D1 / D2.
* **Multiplicity rule before any natural-condition claim.** Declare the claim family (types x checkpoints x
  candidates) and either Holm across it, or confirm the first VERIFIED (type, checkpoint) on an independent fresh
  block before reporting it. The KM time-to-first-discovery statistic needs the confirmation form.
* **Vanish-test labelling (DISC_D3 change, new DECISION_LOG entry).**
  * FAIL only when CI95 lo(intervened - random) > margin, i.e. survival is demonstrated.
  * INCONCLUSIVE when only the upper bound exceeds the margin.
  * VERIFIED rates are unchanged, so size is unaffected; true positives stop being reported as refuted.
  * Its own size should then be validated on WS-DX's passive_set adversarial worlds, where the null is reachable.
* **Power.** Natural-condition experiments should use W >= 64 and S >= 5, and more than 1 object-path episode for CAM.
  The measured power at W = 32 makes negative results near-uninformative.

## 13. Reproduction (from a clean checkout of c6/stat-1)

```
cd crucible6
export PYTHONPATH=src CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
# tests (19, about 2 min on 4 logical CPUs)
python -m pytest -q -p no:cacheprovider -n 4 tests/test_statval.py
# 1. banks (about 1.3 CPU-h per type; resumable; --shard i/n splits a type's parts)
python -m crucible6.statval bank --out OUT --types intake thermal ignition mixing catalysis
#    each OUT/bank/bank_<type>.npz must match evidence/raw/STAT-C6SCI3-20261209/SHA256SUMS (content: also the
#    manifest's set hashes and summary)
# 2. evaluation (about 0.7 CPU-h per type; resumable; deterministic in (type, cell, index))
python -m crucible6.statval evaluate --out OUT [--types T] [--cells C ...]
python -m crucible6.statval evaluate --out OUT --types thermal --cells G-P1_wait_only L-P1_wait_only --extend thermal/G-P1_wait_only=8000 thermal/L-P1_wait_only=8000
python -m crucible6.statval evaluate --out OUT --types ignition --cells G-P1_wait_only L-P1_wait_only --extend ignition/G-P1_wait_only=8000 ignition/L-P1_wait_only=8000
# 3. report and evidence
python -m crucible6.statval report --out OUT --evidence DIR
```

* To re-run only the evaluation from the committed banks, copy `evidence/raw/STAT-C6SCI3-20261209/bank_*` into
  `OUT/bank/` first.
* Every subsample draws from numpy PCG64 seeded by sha256(`crucible6/statval/v1/<type>/<cell>/<i>`). Its bootstrap
  stream is `crucible6/discovery/verify/disc/statval-v1-<type>-<cell>-<i>/cand/...`.
* The records file holds every subsample's verdict and components for comparison.

**Operational notes.**
1. In the first launch (06:22Z) the chain's idle bash and `timeout` wrappers were not pinned and sat on non-lane CPUs
   for about 1.5 minutes. The python workers were pinned. Everything was relaunched pinned at 06:24Z.
2. The two catalysis evaluation shards computed their plans at different times and duplicated units. They were
   stopped and re-partitioned by cell. Chunks are deterministic and written atomically, so results are unaffected.

## 14. Errata (2026-12-09, after WS-REV's review)

Source: `docs/reviews/REV_C6SCI3.md` on c6/rev-1, 051ffa427 with addendum a7f76a2a3, and the lead's ruling D6-103.
Sections 1-13 are left as written. Each item below states what replaces or qualifies them. No result is recomputed;
the reviewer recomputed all 151 classifications and found 0 mismatches.

**E1. Scope.** This replaces section 12's scope line and every "DISC_D3 v2" / "disc-d3/v2" in sections 1 and 12.

The validated rule and setting:
* **Rule: DISC_D3 v1**, in the D6-94 / D6-102 numbering.
  * Declaration sha256 4d9d1e051ed45e4a4062b16ee66fa1a66aaad1b3b35e20ac6824fd43021a92c8.
  * Its own code string reads "disc-d3/v2 (R1, 2026-12-08)". That string does **not** denote DISC_D3 v2.
  * levels.VERIFIER protocol sha256 e50c1d5fb9f50fb4dc47a212fc0a451da3962b046fb7fcdb9acb0b28a47053af.
* **Family: A v1.** Family ids A-<type>, the gen.disc v1 generators, development seeds of the val and test-novel
  blocks 50000-50511.
* **Design:** W = 32; per-claim size; candidate structures M1 and M2; candidate E in {1, 4} against E = 4 controls.
* **Seeds:** S = 5. S = 3 only where the binding control's seeds behave alike: random, WAIT-only, the replay, or a
  frozen arm whose seeds agree.

The S = 3 narrowing comes from the reviewer's FH4 probe: a binding frozen control with kappa 4 seed heterogeneity at
S = 3.
* It reads 4.05-4.80% at n = 6,000.
* Three intervals straddle 5%: intake 4.80 [4.27, 5.37], ignition 4.63 [4.12, 5.20], catalysis 4.45 [3.94, 5.00].
* At S = 5 the same structure reads 2.50-3.35%.

Not covered:
* DISC_D3 v2 (E1 heat attribution, D6-102) and v3;
* Family A v2 (A2-*, the Phase 3 family per D6-101);
* W other than 32.

Any change to the rule or the family reopens the size question; round 2 is `docs/STAT_C6SCI3_A2.md`.

**E2. Why the rule is conservative.** This replaces section 12's "mainly because of the seed and world rules and the
conjunction with generalization".
* The seed and world rules almost never bind at the boundary. Over 125 cells of the round-1 records, they blocked 7
  of 2,655 subsamples in which the bootstrap component passed (0.26%; reviewer's count).
* Size rests on the CI rule: CI95 lo > margin, a one-sided 2.5% percentile test.
* The full-rule rate sits below the per-component (LFC) rate because of the conjunction:
  * the generalization compare is near its own boundary;
  * the vanish test is noisy;
  * frozen duplicated random.
* The headline figures (0-1.4% for the full rule, at most about 2.8% per component) are model-dependent. They mostly
  reflect boundaries at small x (0.05-0.07, where the Beta seed distribution is very skewed) and controls whose seeds
  behave alike.
* The size the rule guarantees at S = 3 is closer to the declared 5% than to these figures (E1, FH4).
* On this evidence, relaxing the seed or world rule would not raise the size; relaxing the CI rule to the declared 5%
  would.

**E3. Extension wording (11.2).**
* Replace "This was a post-hoc diagnostic; it changes no classification" with:
  * The extension was outside the pre-specified rule: section 7 extends only an UNRESOLVED primary cell.
  * It changes no primary classification.
  * It changed the secondary 3.75% statement of thermal G-P1 WAIT-only from UNRESOLVED (n 2,000: 3.25 [2.52, 4.12])
    to HOLDS (n 8,000: 2.60 [2.26, 2.97]).
  * On its 6,000 fresh subsamples alone that cell reads 2.38% [2.01, 2.80], which also HOLDS.
* Replace "The WAIT-only test therefore runs at about its effective nominal level, not above it" with: the WAIT-only
  test runs at or slightly above the effective nominal 2.5% (ignition L-P1 2.81% [2.46, 3.20]), inside the 3.75%
  tolerance.
* In the worst-LFC table, the ignition row: at n 2,000 the worst cell was G-P1 WAIT-only, 2.80 [2.12, 3.62]. At
  n 8,000 it is L-P1 WAIT-only, 2.81 [2.46, 3.20].

**E4. Infeasible cells (11.2).** "Pre-specified handling" overstates what the text says.
* The pre-specification text (section 5) covered only a target with x > 1.
* The cells actually skipped were excluded by `report.py` logic fixed at 737b31e07, before any run, not by the text:
  * P7, where the target is unreachable at sitter share 0.5 (objective -0.10);
  * ignition P3-P6 at k = 0, where the candidate at x = 0 already exceeds every control by 0.0003.
* Thermal and ignition therefore read: VALIDATED for M1 / M2; M3 not constructible on natural banks.

**E5. The frozen control.** Frozen = the random table is a modelling assumption.
* It is neutral in the full-rule cells: the joint random-and-frozen LFC pass equals the random pass within 0.05
  points.
* It is **not** conservative for Phase 2's frozen control: the learner's own initial weights, with their own seeds,
  E = 1 for CAM, possibly binding and seed-heterogeneous.
* That structure is covered only by the reviewer's post-hoc probes F6, FHh, FH5, FH1 and FH4 (REV_C6SCI3.md;
  `rev_c6sci3_evidence/probes.json`). They are adopted here as a documented post-hoc supplement, with S = 3 narrowed
  as in E1.
* Round 2 pre-registers frozen-heterogeneity cells in WS-STAT's own harness (STAT_C6SCI3_A2.md, amendment R1).

**E6. Omissions.**
* The power table omitted P2: 2.6-5.4% at k = 2.
* The "Run" paragraph names the evaluation code. results.json was written by the report code of 888143d46, which adds
  column alignment and Clopper-Pearson through beta quantiles, both tested.
* Non-random binding controls in stress and bank cells: ignition T-up P1 / P4 (WAIT-only), ignition H1 P4 and thermal
  T-down P4 (the replay).
* The NR cell ran only for P1, whose size is 0, so it shows nothing about sampling without replacement.

**E7. Use.** Per D6-103, natural-condition claims under this validation are per-claim only until the multiplicity
rule is ruled on (round 2). Phase 3 requires S >= 5.
