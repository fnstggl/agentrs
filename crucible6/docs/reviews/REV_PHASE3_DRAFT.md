# Early adversarial review: Phase 3 preregistration DRAFT (WS-P3, `c6/p3-1` 9ab2a664e)

Reviewer: WS-REV (independent; did not write the draft, the estimator, the verifier or the statistics it cites).
Date: 2026-12-09. Scope: `crucible6/docs/PHASE3_PREREG_DRAFT.md` and `crucible6/experiments/discovery/phase3/estimate.py`.
Context read:
* DECISION_LOG D6-88 to D6-105;
* PHASE2_PILOT.md and REV_PHASE2_PILOT.md;
* DISCOVERY_PROTOCOL 8.7-8.10, 9 and 13 (O1, O2); WS-DX E2 is c6/dx-2 1adb878b5, being merged as D6-106;
* STAT_C6SCI3.md, REV_C6SCI3.md, and STAT_C6SCI3_A2.md (c6/stat-1 9f9a97036);
* the registry validator and the L4-T sealing scripts.

The sealed directory was not opened. I re-litigate none of the lead's rulings (a)-(e); I only check the draft's
consistency with them.

Reviewer evidence is in `docs/reviews/rev_phase3_evidence/`:
* one probe script and its per-cell results;
* 0.58 CPU-h, run on lanes 34-35,90-91 and then 30-31,86-87, re-pinned in place when the lead moved the lane.

## Overall verdict: NEEDS REVISION before it can be finalised

The design is careful and mostly sound:
* the sealing order;
* untuned-for-all;
* B_common;
* E = 4 for every arm;
* the post-hoc evaluation;
* the would-not-show table;
* the explicit slots.

It already designs out most of what the Phase 2 review found. Two statistical defects would, however, let the
registered result say something the data do not support. Both must be fixed in the text before the slots are filled.

1. **Confirmation on a fresh world block with the same checkpoints is not independent of the discovery.** The draft's
   bound on a false confirmed discovery (5 x 4 x alpha^2, section 5.3 option C) assumes independence. I measured the
   dependence at the registered design (W = 64, S = 5, E = 4) with WS-STAT's own candidate models, on the A v1 banks
   of intake, mixing and catalysis; A v2 re-exports these three types unchanged.
   * When seeds are heterogeneous (kappa 4), a false discovery is confirmed in **72-86%** of cases. P(false confirmed)
     is **0.8-1.1% per claim**, against the 0.01-0.02% that independence implies.
   * When the binding frozen control has seed heterogeneity (FH), the per-claim discovery size is already **3.3-3.8%**,
     and 82-85% of those are confirmed. P(false confirmed) is **2.8-3.1% per claim**.
   * With homogeneous seeds the confirmation behaves as independent: 0 of 28 false discoveries were confirmed.

   Confirmation on fresh worlds protects against world-level luck, not against seed-level luck. WS-STAT round 2's
   "Confirm" rule draws fresh candidate seeds, so it would not measure this either.
2. **The NO DIFFERENT rule (TOST at +-0.05 on the log-axis AUC) can declare equivalence when one arm learns late and
   the other does not.** A gain that appears only at 3e6 enters the AUC with weight 0.1615.
   * With the draft's own provisional precision for A2-intake (CI95 half-width 0.026-0.048), one arm can gain
     **0.06-0.17 more than the other at 3e6, and only there**, and still be declared NO DIFFERENT.
   * The upper end of that range is the verifier's MDE.
   * Outcome O4 would then report "both learn, at rates indistinguishable".

   Phase 2 found no learning by 1e6, so late learning is the most plausible way any learning shows up at all.

There are also four consistency gaps with the lead's rulings, two cut-order problems and several registry-entry gaps
(table below). None needs new data. All of it needs text changes and two additions to WS-STAT's round-2 cells.

## Verdict per item

| # | item | verdict | evidence in one line |
|---|---|---|---|
| 1 | Does the design answer Gate 3, and nothing more? | CONFIRMED, with two wording PROBLEMS | It answers "faster / slower / no different learning progress at equal experience up to 3e6" for CAM-baseline 6.0 vs three untuned competitors, confirmatory on A2-intake only. Section 0 and the registry hypothesis still say "per type / for each type" (ruling c). NO DIFFERENT with NEITHER-LEARNS is a floor result, and it is not labelled as "Gate 3 not answered". |
| 2 | Estimands and decision rules | PROBLEM | The gain over the arm's own init, the fixed log-trapezoid weights (checked: 0.1615 / 0.3385), interval censoring and NOT ESTIMABLE are sound and pre-declared. But TOST on the AUC accepts late-learning differences up to 0.06-0.17. The O4 text misreports one-arm learning. The common-random-numbers assumption for the gain conflicts with how the D3 frozen control is keyed. |
| 3 | Statistics | PROBLEM | The bootstrap is valid in structure: worlds shared because the arms run on the same F_t, seeds per arm because seeds are independent runs. Its known biases (seed variance x 4/5; crossed-design interaction counted about twice) need the size check, which the draft requests. **Missing before registration:** (i) confirmation FWER with shared seeds (probe above); (ii) NO DIFFERENT under late-learning profiles; (iii) contrast power under learning, not under Phase 2's null-like variance. |
| 4 | Sealing and isolation | CONFIRMED in design; two rulings needed | Committing the salts before any run and minting after training is sound and stricter than L4-T. The public region partition does not matter for learners trained from scratch with no Family A tuning. Replacing L4-T's refusal is sound if the launcher also refuses once a mint receipt exists. O1's "minted at registration time" needs amending. O2 needs an explicit ruling: CAM's vendored code runs in-process in the verifier, which holds the mechanism records. |
| 5 | Feasibility | CONFIRMED with PROBLEMS in the cut order | The estimator reproduces 428 / 339 / 939 CPU-h. CAM training (16.7 h at 2 CPUs) is the critical path. Disk is 9.3 GB against about 9 GB usable, so the Phase 2 archive is a hard prerequisite. Cut step 4 (CAM E 4 -> 2) contradicts ruling (e). Step 5 changes the primary estimand's weights. Step 6 makes the primary question unanswerable. |
| 6 | Does the registry entry encode the decision rules? | PROBLEM | It encodes the formula, verdicts, families, trip-wire and instrument rule. A registry-only reader would still lack: the p-value / TOST definitions; that NO DIFFERENT + NEITHER-LEARNS is not an answer; the units of the equivalence margin; mandatory confirmation (it still offers "Holm across the claim family vs confirmation", against ruling b). The cut order sits inside the registered entry. |
| 7 | Phase 2 findings designed out? | Mostly CONFIRMED; one not | Designed out: tuning asymmetry, budget asymmetry, body-heat attribution (v3), world reuse (sealed), smoke runs, in-process evaluation, the fused-path spy test, memorisation (1,024 pool, start-moved), power stated, CAM labelling. Not designed out: the S-small seed-variance problem, which reappears as the confirmation dependence (item 3). |
| (a)-(e) | Consistency with the lead's rulings | (a) CONFIRMED; (b) PROBLEM; (c) wording PROBLEM; (d) CONFIRMED; (e) PROBLEM | See "Rulings" below. |

## Evidence

### Rulings (a)-(e)

* **(a) Arm-level discovery time.** CONFIRMED. Section 1.3 defines T_VER per (arm, type) on the claim grid,
  interval-censored at B_common, never bootstrapped. Section 9 item 1 explains why a per-seed Kaplan-Meier is not
  computable. Follow-up: DISCOVERY_PROTOCOL section 9 still defines a per-seed Kaplan-Meier and needs an amendment.
* **(b) Confirmation mandatory; Holm across the contrast family.** PROBLEM.
  * The contrasts are consistent: Holm over 3 in F1 and over 12 in F2, for each test kind.
  * Discovery claims are not. Section 5.3 still presents option A, Holm across the claim family with confirmation
    optional (section 9 item 3), and the registry's `multiplicity` slot still reads "Holm across the declared claim
    family vs confirmation".
  * Under (b), confirmation is required, so option A must go.
  * Option B confirms only the arm's first claim and reports the other types as "not assessed". That fits "every
    discovery claim is confirmed" only if at most one claim is ever made, which defeats the per-type T_VER.
  * Option C, the draft's default, is the one consistent with (b), provided its error bound is corrected (item 3).
* **(c) CAM-baseline's confirmatory family is A2-intake only.** The F1 / F2 split and the section 1.7 labels comply.
  The wording does not:
  * section 0's question row reads "per Family A v2 type: does CAM-baseline ... learn faster";
  * the registry `hypothesis` reads "for each Family A v2 mechanism type ... Headline type: A2-intake".

  Both should say that the confirmatory question is A2-intake, and that the other four types are reported as
  objective-limited.
* **(d) Untuned for all.** CONFIRMED. Section 2.2 and the registry: wm_dreamer on `DreamerHParams()`; the weaker
  wm_dreamer is stated as a limitation (2.2, 9.5); PHASE2_HP survives only as an optional, never-contrasted arm.
* **(e) E = 4 for every arm.** PROBLEM. Sections 4.1, 4.2 and the registry comply. But cut step 4 ("CAM D3 episodes
  per world 4 -> 2") contradicts (e), and it would also make the CAM-vs-X contrast asymmetric, since CAM's y would be
  noisier than X's. It must be removed from the cut order and from the registry's `cut_order_before_registration`.

### 1. Gate 3 coverage and claims

* The registered question matches Gate 3 within a stated scope: CAM-baseline 6.0, untuned; three untuned
  competitors; Family A v2; the intake signal; B_common 3e6; Track A. The "does_not_establish" list and the
  would-NOT-show column are unusually complete.
* "Faster" here means more cumulative caused-rate gain over the log-experience axis. It is not time-to-threshold;
  that is the key secondary. The draft states this (1.4) and flags disagreements as O7. Acceptable.
* **Floor results are not answers.** Section 1.9's own expectation (E2) is NO DIFFERENT with NEITHER-LEARNS, or
  INCONCLUSIVE, on A2-intake.
  * On mixing and catalysis the provisional TOST power at a true delta of 0 is 1.00, because nothing moves off the
    floor (estimate.py), so NO DIFFERENT is almost guaranteed there.
  * "CAM learns no differently from PPO" would then be literally true and substantively empty.
  * O3 says what such a result "would NOT show", but nothing stops the headline from reading "NO DIFFERENT".
  * **Required:** when NEITHER-LEARNS holds, the headline verdict is reported as "NOT ANSWERED: neither arm learns
    within B_common", with the TOST result as a footnote. This goes in the outcome table and in the registry.

### 2. Estimands and decision rules

* **The gain over each arm's own initial weights** is right for a learning question: untrained CAM and untrained
  PPO-RNN differ in chance behaviour.
  * Note: A = sum_k lambda_k y_k - y_0, so a noisy y_0 enters every checkpoint's gain with coefficient 1.
  * The draft relies on common random numbers across checkpoints (4.1). In the existing driver the D3 candidate arm's
    key tag carries the checkpoint (Phase 2 `cmd_score`: `tag=f"{arm}@{budget}"`), and the frozen control has its
    own tag. Under the current code, then, y_k and y_0 share no keys.
  * If the build gives the D3 frozen control the candidate's keys to obtain CRN, the D3 frozen-control comparison
    changes from the calibrated (independent-key) setting.
  * **Required:** state whether y_0 for the gain is the D3 frozen-control table, with its own keys, or a separate
    CRN evaluation. Then put that one choice in the protocol module.
* **The log-axis weights** are the trapezoid on log10 n over 1e5..3e6; I verified (0.1615, 0.3385, 0.3385, 0.1615).
  They are fixed before data, and they are not tuned to any outcome I can see. They do put two thirds of the weight
  on 3e5-1e6, which is where Phase 2 saw nothing.
* **TOST with a +-0.05 margin.** Units: the margin is in caused-rate units, the same as the D3 margin, which is
  commensurate. The question's premise of "a return contrast" does not apply: the primary contrast is on the caused
  rate.
  * **The defect.** In AUC units the margin is lenient for differences that appear late. A difference d present only
    at 3e6 gives delta = 0.1615 d. NO DIFFERENT needs the CI90 of delta inside +-0.05.
  * With the draft's provisional A2-intake CI95 half-widths (0.026-0.048, i.e. CI90 0.022-0.040), d up to 0.17 /
    0.15 / 0.10 / 0.06 passes, for half-widths of 0.026 / 0.031 / 0.041 / 0.048.
  * For a difference at 1e6 and 3e6 only, the limit is 0.02-0.06.
  * Such an arm could be VERIFIED at 3e6 (excess 0.15 is the MDE) while the primary says NO DIFFERENT, and O4 would
    read "both learn, at rates indistinguishable".
  * **Required:** NO DIFFERENT must also require equivalence of the level contrast at every claim checkpoint, by an
    intersection of TOSTs with the same margin (cheap: the same bootstrap). At minimum, require it at B_common.
  * O4 must require that *both* arms learn, and say "rates indistinguishable" only then.
* **The 4-of-5 seed agreement.** It compares each CAM seed's AUC with X's grand mean, ignoring X's seed spread.
  Round 1 showed such heuristic rules rarely bind. It guards against a one-seed difference, as stated, so it is
  harmless; keep it. NO DIFFERENT has no seed rule; that is acceptable.
* **The Holm families.** F1 (3) and F2 (12), run separately for p_two and p_TOST, are consistent with ruling (b). The
  directional verdict uses a Holm-adjusted p but an unadjusted CI95. The two agree in direction, so this is
  acceptable; say so.
* **Interval censoring and the restricted log-time secondary.** These are sound. NOT ESTIMABLE when both point
  estimates are censored follows the D6-97 precedent.
  * tau uses the excess over random, not the gain over init, so it can disagree with the primary. That is declared
    (O7).
  * m* is slotted as "the MDE at W 64, S 5, E 4". WS-DX E2 measured 0.15 at **32** worlds per set with homogeneous
    seeds, so the slot is not filled by E2 alone (see "Slots" below).
* **Forking paths.** I found no choice that looks tuned to an outcome. Every threshold is fixed in the text, and the
  contrast code is part of the pre-registration build (protocol sha). The one choice that leans toward the expected
  result is the AUC-unit equivalence margin (above). It makes the pre-declared expectation E2 more likely, which is
  a further reason to fix it.

### 3. Statistics

* **The bootstrap's structure is right.** `hierarchical_replicates` with one world draw for both arms is valid
  because both arms are scored on the same F_t (world effects are shared and partly cancel). Resampling seeds per arm
  is valid because the arms' seeds are independent runs.
* **Its known biases are not validated:**
  * percentile intervals over S = 5 seeds see about 4/5 of the seed variance: too narrow;
  * resampling both factors of a crossed seed x world design counts the interaction about twice: too wide.

  The net effect depends on the variance composition, hence the size check the draft requests (5.4). Add to it a
  scenario with kappa 4 seeds.
* **Confirmation dependence (my probe).** Script: `rev_phase3_evidence/p3_confirm_dep.py`.
  * Setup: WS-STAT's statval M2 candidate on the committed A v1 banks; W = 64, S = 5, E = 4; least-favourable boundary
    of the binding control.
  * The checkpoints' seed rates are shared by the discovery and the confirmation block. Worlds, episodes and
    bootstrap streams are independent.
  * 6,000 families per cell. "Discovery" and "confirmation" are the binding control's LFC pass.

  | type | cell | P(discovery) | P(confirm given discovery) | P(false confirmed) | under independence |
  |---|---|---|---|---|---|
  | intake | homogeneous seeds | 0.18% | 0/11 | 0.00% | 0.000% |
  | intake | kappa 4 | 1.08% [0.84, 1.38] | 47/65 = 0.72 | 0.78% [0.58, 1.04] | 0.012% |
  | intake | FH: binding frozen, kappa 4 | 3.80% [3.33, 4.32] | 187/228 = 0.82 | 3.12% [2.69, 3.59] | 0.144% |
  | mixing | homogeneous seeds | 0.08% | 0/5 | 0.00% | 0.000% |
  | mixing | kappa 4 | 1.23% [0.97, 1.55] | 64/74 = 0.86 | 1.07% [0.82, 1.36] | 0.015% |
  | mixing | FH | 3.32% [2.88, 3.80] | 169/199 = 0.85 | 2.82% [2.41, 3.27] | 0.110% |
  | catalysis | homogeneous seeds | 0.20% | 0/12 | 0.00% | 0.000% |
  | catalysis | kappa 4 | 1.20% [0.94, 1.51] | 58/72 = 0.81 | 0.97% [0.73, 1.25] | 0.014% |
  | catalysis | FH | 3.52% [3.06, 4.01] | 175/211 = 0.83 | 2.92% [2.51, 3.37] | 0.124% |

  Reading:
  * A false positive driven by seed-level heterogeneity (the candidate's own, or that of a binding frozen control)
    survives re-verification on fresh worlds 72-86% of the time.
  * Option C's analytic bound (per learner <= 0.05 at alpha 0.05, <= 0.016 at 2.8%) is therefore **not valid**. Per
    claim, the false-confirmed rate is about 1-3% at the boundary, and a learner has 20 claims.
  * The FH per-claim size at W = 64 (3.3-3.8%) is also higher than round 1's W = 32 / S = 5 value (2.5-3.35%). More
    worlds make seed variance dominate, and S = 5 still under-resamples it.
* **What is still missing before registration**, beyond the contrast-bootstrap size check the draft lists:
  1. **The confirmation rule's family-wise error with shared seeds.** STAT_C6SCI3_A2 section 8's "Confirm" uses fresh
     candidate draws, i.e. new seeds. It must share the candidate's and the frozen control's seed rates between
     discovery and confirmation, as Phase 3's confirmation does. Add the option-C per-type form (WS-STAT, small; the
     probe script shows how).
  2. **NO DIFFERENT under late-learning profiles:** one arm's gain only at 3e6 or only at 1e6-3e6. Check
     P(NO DIFFERENT) at gains of 0.05-0.15, with and without the checkpoint-wise TOST fix.
  3. **Contrast power under learning.** The provisional half-widths come from Phase 2 at 1e6, where nobody learned:
     null-like variance, so optimistic for any scenario with learning and seed heterogeneity.
  4. **D3 power and m* at W = 64 with seed heterogeneity.** This is a slot. E2's MDE of 0.15 is at W = 32 with
     homogeneous seeds.
* **Fixing the confirmation (proposals for the lead; ruling (b) itself stands):**
  * (i) **Seed-independent confirmation.** Re-train the confirming arm with 5 fresh seeds to the claimed checkpoint,
    then verify on F'_t / N'_t. One fresh-seed training per arm serves every type. The worst case for CAM is about
    +255 CPU-h, triggered only by a discovery.
  * (ii) Keep the world-block confirmation, and state the residual seed-level error measured by WS-STAT, with an
    upper bound on per-learner FWER in the registry. A discovery claim then carries that number.
  * (iii) Add a seed-level gate to the discovery stage, e.g. all 5 seeds positive against the frozen control (paired).
    Its operating characteristics need WS-STAT.

  (i) is the only option that makes the confirmation independent in the sense the draft's bound assumes.

### 4. Sealing and isolation (from code and documents only)

* **Commit salts before any run, mint after training.**
  * The commitment sha256(prefix/role/ + 256-bit salt) is hiding and binding.
  * The deterministic seed rule makes every minted set reproducible from the committed salt.
  * Minting after training means no evaluation world exists while a learner runs.
  * Git order (salt commitments, then checkpoint SHA256SUMS, then mint, then scoring) is the tamper evidence (D6-89 F2).
  * Residual: the eval salt sits in the sealed directory during training, and isolation is procedural (root). With
    fixed code, no tuning, no early stopping and no interim look, early knowledge of the salt has no adaptive use.
  * Sound.
* **Public region partition (test-novel = region B under the public development salt id).** For learners trained from
  scratch on region-A worlds, with zero Family A tuning, the partition is unusable. It matters only for what "novel"
  means: novel to the learner, not to the experimenters, who calibrated A v2 and the verifier knowing region B. Not
  sealing it is acceptable. The registry should say "novel to the learner".
* **Replacing L4-T's refusal.**
  * L4-T's learner-side scripts refused while the sealed directory existed (`l4_seal.py` isolation note). Phase 3
    cannot do this, because salts exist from registration onward.
  * The replacement is: refuse on salt-like variables or Phase 3 evaluation pool files; `mint` refuses while training
    lives; a static import test. This is sound.
  * But L4-T-style minting uses `cache_dir=None`, so there may be no pool file to detect. The launcher should refuse
    when the **mint receipt** exists (it is in the sealed directory, as in `l4_seal.py`).
  * Any post-mint training run is detectable anyway: its checkpoints are absent from the committed SHA256SUMS.
* **DISCOVERY_PROTOCOL O1** says sets are "minted only by an evaluator script at registration time". The draft mints
  after training, which is stricter. O1 needs a one-line amendment by the lead.
* **O2 (jailed verifier) needs an explicit ruling.** It is "an open item before confirmatory claims that need it", and
  Phase 3 is confirmatory.
  * The concrete exposure: CAM runs on the object path, so its vendored code executes inside the verifier process,
    which holds the mechanism records, the world states and the sealed sets.
  * Fused arms are jitted functions of copied params.
  * The threat is accidental leakage, not an adversarial learner: the code is vendored, VENDOR.json is verified at
    import, and the checkpoints are re-hashed.
  * My recommendation: the lead rules procedural isolation acceptable for Phase 3, recording that exposure and the
    controls in the registry's `sealing.isolation` field.

### 5. Feasibility

* **The estimator** (run from an extracted copy under the lane) reproduces section 4's tables: 428 / 339 expected,
  939 / 851 upper, and the wall-clock rows.
  * CAM's 17 CPU-h per 1e6 includes Phase 2's in-process evaluation (about 16% of wall), so it is conservative for
    Phase 3, which evaluates nothing in-process.
  * CAM D3 at 74 CPU-h follows from 655,360 object-path decisions per claim at 4.5 CPU-h per 1e6, plus cached init
    tables.
* **The critical path** is CAM training at 50 transitions/s per 2-CPU run: 16.7 h, 10 CPUs for 5 seeds.
* **Disk:** 9.3 GB of kept checkpoints against about 9 GB usable. Archiving Phase 2's CAM checkpoints first (item 13
  of section 7) is a hard prerequisite, not an option. cam60's checkpoints now add to Phase 2's tree.
* **Cut order:**
  * Steps 1-3 do no harm to the primary question.
  * **Step 4** contradicts ruling (e). Remove it.
  * **Step 5** (drop 3e5) saves 12 CPU-h but changes the primary estimand (lambda becomes the 3-point trapezoid) and
    T_VER's resolution. Remove it, or pre-declare the 3-point lambda.
  * **Step 6** (B_common 1e6) repeats the pilot's budget, where nothing learned. It makes the floor outcome near
    certain and the primary question unanswerable. Replace it with "not registered until compute allows 3e6".
  * Cheaper cuts that leave the primary intact:
    * PPO's 1e7 extension to 3e6 (about 9 CPU-h);
    * familiar and start-moved evaluation at g0..g4 only;
    * CAM at the packed rate from the start (-89 CPU-h).
* **Contingency:** if confirmation must use fresh seeds (3(i)), reserve up to about +255 CPU-h for CAM, triggered only
  by a discovery.

### 6. The would-be registry entry

The entry validates (section 8.1) and encodes:
* the estimator formula and lambda;
* the four verdicts and the families;
* NEITHER-LEARNS, the trip-wire and the instrument rule;
* the claim family;
* scope and does-not-establish.

A reader of the registry alone could still misreport the result, because:
1. **NO DIFFERENT + NEITHER-LEARNS** is only "annotation". Nothing says such a result does not answer the Gate 3
   question (see 1).
2. **The p-values.** p_two, p_TOST and the one-sided bootstrap p definitions are not in the entry, only in the draft
   (the protocol sha binds the module, but not readably). Add them to `statistics.decision`.
3. **Margin units.** `equivalence_margin: 0.05` has no units. Write "caused-rate gain averaged over log10 experience
   (AUC units)", plus the checkpoint-wise condition once adopted.
4. **Multiplicity** still frames Holm vs confirmation. Under ruling (b) it must state mandatory confirmation, its
   form, and its measured residual error.
5. **`cut_order_before_registration`** belongs in the draft, not in the registered entry. The registered entry should
   carry the post-cut design only, so that nobody can read the list as permission to cut later.
6. **The hypothesis** names every type (ruling c, above). **The F2 verdicts** should be named "reported,
   objective-limited, not confirmatory" inside `statistics.decision.families`.
7. **The tau secondary's** equivalence bound (+-0.5 decades) is missing.

### 7. Phase 2 findings, designed out or not

| Phase 2 finding (REV_PHASE2_PILOT) | Phase 3 draft |
|---|---|
| tuning asymmetry (wm_dreamer on this family) | designed out: untuned for all |
| PPO 1e7 vs 1e6 | designed out: B_common 3e6; extensions descriptive |
| body heat credited as "caused" (ppo_icm) | designed out: A v2 plus DISC_D3 v3 attribution; the vanish relabel |
| D3 worlds reused from development | designed out: sealed blocks minted after training |
| power unstated; "0 discoveries" weak | designed out: provisional power, frozen-evaluation upper bounds as the negative evidence, slots |
| smoke runs under the experiment id; deletion without hashes | designed out (6.5) |
| criteria code committed after the first runs | designed out: build and protocol sha before registration |
| in-process evaluation beside mechanism records | designed out: post hoc only |
| fused-path input spy test missing | added to the build |
| memorisation on 200 worlds | addressed: 1,024 pool plus the start-moved set |
| CAM labelling and pooling | designed out |
| S = 3 seed-variance under-resampling; borderline single passes | **partly**: S = 5 and a single primary AUC remove the multiple looks for the contrast. The seed-variance problem reappears in the confirmation (3) and in FH size at W = 64. |

### Slots that WS-DX E2 now fills, and what stays open

* `[[SLOT: v3 sha]]` = 0c94adfdb7b40c145bb141c3015f7a49f3214b3761111a082755218027f934df (DISCOVERY_PROTOCOL 8.10; D6-106 when
  merged).
* The A2-thermal reference: reference v2 VERIFIED on A2-thermal and A2-ignition (fresh 6500-6531) and 4/4 per type at
  7000-7127. The instrument rule of section 5.1 is satisfied for all five types.
* v3 FPR on A v2: 0/220 [0, 0.017]. Power: weak p30 20/20; p15 not detected on thermal or ignition (excess
  0.06-0.07). The model MDE is 0.15 for every type, **at 32 worlds per set, 5 seeds, E = 4, homogeneous seeds**.
* Still open:
  * m* and D3 power at the registered W = 64 with seed heterogeneity (WS-STAT round 2: A4 k 2/4);
  * the size in scope;
  * multiplicity, now with the shared-seed requirement above;
  * the contrast check, including the two scenarios added here;
  * cam60.

## Required changes before registration

1. **Confirmation (ruling b).**
   * Drop option A from 5.3, 9.3 and the registry.
   * Adopt the per-type confirmation (option C).
   * Replace its analytic independence bound with WS-STAT's measured FWER under shared seed and frozen-control rates.
   * Choose between fresh-seed confirmation (3(i)) and a declared residual seed-level error (3(ii)).
2. **NO DIFFERENT.**
   * Add the checkpoint-wise TOST, or at least the B_common level TOST, as a necessary condition.
   * Fix O4 to require that both arms learn.
   * Report NO DIFFERENT + NEITHER-LEARNS as "NOT ANSWERED (floor)".
3. **Cut order.**
   * Remove step 4 (ruling e).
   * Remove step 5, or pre-declare the 3-point lambda.
   * Replace step 6 with "not registered until compute allows B_common 3e6".
   * Move the cut list out of the registry entry.
4. **The gain's baseline y_0.** Specify which table it is (D3 frozen control vs a CRN evaluation) and the key tags.
   Keep the D3 frozen-control keying as calibrated.
5. **Wording for ruling (c):** section 0's question row and the registry hypothesis; F2 named "reported,
   objective-limited, not confirmatory".
6. **Registry completeness:** p-value and TOST definitions, margin units, the tau equivalence bound, the mandatory
   confirmation text.
7. **WS-STAT additions** (with the contrast-size check already requested):
   * confirmation with shared seed rates (and frozen-control rates);
   * NO DIFFERENT under late-learning profiles;
   * a contrast-size scenario with kappa 4.
8. **Rulings:**
   * O2: a procedural-isolation ruling, naming CAM's in-process exposure;
   * O1: an amendment allowing minting after training;
   * the launcher refuses on the mint receipt;
   * DISCOVERY_PROTOCOL section 9: arm-level discovery time (ruling a).

## Nice to have

* Report the linear-axis AUC and the level contrast at every claim checkpoint beside the primary, as secondaries.
  They make late-learning cases visible.
* The registry `sealing` field: "region partition public; novelty is to the learner".
* State in 1.4 that the Holm-adjusted p and the unadjusted CI95 must agree in direction.
* Fill the provisional contrast power from a learning scenario (e.g. WS-STAT's M2 at k 2 on A v2 banks), not only from
  Phase 2's null-like variance.

## Reproduction

```
cd crucible6
taskset -c <lane> python -I docs/reviews/rev_phase3_evidence/p3_confirm_dep.py \
    evidence/raw/STAT-C6SCI3-20261209 src <OUT> i/4 6000      # i = 0..3; 9 cells; 0.58 CPU-h in total
```

Per-cell results are in `rev_phase3_evidence/results/` (JSON). The estimator was run from `git archive origin/c6/p3-1`
under the lane, unchanged.
