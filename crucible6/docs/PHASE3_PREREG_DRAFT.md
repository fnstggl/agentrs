# DRAFT — NOT REGISTERED

# Phase 3 preregistration draft: the confirmatory elementary-discovery comparison (Gate 3)

**Status: DRAFT, revision 6. Nothing here is registered and nothing has been run.** No world was minted, no salt was
generated, no learner was trained and `docs/EXPERIMENT_REGISTRY.json` is unchanged. Inputs that are still being produced
are marked slots, `[[SLOT: name — filled by <source>]]` (index in section 10). The draft becomes a registration only
through the order in section 6.7: slots filled, independent review, lead's DECISION_LOG entry, registry commit.

* Author: WS-P3, branch `c6/p3-1`.
  * Revision 1: 9ab2a664e.
  * Revision 2: 2bc80ab76 (WS-REV's draft review and D6-106).
  * Revision 3: 2af709698 (D6-108, the D6-109 rulings).
  * Revision 4: d908af695 (WS-STAT round 5; D6-110).
  * Revision 6: this file, after merging origin/feat 4bced69aa (D6-110 to D6-112). It fixes the four text items of
    WS-REV2's closure check (`docs/reviews/REV_PHASE3_FINAL_CLOSURE.md`, origin/c6/rev-2 445a3d682: "CLOSED on the
    code; NOT CLOSED on four text items") and reflects the final build, WS-P3B round 4 (origin/c6/p3b-1 ae82fbd7b,
    PHASE3_BUILD sections 10-11). Text only.
  * Revision 5: 58ecf826c. It implemented WS-REV2's final pre-registration review
    (`docs/reviews/REV_PHASE3_FINAL.md`, origin/c6/rev-2 e01c8f657, "READY WITH CONDITIONS") and the lead's rulings
    on it (D6-111, relayed; not yet in the log at writing). It cites WS-STAT round 6's bank-based bimodal-seed
    disclosure (`docs/STAT_PHASE3_R6.md`, origin/c6/stat-1 6a037bd72, merged into c6/p3-1). origin/feat was
    unchanged since revision 4 (90e3b3341).
* Revision 6 (11.0) adds the D6-111 incomplete-run ruling as coded, corrects build statements that lag round 4,
  updates the prerequisites and section 9.2, and adopts the confirmation-branch disk rule with measured figures.
* Revision 5 (11.0b) restated FASTER / SLOWER as a distributional claim (R1), dropped the shape-sensitive label (R2),
  adds the O2-evidence slot and registration order (R5), completes the registry (R6), fixes stale text (R8) and updates
  the prerequisites (R9, R10).
* Revision 4 filled WS-STAT round 5's slots (m*, D3 size, confirmation and the end-to-end operating characteristics at
  S = 6).
* Revision 3 brought in:
  * DECISION_LOG D6-106 to D6-108, and the lead's rulings relayed for D6-109 (not yet in the log at writing);
  * WS-STAT round 3 (`docs/STAT_PHASE3_CONTRASTS.md`) and round 4 (`docs/STAT_PHASE3_R4.md`), both at
    origin/c6/stat-1 04534fd26;
  * WS-REV's build review (`docs/reviews/REV_PHASE3_BUILD.md`, origin/c6/rev-1 cd7c88f5a);
  * the build (`docs/PHASE3_BUILD.md`, WS-P3B).

  Section 11 lists every change.
* Governing text: RECOVERY_DIRECTIVE section 22, Gate 3 ("Complete preregistered comparative experiments using
  independently sealed worlds. Determine whether CAM learns faster, slower or no differently from competing
  architectures."), sections 6, 13, 14 and 21; DECISION_LOG D6-88 to D6-112.
* Companion script: `experiments/discovery/phase3/estimate.py`. It computes the compute plan and the exact properties
  of the seed-level tests by enumeration, and quotes the validation numbers. It uses the standard library only and runs
  in under a second.
* The sealed directory was never opened. Sealing is described from code and documents only.

## 0. The design in one table

| item | draft choice | where |
|---|---|---|
| confirmatory question | on **A2-intake only**, at equal active-transition experience up to 3e6: do the per-seed learning-progress outcomes of CAM-baseline (adapter 6.0, as vendored, untuned) and of each of recurrent PPO, wm_dreamer and ppo_icm (untuned) come from different distributions (FASTER / SLOWER, with the direction given by the mean difference), or do the arms agree within +-0.05 at every checkpoint (NO DIFFERENT)? FASTER / SLOWER is a **distributional** claim, not a claim about mean learning speed with a stated error bound (1.4.5). Thermal, ignition, mixing and catalysis are reported, descriptive and objective-limited, never confirmatory | 1.1, 1.7 |
| discovery readout | per type and arm: time to first VERIFIED D3 (DISC_D3 v3) on a 4-point claim grid (1e5, 3e5, 1e6, 3e6), interval-censored. A claim stands only if the arm, **re-trained from scratch with 6 fresh seeds**, is VERIFIED at the same checkpoint on an independent sealed confirmation block | 1.3 |
| primary contrast | **exact two-sided permutation test over seeds** (all C(12, 6) = 924 splits) on per-seed log-axis AUC gain over the arm's own initial weights; Holm within the family | 1.4 |
| verdicts | FASTER / SLOWER = the arms' per-seed outcome distributions differ (exact permutation test, valid at 5%; Holm), direction by the mean difference, with the permutation-inverted CI as an agreement condition only; NO DIFFERENT = seed-level permutation TOST at +-0.05 on the AUC and at every claim checkpoint; **NOT ANSWERED (floor)** unless some arm learns detectably (seed-level sign-flip p < 0.05 AND gain >= the per-type m*); else INCONCLUSIVE | 1.4 |
| families | F1 (A2-intake, CAM vs 3 competitors; Holm over 3) is the ONLY confirmatory family. F2 (the other four types x 3; Holm over 12) is descriptive and objective-limited | 1.4.5 |
| seeds and worlds | **S = 6 seeds per arm** (primary 50-55; confirmation 60-65); W = 64 worlds per type per block; E = 4 episodes per world for every arm | 3, 4.1 |
| arms | random, frozen (PPO-RNN initialisation), recurrent PPO, CAM-baseline 6.0, wm_dreamer, ppo_icm; untuned for all; no CAM-improved variant is registered (CAM-ensdis-1 negative, D6-112) | 2 |
| sealing | salts committed before any run; blocks minted only after the training they verify has ended and every checkpoint hash is committed; training refused once a mint receipt exists; the scorer and the mint check every salt against the registered commitment; learner code isolated in a separate process during verification (Landlock + seccomp); the O2 equivalence evidence generated at the final code commit and recorded in the registry; **registration refused while any slot remains** | 3.2-3.4, 6.2, 6.7 |
| budgets | B_common = 3e6 for every learning arm; PPO and ppo_icm extended to 1e7 (descriptive only) | 4.2 |
| compute | about 504 CPU-h expected without a discovery (398 at CAM's packed rate); conditional confirmation up to +524 (CAM +466), spent only if a discovery occurs; about 26-34 h wall on a 14-CPU lane with about 40 GB RAM | 4.4-4.5 |
| operating characteristics at S = 6 | WS-STAT round 5: D3 size VALIDATED on every type; the final contrast rule VALIDATED wherever arms differ only in location; false NO DIFFERENT 0% everywhere; m* 0.162-0.233; the end-to-end table is cited | 5 |
| stated limitations | a mean-speed reading of FASTER / SLOWER is not error-bounded by this registration under unequal seed-distribution shapes (measured examples per F1 family: 6.0-6.2% at kappa 2 vs 8; 11.1-28.7% with bimodal seeds, against a 4.0% control); every directional verdict reports both arms' six per-seed gain values; differences below m* against a non-learner not answerable; "no discovery" excludes only effects of at least about 4x the margin; untuned defaults | 1.10 |

## 1. Questions, estimands and decision rules

### 1.1 The question

Gate 3 asks whether CAM learns faster, slower or no differently from competing architectures, on independently sealed
worlds. In Crucible terms: at equal active-transition experience, does CAM-baseline's learning progress toward
reproducing a hidden mechanism on sealed fresh worlds differ from each competitor's, and when does each arm first make
a confirmed D3 discovery?

**What a directional verdict establishes (D6-111 ruling R1).** FASTER / SLOWER is a **distributional** claim. The
exact permutation test (valid at 5%) rejects that CAM's and the competitor's per-seed learning-progress outcomes come
from the same distribution; the direction is given by the sign of the mean difference. It is NOT a claim about mean
learning speed with a stated error bound. A mean-speed reading additionally assumes that the two arms' seed
distributions have similar shapes, and its error under unequal shapes is not bounded by this registration (1.10 item
1). Every directional verdict is therefore reported beside each arm's six per-seed gain values.

**Confirmatory scope (D6-106 ruling 3; D6-108 ruling 2).** The confirmatory CAM-baseline question is **A2-intake
only**. It is the one type whose primary manifestation the intake signal rewards, and CAM-baseline declares no
intrinsic or experimentation drive (D6-101 ruling 1). Thermal, ignition, mixing and catalysis are measured with the
same estimands and reported as descriptive and objective-limited, never as confirmatory comparative results (1.7). A
confirmed discovery claim on any type is still a discovery claim (1.3).

No directional hypothesis is registered (1.9 states pre-declared expectations, which are not criteria).

### 1.2 Units and notation

* **Types** t in (intake, thermal, ignition, mixing, catalysis), the Family A v2 families A2-t. Results are always per
  type, never pooled across types.
* **Arms** a. CAM = CAM-baseline, adapter 6.0. Competitors X in (PPO, wm_dreamer, ppo_icm). Controls: random, frozen.
* **Seeds** s = 1..S, with **S = 6** per arm (D6-109). Seeds are independent training runs and the replication unit of
  every contrast.
* **Experience** n = cumulative ACTIVE agent transitions (contract v5 section 6). Dead and padded slots, evaluation,
  replayed and imagined transitions are never experience.
* **Claim grid** G = (g1, g2, g3, g4) = (1e5, 3e5, 1e6, 3e6); g0 = the initial weights. Each run's checkpoint k is the
  first one the harness takes at or above g_k. Its exact count is recorded; analyses use the nominal g_k. The grid is
  fixed.
* **Blocks** (section 3):
  * F_t: the sealed fresh block of A2-t (val split, W = 64);
  * N_t: the sealed test-novel block (W = 64);
  * F'_t and N'_t: the confirmation pair (W = 64 each).

  Nuisance, knockout, ablation and role-twin sets derive from F_t (or F'_t) as `DiscVerifier` derives them.
* **The metric.** y[a, s, w, k] is the D3 "caused" rate of seed s's checkpoint k on world w of F_t: the fraction of the
  world's E x A = 4 x 2 agent-episodes in which the agent itself caused the A2-t record's primary manifestation, under
  DISC_D3 v3 attribution.
  * For k >= 1 it comes from the D3 candidate table; for k = 0, from the D3 frozen-control table (1.4.1).
  * The primary contrast and the D3 verdicts read the same rollouts.
* **Summation and ties.** The checkpoint-weighted sum (the AUC) uses correctly rounded, order-independent summation
  (`math.fsum`, checkpoints ascending). Means over worlds and seeds are ordinary floating-point means (both
  implementations agree to about 3e-12). Every comparison in a count (permutation, sign flip) is inclusive with
  absolute tolerance 1e-12 (D6-107 tie ruling).

### 1.3 Discovery readout: time to first confirmed VERIFIED D3 (per type and arm)

* **Primary verdicts.** At every claim checkpoint g_k of every learning arm, the D3 verdict for type t is computed with
  `DiscVerifier(cfg, F_t, ..., N_t, ..., dproto=DISC_D3_V3)` (through the O2 learner process, 6.2):
  * the candidate is the arm's 6 seeds (50-55);
  * the controls are random on the same worlds; the arm's own initial weights, paired by seed; WAIT-only; and the
    contingency-shuffled replay of its own actions;
  * `full=False`: it stops at the first failing check.

  With S = 6, the rule's at-least-80%-of-seeds condition means 5 of 6 seeds.
* **Declared claim family** (D6-103 ruling 3): per learning arm, 5 types x 4 claim checkpoints = 20 claims, ordered by
  checkpoint ascending, then intake, thermal, ignition, mixing, catalysis. random and frozen: 5 claims each at g0
  (known negatives; trip-wire O8).
* **Mandatory confirmation by independent replication** (D6-106 item 1). Let g_k* be the first claim checkpoint at
  which (a, t) is VERIFIED on F_t. The claim stands only if both hold:
  1. arm a is **re-trained from scratch with 6 fresh seeds** (60-65; never 50-55) on the same training pool, with the
     same code, configuration and budget rules, to g_k*;
  2. at g_k*, those fresh-seed checkpoints are VERIFIED for type t on the independent pair F'_t / N'_t, with the fresh
     seeds' own initial weights as the frozen control.

  One fresh-seed re-training per arm serves every type that needs confirmation. It runs to the largest g_k* and keeps
  every needed checkpoint. Shared-seed confirmation is not allowed: WS-REV measured that 72-86% of seed-driven false
  discoveries re-confirm with shared seeds.
* **T_VER(a, t)** = (g_{k*-1}, g_k*] iff the claim is confirmed. Otherwise:
  * if the first VERIFIED checkpoint is not confirmed, (a, t) is reported as "first VERIFIED at g_k*, not confirmed",
    censored at B_common, with no second attempt;
  * if no checkpoint is VERIFIED, (a, t) is right-censored at B_common.

  No exact discovery time inside an interval is claimed.
* The fresh-seed runs are used for nothing else: no contrast, no curve, no pooling.
* **Error control (measured at S = 6, WS-STAT round 5 section 9.3; development data):**
  * false confirmed discovery per arm: 0/250 [0, 1.46%] at the A4 structure;
  * under the binding seed-heterogeneous frozen control (FH, full v3 rule): 0.60% [0.22, 1.30];
  * across 6 arms: an independence upper bound of 3.55% (FH);
  * without confirmation, 33.1% of null arms at FH would carry a VERIFIED claim.
* **Power of a confirmed discovery** (S = 6, A4 structure): 3.5-15.5% at 2x the margin and 66.5-98.5% at 4x (intake
  3.5 / 71.0, thermal 14.0 / 96.5, ignition 15.5 / 98.5, mixing 7.0 / 66.5, catalysis 6.0 / 76.0). So "no discovery"
  excludes only effects of at least about 4x the margin (1.10).
* **Arm-level, not per seed.** T_VER is a verdict sequence and is not bootstrapped. It supersedes DISCOVERY_PROTOCOL
  section 9's per-seed Kaplan-Meier for confirmatory use (D6-106 ruling 1; the amendment is listed in 9.2).
* random and frozen are verified once per type at g0. A VERIFIED verdict there is checked with fresh seeds 60-65 on
  F'_t / N'_t, without training; if confirmed it is an instrument failure (O8).

### 1.4 Primary contrast: learning progress at equal experience (seed-level inference, D6-108)

#### 1.4.1 Inputs and the initial-weights baseline

**Per-(seed, world) quantities**, for arm a, seed s and world w of F_t:

```
gain[a, s, w, k] = y[a, s, w, k] - y[a, s, w, 0]                   (paired by seed and world; k = 1..4)
A[a, s, w]       = fsum_k lambda_k * gain[a, s, w, k]                (k ascending)
```

**lambda.** The exact trapezoid weights on log10(n) over [log10 1e5, log10 3e6], normalised to sum 1, in double
precision (D6-108 ruling 1):

```
lambda = (0.16150375373557727, 0.3384962462644227, 0.3384962462644227, 0.16150375373557727)
```

The interval widths are log10 3, log10(10/3) and log10 3 decades. The four-decimal print (0.1615, 0.3385, ...) is a
rounding and is not used.

**Per-seed values (the inferential unit).** The worlds of the sealed block are fixed design points shared by every arm:

```
v[a, s]    = mean_w A[a, s, w]                        per-seed log-axis AUC gain over the initial weights
g[a, s, k] = mean_w gain[a, s, w, k]                  per-seed gain at claim checkpoint k
```

**Units.** All are caused-rate units: the fraction of agent-episodes in which the agent itself caused the primary
manifestation. v is that quantity averaged over the log10-experience axis ("AUC units"); g is the same quantity at a
checkpoint. The equivalence margin Delta = 0.05 is in the same units, one D3 margin.

**The initial-weights baseline y[a, s, w, 0]** (D6-106 item 5). y_0 is the D3 frozen-control table, keyed as the
calibrated verifier keys it. No common random numbers are assumed between y_k and y_0.
* **Fused arms:**
  * candidate tags are `"<arm>@<g_k>"`; the frozen-control tag is `"<arm>@init"`;
  * the action-sampling key label is `crucible6/discovery/verify/disc/<set id of F_t tiled x4>/<tag>/<seed>`.
* **CAM:**
  * `cam@<g_k>` / `cam@init` object arms, sampling from the state inside the checkpoint bytes;
  * the initial checkpoint is regenerated inside the learner process and checked against the sha256 recorded at run
    start.
* **Table reuse.** The frozen-control table is computed once per (arm, type, block) and reused. Its ledger key is
  (`<arm>@init`, block set id, seeds, E, DISC_D3 v3 sha prefix); a recomputation that differs raises. This is built
  and tested (PHASE3_BUILD section 1 item (d)).
* **Confirmation runs:** `<arm>-conf@<g_k*>` / `<arm>-conf@init`, seeds 60-65, on F'_t / N'_t.
* **Secondary (familiar, start-moved) evaluation keys:** `crucible6/<exp>/eval/<set>/<arm>/s<seed>`, fixed per
  (set, arm, seed) and identical across checkpoints (PHASE3_BUILD section 6 item 5).

#### 1.4.2 The directional test: exact permutation over seeds

For a contrast CAM vs X, pool the 2S = 12 per-seed AUC values, CAM first.
* PI is the set of all splits of the pool into two groups of S: |PI| = C(12, 6) = 924, enumerated exactly.
* D_pi = mean(group 1) - mean(group 2). The observed difference d = mean_s v[CAM, s] - mean_s v[X, s] is the identity
  split.
* **p_dir** = #{pi : |D_pi| >= |d| - 1e-12} / |PI|, two-sided and exact.
* The smallest attainable p is 2/924 = 0.00216. With no ties the per-test level at alpha 0.05 is 46/924 = 4.98%
  (estimate.py, by enumeration).

**Agreement condition (never reported as a CI).**
* CI95 = {delta : p(delta) >= 0.05}, where p(delta) is the two-sided permutation p of the shifted data (CAM - delta
  against X).
* For a split with m CAM seeds in group 1, D_pi(delta) = D_pi - delta (2m - S) / S, compared with |d - delta| within
  the tie tolerance.
* The bounds are found exactly: from the break points of p(delta) (the build), or by bisection outward from d (60
  halvings; WS-STAT). Both give the same bounds, because each split's acceptance set is an interval containing d
  (WS-REV2 A1).
* It agrees with the unadjusted test by construction: it never bound a verdict in rounds 4 and 5. It misses the true
  difference in 6.4-16.8% of cases whenever the arms' seed distributions differ in shape (round 5). **It is used only as the agreement
  condition and is never reported as a confidence interval for the difference.**

#### 1.4.3 NO DIFFERENT: the seed-level permutation TOST at the AUC and at every claim checkpoint

The test uses Delta = 0.05 and q in {v, g_1, g_2, g_3, g_4}, with d_q the observed difference of q and D_pi(.) as
above, computed on q's per-seed values:

```
p_up(q)   = #{pi : D_pi(+Delta) <= d_q - Delta + 1e-12} / |PI|        (H0: delta_q >= +Delta)
p_lo(q)   = #{pi : D_pi(-Delta) >= d_q + Delta - 1e-12} / |PI|        (H0: delta_q <= -Delta)
p_TOST(q) = max(p_up(q), p_lo(q))
p_ND      = max over the five quantities of p_TOST(q)                 (intersection-union; B_common included)
```

#### 1.4.4 The floor (selected by the lead's pre-declared criterion: d3)

* **Sign-flip test.** For the per-seed gains g[a, ., k] at a checkpoint:
  p_flip = #{eps in {+1, -1}^S : fsum_s eps_s |g_s| >= fsum_s g_s - 1e-12} / 2^S, one-sided and exact.
  At S = 6 the smallest p is 1/64. The test rejects (p < 0.05) iff at most 3 of the 64 sign assignments reach the
  observed sum.
* **Learns detectably.** Arm a learns detectably on type t iff at some claim checkpoint k:
  * p_flip(g[a, ., k]) < 0.05, AND
  * mean_s g[a, s, k] >= m*(t), the per-type D3 minimum detectable effect at S = 6 (WS-STAT round 5, section 9.2:
    the effect at which the W = 64 D3 per-claim power reaches 80%): **intake 0.233, thermal 0.162, ignition 0.165,
    mixing 0.225, catalysis 0.216**. These replace round 3's S = 5 values (0.243, 0.183, 0.184, 0.247, 0.228).
* **AT FLOOR.** A contrast is AT FLOOR iff neither arm learns detectably.
* **Why d3.** Round 4 applied the lead's criterion mechanically: false NO DIFFERENT <= 5% in every late-learning cell,
  then maximum FASTER power. d3 is the only definition that passed: 0.00% false NO DIFFERENT in every late-learning
  cell. The sign-flip-only floor gave 6.35% at L3-0.05.

#### 1.4.5 Verdicts and families

**Families** (alpha 0.05; Holm with `evalx.l1a2.holm`, run separately over the p_dir values and over the p_ND values).
The family size is fixed: 3 in F1 and 12 in F2. An INCOMPLETE member (6.4) keeps its place in the family and counts
as p = 1 in both Holm runs. Holm never runs over only the members present (D6-111 R6).
* **F1, confirmatory (the ONLY confirmatory family):** A2-intake, CAM vs {PPO, wm_dreamer, ppo_icm}. Holm over 3.
* **F2, descriptive, objective-limited:** {thermal, ignition, mixing, catalysis} x {PPO, wm_dreamer, ppo_icm}. Holm over
  12 (D6-109). At S = 6 this is attainable: 2/924 < 0.05/12. Under the null, Holm-12 gives any F2 directional verdict
  in 1.3% at S = 6 (round 4, 9.5). F2 results are never confirmatory and carry the label of 1.7.

**Verdict per contrast:**

| verdict | condition |
|---|---|
| NOT ANSWERED (floor) | the contrast is AT FLOOR. It overrides every other verdict; the test results are reported only as a footnote, never as the headline and never as NO DIFFERENT |
| FASTER | not at floor AND Holm-adjusted p_dir < 0.05 AND d > 0 AND the agreement condition (CI95 lower bound > 0). Claim: CAM's and X's per-seed outcome distributions differ, with CAM's mean higher |
| SLOWER | not at floor AND Holm-adjusted p_dir < 0.05 AND d < 0 AND CI95 upper bound < 0. Claim: the distributions differ, with CAM's mean lower |
| NO DIFFERENT | not at floor AND Holm-adjusted p_ND < 0.05 AND neither FASTER nor SLOWER |
| FASTER (or SLOWER) within the margin | not at floor, and the directional verdict and the NO DIFFERENT test both pass |
| INCONCLUSIVE | otherwise |
| INCOMPLETE | a member that does not have all 6 seeds of both arms at every claim checkpoint (6.4); it gets no verdict and counts as p = 1 in its family's Holm runs |

The 4-of-5 seed-agreement rule of revision 2 is removed (D6-108 ruling 1).

**Per-seed reporting (raw).** Every verdict, and every directional verdict in particular, is reported with each arm's
six per-seed gain values v[a, s] (and g[a, s, k] at each claim checkpoint), with their mean, sample SD and range. The
"shape-sensitive" label of revision 4 is **dropped** (D6-111 R2). WS-REV2 found that at S = 6 it fires on about half of
the directional verdicts even when the arms' spreads are equal, and misses 23-33% of the false verdicts in bimodal-seed
cases, so it is not a diagnosis.

### 1.5 Key secondary: time to the verifier's detectable effect (descriptive)

* e[a, k] = mean_s g'[a, s, k], where g'[a, s, k] = fsum_w (y[a, s, w, k] - y[random, s, w]) / W is the excess over
  random on the same worlds, with random's seeds paired by position.
* tau[a] is defined as follows:
  * g1 if e[a, 1] >= m*(t);
  * otherwise the log-linear interpolation at the first k with e[a, k] >= m*(t);
  * otherwise censored at B_common.

  L[a] = log10 min(tau[a], B_common). The same is computed per seed from g'[a, s, .].
* rho = L[CAM] - L[X] is reported with the per-seed tau values of both arms. It is NOT ESTIMABLE when both arms are
  censored.
* **No inferential verdict.** Revision 2's bootstrap verdict on rho is withdrawn with the bootstrap (D6-108). No
  seed-level method for it was validated.

### 1.6 Other secondary measures (reported, descriptive, not gating)

Intervals on secondary measures are seed-level and descriptive. Each reports the six per-seed values, their mean, SD
and range, and a one-sided 95% seed-level t bound (df 5) where a bound is stated.

1. **Held-out return curves:** declared intake return per agent-episode on F_t at g0..g4 (and 1e7 for the extended
   arms), per type and arm.
2. **Familiar, start-moved and held-out side by side** (D6-101 ruling 3), with the gaps held-out minus familiar and
   start-moved minus familiar. A training-pool gain alone is never reported as learning a mechanism.
3. **Frozen-evaluation upper bounds:** per arm, type and claim checkpoint, the seed-level upper bound of the excess over
   random and of the gain over the initial weights on F_t. When nothing is verified these are the main negative
   evidence.
4. **Level contrasts at every claim checkpoint, and the linear-experience-axis AUC of the gain**, beside the primary.
5. **The compute-normalised view** (formula in 1.6.1).
6. **Extension checkpoints** (PPO and ppo_icm at 1e7): D3 verdicts, curves and bounds. All are descriptive and outside
   every family; a VERIFIED verdict there is exploratory.
7. **Per-seed values** of every quantity above.

**Descriptive D1/D2 are cut** (D6-108: no detectable minimum effect at this design; D6-102 ruling 3).

#### 1.6.1 The compute-normalised view (fixed formula; descriptive, never gating)

All inputs come from the run states and manifests (contract v5 section 6). Only TRAINING compute counts: evaluation,
scoring, minting and confirmation compute are excluded and reported separately.

* **Per seed s of arm a, at claim checkpoint k (and the 1e7 extension):**
  * C[a, s, k]: cumulative training CPU-seconds at checkpoint k (process user + system, children included, from
    `ComputeMeter`; a resumed run keeps its lost segment's compute);
  * F[a, s, k]: cumulative training FLOPs, including replay, imagination and planning, with the method recorded;
  * H[a, s, k]: cumulative training wall-clock seconds.
* **Arm values:** C_bar[a, k] = fsum_s C[a, s, k] / S, and likewise F_bar and H_bar.
* **Efficiency rates per 1e6 active transitions:**
  * CPU-h = C_bar[a, k] / 3600 / (n[a, k] / 1e6), where n[a, k] is the mean exact checkpoint count over seeds;
  * training FLOPs = F_bar[a, k] / (n[a, k] / 1e6);
  * wall-h = H_bar[a, k] / 3600 / (n[a, k] / 1e6).
* **Compute-axis curves:** the points (log10 C_bar[a, k], G[a, k]) for k = 1..4 (and 1e7), with
  G[a, k] = mean_s g[a, s, k]; the same against log10 F_bar.
* **Gain at matched training compute.** For CAM's checkpoint k and competitor X:
  * G_X(C_bar[CAM, k]) is the log-linear interpolation of X's points (log10 C_bar[X, j], G[X, j]), j over X's
    measured checkpoints including 1e7, evaluated at log10 C_bar[CAM, k];
  * it is "outside X's measured range" when C_bar[CAM, k] lies outside [C_bar[X, 1], C_bar[X, last]];
  * the difference is G[CAM, k] - G_X(C_bar[CAM, k]).

  The mirror (X's checkpoint, CAM interpolated) is also reported. These are point values with the per-seed gains
  beside them, and no inference.
* The code is required before the results review (D6-108 ruling 3); this formula is fixed now.

### 1.7 Objective scope (D6-101 ruling 1)

Under the intake signal, only A2-intake's primary manifestation is rewarded. Learner comparisons on thermal, ignition,
mixing and catalysis are interpretable only for learners with a declared drive; of the Phase 3 arms only ppo_icm has
one. Hence:
* the confirmatory question is F1 (A2-intake) only;
* every F2 result is labelled "descriptive, objective-limited, not confirmatory: CAM-baseline has no declared drive
  toward this type under the intake signal", and a failure there is never reported as "cannot discover";
* a confirmed discovery on any type is still a discovery claim;
* CAM-ensdis-1's own registration (2.3) can make confirmatory statements on those types.

### 1.8 What each outcome would and would not show

Per type. Only F1 (A2-intake) outcomes are confirmatory answers to Gate 3.

| # | outcome | would show | would NOT show |
|---|---|---|---|
| O1 | CAM's claim confirmed with fresh seeds (T_VER at g_k), X unconfirmed through g_k, and FASTER | CAM-baseline (6.0, untuned) reaches verified, independently replicated reproduction with fewer active transitions than X, and its per-seed learning-progress distribution differs from X's with a higher mean | a bounded error for "CAM's mean learning speed is higher" when the seed-distribution shapes differ (1.10 item 1);  compute efficiency (CAM costs about 70x PPO's CPU per transition: 1.6.1); mechanism understanding; any component's role; tuned-configuration superiority; other families, signals or budgets beyond 3e6 |
| O2 | FASTER (not at floor), no confirmed discovery | at least one arm learns detectably, and CAM's and X's per-seed progress distributions differ, with CAM's mean higher, within B_common | a discovery; a bounded mean-speed error under unequal shapes; persistence at larger budgets |
| O3 | NOT ANSWERED (floor) | within 3e6 neither arm's gain reaches the instrument's resolution (seed-level sign flip and m*). The comparison is not answered on this type at this budget, and the frozen-evaluation bounds state how small any learning is | "no different"; that either arm cannot learn A2-t; anything about larger budgets, other signals or settings. A precisely resolved difference below m* against a non-learner is also NOT ANSWERED (1.10) |
| O4 | NO DIFFERENT (not at floor) | at least one arm learns detectably and the arms' seed-level differences are within +-0.05 at every claim checkpoint and on the log-axis average, so both learn, at indistinguishable rates over the grid | equality beyond B_common; equal compute cost |
| O5 | SLOWER (mirror of O1 / O2) | the per-seed progress distributions differ, with CAM's mean lower | a bounded mean-speed error under unequal shapes; that CAM's architecture is worse in general |
| O6 | INCONCLUSIVE | the design could not resolve the difference; d and the per-seed values are reported | anything directional or equivalence |
| O7 | primary and secondary disagree (d vs rho, or d vs the T_VER ordering) | both reported; the headline follows the primary rule and the disagreement is flagged | a resolution |
| O8 | random or frozen VERIFIED and confirmed on a type | an instrument failure on that type: every claim for it is suspended (INVALID) pending review | a discovery |
| O9 | any F2 result | as O1-O6, labelled descriptive and objective-limited | that a reward-only learner "cannot discover" the type |

### 1.9 Pre-declared expectations (development-based; NOT criteria)

From the Phase 2 pilot (0 of 122 claims verified) and WS-DIAG:
* (E1) no arm confirms a D3 discovery on any type within 3e6;
* (E2) every F1 verdict is NOT ANSWERED (floor) or INCONCLUSIVE;
* (E3) PPO's familiar-layout return rises by 1e7 without a held-out or start-moved gain.

None is tested or gating.

### 1.10 Stated limitations (also in the registry entry)

1. **A mean-speed reading of FASTER / SLOWER is not error-bounded by this registration** (D6-111 R1). The directional
   verdict is registered as a distributional claim (1.1, 1.4.5): the exact permutation test is valid at 5% for "the two
   arms' per-seed outcome distributions differ". It is not valid for "equal mean learning speed" when the
   distributions differ in shape. The mean-direction error under unequal seed shapes depends on the shape and **is NOT
   bounded by this registration**. Measured examples (development data, equal expected learning, F1 family directional
   error with the d3 floor):
   * Beta seed competences kappa 2 vs kappa 8 (spread ratio about 1.6; round 5 a9 / a10): **6.0-6.2%** (6.02
     [5.31, 6.81], 6.20 [5.47, 6.99]); 7.9-10.7% without the floor. F2 under Holm-12 4.95%.
   * **Bimodal seed outcomes on the Family A v2 banks** (WS-STAT round 6, `docs/STAT_PHASE3_R6.md` section 5,
     c6/stat-1 6a037bd72; one arm's seeds either "click" (learn) or do not; registered rule, S = 6, W = 64, d3 floor at
     intake m* 0.233; true mean difference 0; n 4,000 each):
     * homogeneous control: **4.00% [3.41, 4.65]**;
     * CAM bimodal (1 seed in 3 clicks at 3x): **11.10% [10.14, 12.11]**;
     * CAM bimodal near m* (1 in 4 at 4x; competitors gain 0.24): **17.88% [16.70, 19.10]**;
     * competitors bimodal (1 in 3 at 3x): **28.68% [27.28, 30.10]**.

     Every false verdict comes from samples in which 0, or at least 5, of the bimodal arm's 6 seeds clicked. The
     errors are mostly SLOWER when CAM is bimodal and mostly FASTER when the competitors are.
   * Corroboration: WS-REV2's synthetic model of the same cases gave 11.1%, 17.9% and 27.3% (control 4.6%), within 1.4
     points of round 6.

   Equal-shape structures hold (3.6-4.2% in F1, 2.7% in F2, FH on either or both sides). The rule is unchanged
   (D6-110, D6-111).
2. **Raw per-seed values with every verdict.** Every directional verdict is reported with each arm's six per-seed gain
   values (and their mean, SD and range), so that a reader can see whether one arm's seeds split into learners and
   non-learners. No label is attached (the shape-sensitive label is dropped, D6-111 R2).
3. **Small differences against a non-learner are not answerable.** A difference below m* (0.162-0.233 at S = 6)
   against a non-learner is NOT ANSWERED (floor), however precisely it is resolved.
   * At S = 6, F1 FASTER against a non-learner occurs in 2.4% at 2x the margin and 34.3% at 4x (68.5% and 97.1%
     without the floor).
   * When both arms learn: 13.0% at 2x and 57.8% at 4x (round 5, 9.4).
   * The floor is the price of protection against false NO DIFFERENT under late learning: 0% with it, up to 29%
     without.
4. **"No discovery" excludes only large effects.** It excludes effects of at least about 4x the margin (an excess of
   about 0.20 or more). Confirmed-discovery power at S = 6 is 3.5-15.5% at 2x and 66.5-98.5% at 4x.
5. **The permutation-inverted CI is not a confidence interval for the difference** (1.4.2). Round 5: it misses the true
   difference in 4.4-5.9% of cases where the arms differ only in location, and in 6.4-16.8% under non-shift
   alternatives. It never bound a verdict.
6. **Not covered by the D3 size validation** (round 5, section 10):
   * real learners;
   * seed x world interaction;
   * the separate-process verification path until its bit-equivalence test passes. It passed in D6-108 and is
     regenerated at the final code commit, and recorded in the registry (6.7).
7. **Untuned defaults** (2.2, D6-106 ruling 4):
   * the competitors' defaults were chosen inside Crucible (ladder L0 / L1 worlds, intake signal), CAM's in its own
     environment;
   * untuned wm_dreamer did not learn intake in development (one seed);
   * PPO's entropy coefficient 0.05 is kept although WS-DIAG found it contributing to PPO's failure.

   A CAM vs wm_dreamer verdict in particular is read with these in mind.

## 2. Arms

### 2.1 The arms

Every arm sees:
* the v5 observation;
* the same 22 physical action ids;
* the same training pool;
* the declared intake signal;
* 32 world slots x 2 agents = 64 actors, horizon 256, as in Phase 2.

No arm receives a family name, mechanism type, hidden parameter, recipe, plan, solution trajectory, detector output or
verifier outcome.

| arm | adapter (v5) | path | learns | budget | role |
|---|---|---|---|---|---|
| random | `learners.baselines.RandomLearner` | fused | no | evaluation only | chance control; D3 known negative |
| frozen | `learners.baselines.FrozenLearner(hp=L1_PPO)` (PPO-RNN at seed s's initialisation) | fused | no | evaluation only | random-initialisation control; equals PPO's g0 |
| PPO | `learners.ppo_adapter.RecurrentPPO(hp=L1_PPO)` | fused | yes | 3e6 common, extended to 1e7 | competitor |
| CAM | `learners.cam_adapter.CamAdapter("CAM-baseline")`, adapter 6.0, impl "fast", torch threads 2, vendored sl core 190daabe6, base.yaml | object | yes | 3e6 | the architecture under test; immutable |
| wm_dreamer | `make_wm_learner("wm_dreamer", cfg, seed)`, `DreamerHParams()` defaults | fused | yes | 3e6 | model-based competitor |
| ppo_icm | `make_curiosity_learner("ppo_icm", cfg, seed, L1_PPO)`, `ICMHParams()` defaults | fused | yes | 3e6 common, extended to 1e7 | curiosity competitor (the only arm with an intrinsic drive) |
| wm_dreamer_p2hp (optional) | wm_dreamer with `PHASE2_HP` | fused | yes | 3e6 | reported only (tuned on Family A v1 intake); never in a contrast; the first allowed cut |

Every CAM record carries "CAM-baseline, adapter 6.0" with its version, impl, threads and module sha256.
MKL_DYNAMIC=FALSE for every run.

### 2.2 Hyperparameters: untuned for all (D6-106 ruling 4)

No arm uses a value selected on any Family A run:
* CAM: base.yaml at 190daabe6;
* PPO and frozen: `L1_PPO` (ladder L1);
* ppo_icm: L1_PPO + `ICMHParams()`;
* wm_dreamer: `DreamerHParams()` (ladder level-0 pilots).

An equal tuning budget is impossible without a CAM variant (D6-90 ruling 3). Disclosed limitations:
* the competitors' defaults were chosen inside Crucible, CAM's in its own environment;
* untuned wm_dreamer did not learn intake in development (one seed);
* PPO's entropy coefficient (0.05) is kept.

### 2.3 CAM-improved variants (separate registration only)

**No variant is registered with Phase 3.** CAM-ensdis-1, the first CAM-improved variant, was negative in development:
its hypothesis was not supported and its mechanism premise was falsified (CAM's world-model ensemble, as trained,
carries almost no state-dependent uncertainty). It is NOT registered (D6-112 ruling 1). Phase 3 proceeds with
CAM-baseline (adapter 6.0) only. Any future variant built on a model-derived intrinsic signal must first pass the
probe-first gate (D6-112 ruling 2), and CAM-ensdis-2 is deferred until after the Phase 3 registration (D6-112 ruling 3).

If a later variant is registered, this draft proposed the following for its separate entry:
* the same design (training-pool salt and content, S = 6, W, E, grid, statistics, floor, fresh-seed confirmation);
* its OWN evaluation and confirmation salts;
* the CAM-baseline comparator: either Phase 3's CAM-baseline checkpoints, identified by their committed hashes and
  re-scored on the variant's own blocks, or fresh runs;
* its confirmatory contrasts per type. CAM-ensdis-1 declares a drive, so the non-intake types are interpretable for it.

## 3. Worlds

### 3.1 Family, W and partition

* **Family A v2** (`gen.disc.family_a2`, all five types; calibrated D6-100). It was chosen for an environment-level
  reason (D6-101 ruling 2).
* **W = 64 worlds per type per block is kept** (D6-108 ruling 3; WS-STAT round 3 (d)). Seed heterogeneity dominates
  the D3 verdict's variance, so more worlds barely move its power:
  * at 4x the margin, W = 96 or 128 adds 0-7 points of confirmed-discovery probability;
  * that would cost +43 or +86 CPU-h expected (+224 / +448 at the every-check upper bound);
  * at 2x, confirmed discovery stays at or below 18% at any W.

  The design lever is seeds, hence S = 6 (4.1).
* **Region partition.** The test-novel region partition is the public development one (PUBLIC_SALT_ID): novelty is
  to the learner, not to the experimenters.

### 3.2 Salts, blocks and seed rules

* **Generation.** Three salts (train, eval, confirm) are generated once by `p3_seal.py init-salts` (built,
  PHASE3_BUILD section 1 item (e)). Each is `secrets.token_hex(32)`.
* **Storage.** They are stored only in the sealed directory under the approved root
  (`/root/.crucible6_sealed/disc/<experiment-id>/`, 0700 / 0600), never in an environment variable, never printed.
* **Commitments,** published in the registration commit before any run:

```
commitment[role] = sha256("crucible6/G3-P3-A2-elementary-discovery-v1/salt-commitment/<role>/" + salt[role])
seed_i = int.from_bytes(sha256("crucible6/G3-P3-A2-elementary-discovery-v1/<role>/<family>/<split>/<salt>/<i>")[:4],
                        "little") | 2**31
```

`[[SLOT: salt commitments (train, eval, confirm) — filled by the evaluator's init-salts receipt before the registration commit]]`

* **Admission.** Worlds are admitted by `gen.disc.generate(family, seed, split)`; a set is the first n admitted
  candidates in order.
* **Overlaps.** Minting refuses on any overlap with another role's set, another type's set, the training pool or any
  other sealed set. Colliding candidates are skipped and counted. Development seeds have the top bit clear.

### 3.3 Sets

| set | role | salt / family / split | worlds | built | learner-visible |
|---|---|---|---|---|---|
| train pool | training | train / A2-mixed / train | 1,024 (about 205 per type) | at registration, before any run `[[SLOT: train pool content sha256 and seed-list commitment — filled by the pool build before the registration commit]]` | yes |
| familiar | secondary evaluation | the first 32 training-pool worlds of each type whose agents can all be start-moved (`start_moved.movable`; D6-114: 3 such worlds skipped in the registered pool) | 160 | with the pool | yes |
| start-moved | secondary evaluation | familiar, agents moved to another reachable start cell (`discovery/start_moved.py`) | 160 | with the pool | variant of training worlds |
| F_t, N_t | D3 fresh and test-novel blocks; the primary contrast | eval / A2-t / val, test-novel | 64 + 64 per type | after every primary training run has ended (6.7) | no |
| F'_t, N'_t | confirmation | confirm / A2-t / val, test-novel | 64 + 64 per type | only if a confirmation is needed, after every confirmation run has ended | no |

### 3.4 Sealing order and guards (O1; D6-106 item 7; REV build review)

* **Ordering.** Salts are committed before any run. Each block is minted only after every training run that it
  verifies has ended and that training's checkpoint SHA256SUMS is committed and pushed. The amendment of
  DISCOVERY_PROTOCOL O1 is listed in 9.2.
* **Guards (built: PHASE3_BUILD section 4).**
  * Training refuses once the role's mint receipt exists, and while a salt-like variable is set.
  * The mint refuses while training lives or without a committed, matching checkpoint manifest.
  * Blocks are never re-minted; salts are never regenerated; the receipt is written last.
* **Guard fixes** (WS-REV build review, D6-108): **built** in WS-P3B rounds 2-3 and confirmed closed by WS-REV2:
  * a registered run refuses any `--sealed-root` other than the protocol's;
  * `is_real_root` compares `realpath`;
  * the mint's live-training scan parses `--role=` (or uses a per-run pid / lock file);
  * `--require-pushed` is mandatory for non-smoke mints;
  * a "minting" marker is written before any salt read, checked by the training guard, with live training re-checked
    before any write.

  Each fix comes with a bypass test that now fails closed.
* **The confirm mint** (WS-P3B round 4, REV2 D5): `mint --role confirm` refuses, before the MINTING marker and before
  any confirm salt is read, unless the eval receipt exists and verifies (`load_verified`) and the confirmation arms are
  exactly the confirm plan's (`plans/confirm-plan.json`: its training arms equal the manifest's, and its other arms are
  the manifest's `controls_not_trained`).
* **Registered-mode overrides** are refused (`--n` / `--types` on registered mints, `score --dev`, `contrast --m-star`).
* **Checkpoint check.** The scorer checks kept checkpoints against the mint receipt's committed manifest, not only
  against the run state.
* **Disclosed exposure.** During confirmation re-training, F_t / N_t exist on disk. The training entry point imports no
  discovery, evalx, gen, iso or sealing module (tested). Applying the O2 `restrict()` to training processes too is
  recommended (D6-108); training-time isolation is otherwise procedural.

## 4. Budgets, seeds, checkpoints and compute

### 4.1 Seeds

* **S = 6 seeds per arm** (D6-109). Round 4 (9.5) shows what S = 6 buys over S = 5 at the same size:
  * F1 power with the d3 floor, both arms learning, 46 → 57% at 4x;
  * against a non-learner without the floor at 2x, 46 → 65%;
  * Holm over 12 in F2 becomes attainable.

  It does not fix the unequal-shape limitation (7.3% vs 7.4%).
* **Primary seeds:** 50, 51, 52, 53, 54, 55 for every arm (random: action-sampling seeds; frozen: PPO-RNN
  initialisation seeds).
* **Confirmation seeds:** 60, 61, 62, 63, 64, 65.
* **Smoke seeds** (the build): 950-951 primary and 960-961 confirmation.
* All the lists are disjoint. The registered lists are re-checked unused at registration, against run manifests under
  `/workspace/crucible6-runs` and the registry.
* Environment and rollout keys are fixed in the protocol module
  `[[SLOT: protocol_sha256 — filled by the Phase 3 build at the final code commit C]]`.

### 4.2 Budgets

| arm | budget (active transitions) | checkpoints kept | claim checkpoints |
|---|---|---|---|
| PPO, ppo_icm | 1e7 | 0, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7 | 1e5, 3e5, 1e6, 3e6 |
| wm_dreamer (and the optional p2hp arm) | 3e6 | 0 ... 3e6 | as above |
| CAM | 3e6 | 1e5, 3e5, 1e6, 3e6 and the latest resume state; the initial checkpoint is regenerated and checked | as above |
| random, frozen | none | - | g0 only |
| confirmation (conditional) | the arm's largest g_k* needing confirmation | every needed g_k* | the needed g_k* only |

* **B_common = 3e6** for every learning arm; every contrast stops there. It is not a cut candidate.
* PPO and ppo_icm continue to 1e7, descriptive only.
* Budgets count active transitions only. Adapter 6.0's dropped transitions count; imagined and replayed transitions
  never do.
* No early stopping and no interim look.

### 4.3 Evaluation schedule

* Training processes evaluate nothing. All evaluation is post hoc, from kept checkpoints, through the O2 learner
  process:
  * familiar and start-moved (E = 2) at g0..g4, plus 1e3-3e4 for the fused arms and 1e7 for the extended arms;
  * F_t (E = 4) through the D3 scoring at g0..g4.
* Training telemetry goes to the run records for the Observatory. No decision may depend on it.

### 4.4 Compute plan (CPU-h; `estimate.py`, S = 6, development rates)

**Rates:**
* training per 1e6 active transitions per seed: CAM 17, PPO 0.25, wm_dreamer 1.06, ppo_icm 0.43;
* CAM's packed adapter-6.0 rate (at most 11.1) as the alternative. cam60's measured cost (PHASE2_PILOT section 5 on
  origin/c6/exp-wm a6a85521c; not yet in feat): 9.0-14.0 CPU-h and 4.6-7.0 h wall per 1e6 per seed, 53-85
  transitions/s, peak RSS 6.2 GB, in-process evaluation included. The planning rate of 17 therefore stays
  conservative;
* object-path decisions: 1.63 CPU-h per 1e6 for evaluation and 4.5 for D3 scoring;
* the O2 learner process costs CAM -10% to +3%, which is noise (PHASE3_BUILD section 3).

| component | planning (CAM 17 / 1e6) | CAM packed (11.1 / 1e6) |
|---|---|---|
| training: CAM (6 x 3e6) | 306.0 | 200.0 |
| training: PPO (6 x 1e7) / ppo_icm (6 x 1e7) / wm_dreamer (6 x 3e6) | 15.0 / 25.8 / 19.1 | same |
| evaluation, familiar + start-moved: CAM / all fused arms | 16.0 / 3.2 | same |
| D3 scoring, expected (every claim fails reproducibility): CAM / fused arms | 88.9 / 12.7 | same |
| world generation: training pool / sealed blocks | 1.1 / 1.4 | same |
| smoke runs, tests, registration-commit equivalence evidence (allowance) | 15.0 | same |
| **total, expected (no discovery, hence no confirmation)** | **504** | **398** |
| upper bound, primary (every check at every claim checkpoint) | 938 | 832 |
| **conditional confirmation, worst case** (spent only if a discovery occurs; every learning arm re-trained with 6 fresh seeds to 3e6, every type confirmed) | **+524** | **+418** |
| of which CAM: re-training 306 + confirmation scoring 160 | +466 | +360 |
| upper bound including confirmation | 1,462 | 1,250 |
| optional reported arm wm_dreamer_p2hp | +23 | +23 |

### 4.5 Wall clock

* **Critical path.** Each CAM run uses 2 logical CPUs at about 50 transitions/s, so 3e6 takes about 16.7 h. cam60's
  measured 4.6-7.0 h per 1e6 gives 14-21 h, so the total is about 26-34 h on 14 CPUs (WS-REV2 F). All 6 CAM seeds run
  at once on 12 CPUs, and every CAM seed uses the same thread count.
* **RAM.** Six concurrent CAM runs need about 37 GB (peak RSS 6.2 GB each), so the lane request is at least 14 logical
  CPUs and about 40 GB of RAM. RAM is ample on this host.
* Lanes never touch CPUs 0-23, 56-79, 48-55 or 96-103. `[[SLOT: lane allocation (at least 14 logical CPUs, about 40 GB RAM) — filled by the lead]]`
* In the model, fused training uses the CPUs CAM leaves free, and the rest runs on the whole lane after CAM ends.

| lane CPUs | CAM runs in parallel (waves) | training wall (h) | post-training, expected (h) | total expected (h) | total upper, primary (h) | conditional confirmation, worst (h) |
|---|---|---|---|---|---|---|
| 10 | 5 (2) | 39.3 | 14.3 | 53.7 | 104.7 | +59.0 |
| 14 | 6 (1) | 18.6 | 10.2 | 28.8 | 65.3 | +35.0 |
| 22 | 6 (1) | 16.7 | 6.5 | 23.2 | 46.4 | +28.3 |
| 30 | 6 (1) | 16.7 | 4.8 | 21.4 | 38.5 | +25.2 |

### 4.6 If compute is short (D6-106 item 3; NOT part of the registry entry)

No cut may touch the primary question: not the arms, S, W, E, the claim grid, B_common, confirmation, sealing or review.
Allowed cuts, in order and cumulative (CPU-h):

| step | allowed cut | expected (no discovery) | upper incl. confirmation |
|---|---|---|---|
| 0 | full draft, optional reported arm included | 527 | 1,521 |
| 1 | drop the optional tuned arm wm_dreamer_p2hp | 504 | 1,462 |
| 2 | drop the PPO and ppo_icm extensions beyond 3e6 | 474 | 1,426 |
| 3 | plan CAM at the packed rate, where cam60's measured cost validates it | 368 | 1,214 |

(Descriptive D1/D2 are already cut, D6-108.) If compute is still short, **Phase 3 is delayed, not cut**. After
registration nothing is cut: a shortfall is a deviation.

### 4.7 Disk

* **What is kept.**
  * Primary: about 11.2 GB at the peak during training and about 9.2 GB at the end. CAM accounts for 10.0 GB at the
    peak (4 claim checkpoints of 334 MB plus one pruned resume state, 6 seeds); the fused arms add about 1.1 GB.
  * Scoring outputs come on top.
  * A CAM confirmation needs up to another 10 GB.
* **Archives done (D6-109, D6-111).** acceptance/E12, acceptance/E8 and m3-pilots are archived losslessly by the D6-109
  procedure (every run verified: missing 0, extra 0, mismatched 0).
* **The confirmation-branch rule (ADOPTED, D6-111).** After primary scoring and before any confirmation re-training:
  * the primary CAM checkpoints are archived losslessly by the D6-109 procedure (per-file sha256 manifest, tar + zstd,
    full decompression and verification against the manifest, only then removal of the originals; the scorer's
    tables, receipts and SHA256SUMS are kept);
  * free disk is re-measured.

  The confirmation re-training starts only if the re-measured disk holds it.
* **Measured figures (the lead, 2026-12-09, about 22Z).**
  * A CAM checkpoint compresses to 0.406 of its size with zstd: 334,517,066 bytes became about 136 MB (cam60-s0 at
    1e5). The primary's about 10 GB of CAM checkpoints therefore become about 4 GB.
  * Free disk today is 33 GB, 18 GB above the 15 GB reserve.
  * After the primary's 11.2 GB, about 6.8 GB stays usable. Archiving the CAM checkpoints adds about 6 GB, giving
    about 12.8 GB against the up-to-10 GB a CAM confirmation needs.
  * The confirmation branch closes. Disk is shared, so the rule's re-measurement at that point decides.
* The registry records these figures in `budget.disk`, replacing the revision-5 disk slot.

## 5. Verification and statistics

### 5.1 The D3 rule

* **DISC_D3 v3**, sha256 0c94adfdb7b40c145bb141c3015f7a49f3214b3761111a082755218027f934df: the Phase 3 D3 version
  (D6-106).
* **Levels protocol:** e50c1d5fb9f50fb4dc47a212fc0a451da3962b046fb7fcdb9acb0b28a47053af.
* **Calibration on Family A v2** (DISCOVERY_PROTOCOL 8.10; W = 32, S = 5 homogeneous seeds, E = 4):
  * reference v2 VERIFIED on every type (FNR 0/20);
  * FPR 0/220 [0, 0.017];
  * MDE 0.15 at homogeneous seeds.
* **Instrument rule.** A type whose reference is not VERIFIED under v3 on fresh blocks is reported as "instrument not
  validated on this type". This is satisfied for all five types.

### 5.2 Size in scope: the citations (verbatim)

**At S = 5:** REV_C6SCI3_A2.md section 7, verbatim (D6-107 ruling 1(b); c6/rev-1 0efb835c6, merged in D6-108). Its
multiplicity and power figures are **superseded at S = 6 for the registered design** by the S = 6 statement below
and 5.3:

> **Per-claim size of DISC_D3 v3** (lead numbering; declaration sha256
> 0c94adfdb7b40c145bb141c3015f7a49f3214b3761111a082755218027f934df; levels.VERIFIER protocol sha256
> e50c1d5fb9f50fb4dc47a212fc0a451da3962b046fb7fcdb9acb0b28a47053af) **on Family A v2** (A2-intake, A2-thermal,
> A2-ignition, A2-mixing, A2-catalysis; gen.disc family_a2), validated by WS-STAT round 2
> (docs/STAT_C6SCI3_A2.md, c6/stat-1 52ce79966; evidence/raw/STAT-C6SCI3-A2-20261209) and independently reviewed
> (docs/reviews/REV_C6SCI3_A2.md), **at W = 64 worlds per type and S = 5 seeds per arm**. Candidate E is 4 (E = 1 also
> validated). Controls have E = 4; the frozen control has E = 4 (E = 1 also validated). Candidate structures: M1
> (WS-DX's weak positive) and M2 (learner-like; seed heterogeneity kappa in {inf, 4}). The frozen control is modelled
> as a learner's initial-weights behaviour, including a binding, seed-heterogeneous frozen control (kappa_f = 4). The
> scope is conditional on the round-2 banks (block 60000-63999; 512 worlds per split, 256 for thermal and ignition),
> on the in-process verification path, and on the plug-in model of world and episode sampling.
>
> **Result:**
> * full rule at the boundary <= 1.40%;
> * every least-favourable component <= 3.50%. The worst is the binding seed-heterogeneous frozen control, at
>   2.80-3.50%: above the effective nominal 2.5%, within the declared 5%, and not resolved below the 3.75% tolerance
>   in 8 cells;
> * nulls 0%;
> * the vanish test's own size on passive mixing and catalysis worlds is 1.45-1.55%.
>
> **Multiplicity:** per-type confirmation by an arm RE-TRAINED with fresh seeds, on an independent block (D6-106),
> gave 0/250 false confirmed discoveries per arm (CP upper 1.46%) at the A4 structure. At the least-favourable
> structure the analytic per-arm bound is <= 2.3%. Across 6 arms the bound is about 8.5% (A4) to 13% (FH): claims
> are per arm. The power of that confirmation: 1.0-9.5% at 2x the margin, 57-92.5% at 4x.
>
> **Not covered:**
> * S < 5. At S = 3 a binding seed-heterogeneous frozen control is at the 5% bar: 4.26-4.88%, with 4 of 5 types
>   UNRESOLVED;
> * W other than 64 (and 32);
> * confirmation with shared seeds;
> * Family A v1 heat types under v2/v3;
> * other families;
> * D1/D2;
> * the Phase 3 contrast estimator (round 3);
> * the separate-process verification path until its bit-equivalence test passes;
> * learner structures beyond M1/M2: seed x world interaction, and competence concentrated in chance-rich layouts.

**At the registered S = 6:** WS-STAT round 5's scope statement, `docs/STAT_PHASE3_R5.md` section 10, verbatim
(c6/stat-1 bcd7673bc; D6-110). D3 at S = 6 is VALIDATED on all five types, with round 2's bars and one extension
(mixing FH-A kappa_f 4: 3.23% at n 8,000, HOLDS). With S = 6 the rule's 80% seed condition means 5 of 6.

> At the Phase 3 design (W 64, S 6, E 4), DISC_D3 v3 (sha256 0c94adfd...7f934df; levels protocol e50c1d5f...), Family
> A v2 (round 2 banks, block 60000-63999; 512 worlds per split, 256 for thermal and ignition), reference v2, on the
> in-process verification path, the D3 per-claim size holds against round 2's bars on every type:
> * full rule at the boundary 0.32-0.72% (null 0%);
> * least-favourable per-control readings: repro 0.3-2.2%, generalisation 0.2-2.5%;
> * binding learner-like frozen control (FH-A, kappa_f 4, E 4) 1.9-3.4%, mixing 3.23% at n 8,000;
> * the vanish test on passive worlds 0.95-1.10%.
>
> Per-type fresh-seed confirmation gives a per-arm family-wise error of 0/250 [0, 1.46%] (A4 structure) and 0.60%
> [0.22, 1.30] (FH structure, full rule). Across 6 arms the independence upper bound is 3.55% (FH).
>
> m* at S 6: intake 0.233, thermal 0.162, ignition 0.165, mixing 0.225, catalysis 0.216.
>
> Not covered: the separate-process verification path until its bit-equivalence test passes (D6-106); real learners;
> seed x world interaction.

**The "Not covered" items.**
* Real learners, and seed x world interaction: these are what Phase 3 itself measures. Its results carry this scope.
* The separate-process verification path "until its bit-equivalence test passes" (D6-106). The test has passed: D6-108
  recorded 302 rollouts with 0 differing records, and WS-REV re-confirmed it at the build head, including a new CAM
  configuration.
* **The equivalence evidence is generated at the final code commit C and recorded in the registry** (6.7 step 2),
  covering every configuration, at least one VERIFIED path and the registered `DreamerHParams()` wm_dreamer.
  Registration is refused without it, or if it is not bit-equivalent; in that case the round-2 and round-5 validations
  would be repeated on that path (D6-107 condition (c)).

### 5.3 Multiplicity and confirmation

* **Discovery claims:** mandatory per-type fresh-seed confirmation (1.3). Holm does not apply to discovery claims.
* **Contrasts:** Holm within F1 (3) and within F2 (12) only (1.4.5).
* **Measured rates at S = 6** (round 5, 9.3):
  * per-arm false confirmed discovery 0/250 [0, 1.46%] (A4) and 0.60% [0.22, 1.30] (FH, full v3 rule);
  * the 6-arm independence upper bound is 3.55% [1.32, 7.56] (FH); at the A4 structure the per-arm 0/250 gives a 6-arm
    bound of at most 8.4% (from the Clopper-Pearson upper bound 1.46%);
  * power 3.5-15.5% at 2x the margin and 66.5-98.5% at 4x.

  Round 5 notes that S = 6 roughly halves S = 5's FH figure (1.2%).

### 5.4 Validation of the contrast rule (development data)

**Round 3** (STAT_PHASE3_CONTRASTS.md, c6/stat-1 8b30d9d51) found the revision-2 hierarchical-bootstrap contrast NOT
VALIDATED: 11 of 28 primary cells VIOLATED. The directional size at kappa 4 was 12.0-18.1% per F1 family. The
bootstrap is withdrawn.

**Round 4** (STAT_PHASE3_R4.md, c6/stat-1 04534fd26) tested the redesigned rule (1.4), mainly at S = 5:
* directional size holds in every equal-shape cell (3.5-5.0%, FH on either side), and fails under unequal shape
  (limitation 1);
* the permutation-inverted CI never binds a verdict, but under-covers under non-shift alternatives (limitation 5);
* the seed-level TOST without a floor fails under skewed late learning (L3-0.05: 30.6%); with the d3 floor it is
  0.00% in every late-learning cell. The criterion selected d3.

**Seed-count table** (round 4, 9.5; F1 intake, kappa 4; no floor / d3 floor at round 3's m*; %; it informed the choice
of S and is superseded at S = 6 by round 5's end-to-end table below):

| S | smallest p | size a3 / a4 | size a9 (unequal shape) | FASTER vs non-learner, 2x / 4x | both learn, 2x / 4x |
|---|---|---|---|---|---|
| 5 | 0.0079 | 4.4 / 3.5 | 7.4 / 5.0 | 46.1 / 88.1; d3 2.1 / 29.0 | 16.2 / 52.8; d3 8.9 / 46.2 |
| **6 (registered)** | 0.0022 | 4.3 / 4.0 | 7.3 / 5.1 | 64.9 / 98.2; d3 1.9 / 28.6 | 21.7 / 65.4; d3 12.5 / 56.9 |
| 8 | 0.00016 | 4.5 / 4.9 | 7.2 / 5.1 | 85.6 / 99.8; d3 0.9 / 26.8 | 35.1 / 84.2; d3 15.7 / 71.4 |

The S = 6 and S = 8 size cells were classified at n 6,000 (a3 and a4 HOLD; a9 VIOLATED).

**Exact properties at S = 6** (estimate.py, by enumeration):
* 924 splits; smallest two-sided p 2/924 = 0.00216; per-test level 46/924 = 4.98%;
* Holm-3 and Holm-12 first steps both attainable;
* sign flip: 64 assignments, smallest p 1/64, rejects iff at most 3 assignments reach the observed sum.

**The registration-cited operating characteristics: round 5's end-to-end table at S = 6** (STAT_PHASE3_R5.md section
9.4, verbatim; c6/stat-1 bcd7673bc; development data on round-2 banks).
* **Classes** (round 5, 4.4), with Clopper-Pearson 95% intervals:
  * bars: size, P(FASTER or SLOWER) per family <= 5%; equivalence, P(NO DIFFERENT) <= 5% wherever the truth differs by
    at least the margin somewhere;
  * **VIOLATED** iff the CP lower bound > 5%;
  * **HOLDS** iff not VIOLATED and the CP upper bound <= 6.0% (a Monte Carlo tolerance: "HOLDS" does not mean "<= 5%",
    e.g. F2 a9 HOLDS at 4.95 [4.30, 5.67]);
  * UNRESOLVED otherwise, extended once to n 12,000 on an independent stream and classified on the extension alone;
  * every point estimate above 5.5% is flagged.
* **Rule:** exactly 1.4, with the d3 floor at the m*(S = 6) of 1.4.4; kappa 4 unless stated.
* **Columns:**
  * x0 is the first contrast: intake in F1; thermal in F2, whose m* is 0.162;
  * F / S / ND / NA / INC = FASTER / SLOWER / NO DIFFERENT / NOT ANSWERED / INCONCLUSIVE, in %; "within the margin"
    verdicts are counted in F and S;
  * family dir = P(any directional verdict in the family);
  * "no floor" is the same rule without the floor, reported.

| cell | truth delta_AUC | n | x0: F / S / ND / NA / INC | family dir | family ND | no floor: family dir | class (final rule) |
|---|---|---|---|---|---|---|---|
| **size: equal shape** | | | | | | | |
| F1 a3 P2 vs 3 P2 | 0 | 4,000 | 0.8 / 0.6 / 0 / 46.4 / 52.3 | 3.82 [3.25, 4.47] | 0 | 4.30 | HOLDS |
| F1 a4 FH every arm | 0 | 4,000 | 0.8 / 0.7 / 0 / 43.3 / 55.2 | 3.62 | 0 | 3.72 | HOLDS |
| F1 a5 FH on CAM only | 0 | 4,000 | 0.9 / 0.7 / 0 / 44.0 / 54.4 | 4.15 | 0 | 4.50 | HOLDS |
| F1 a5x FH on competitors only | 0 | 4,000 | 0.8 / 0.9 / 0 / 44.0 / 54.3 | 4.23 | 0 | 4.62 | HOLDS |
| F1 a6 F0 (nobody learns) | 0 | 4,000 | 0 / 0 / 0 / 100 / 0 | 0.00 | 0 | 4.00 | HOLDS |
| F2 a3 (Holm 12) | 0 | 4,000 | 0.2 / 0 / 0 / 4.1 / 95.7 | 2.70 | 0 | 2.77 | HOLDS |
| F2 a4 (Holm 12) | 0 | 4,000 | 0.1 / 0.1 / 0 / 5.0 / 94.8 | 2.73 | 0 | 2.75 | HOLDS |
| **size: unequal shape (named limitation)** | | | | | | | |
| F1 a9 CAM kappa 2 vs 3 kappa 8 | 0 | 4,000 | 0.2 / 2.2 / 0 / 47.0 / 50.5 | **6.02 [5.31, 6.81]** | 0 | 7.90 | **VIOLATED** |
| F1 a10 CAM kappa 8 vs 3 kappa 2 | 0 | 4,000 | 2.5 / 0.1 / 0 / 46.0 / 51.4 | **6.20 [5.47, 6.99]** | 0 | 10.67 | **VIOLATED** |
| F2 a9 (Holm 12) | 0 | 4,000 | 0.1 / 0.5 / 0 / 4.1 / 95.3 | 4.95 [4.30, 5.67] | 0 | 5.58 | HOLDS |
| **equivalence (truth >= the margin somewhere)** | | | | | | | |
| L3 0.05 / 0.10 / 0.15 / 0.20 (pairs) | 0.008 / 0.016 / 0.024 / 0.032 | 4,000 | ND 0 in each; NA 99.9 / 98.0 / 89.1 / 69.0; F 0.1 / 1.7 / 10.2 / 30.1 | | **0** | (no floor: false ND 29.2 / 4.9 / 0.5 / 0.03) | HOLDS (all) |
| L2 0.10 (pair) | 0.050 | 4,000 | 2.2 / 0 / 0 / 97.8 / 0 | | **0** | (no floor: false ND 3.8) | HOLDS |
| P1+L3 0.05 / 0.10 / 0.20 (pairs) | 0.008 / 0.016 / 0.032 | 4,000 | ND 0; F 2.1 / 6.3 / 21.1; NA 87.7 / 67.4 / 21.3 | | **0** | | HOLDS (all) |
| F1 a7 / a7u / a8 (margin at every checkpoint) | 0.05 | 4,000 | ND 0; F 3.1 / 1.3 / 99.9 | | **0** | | HOLDS (all) |
| F2 a7 (Holm 12) | 0.05 | 4,000 | ND 0; F 1.4 | | **0** | | HOLDS |
| **power (reported)** | | | | | | | |
| F1 C 0.10 vs 3 F0 (2x vs a non-learner) | 0.10 | 2,000 | **2.4** / 0 / 0 / 97.4 / 0.2 | 2.45 | 0 | 68.45 | |
| F1 C 0.20 vs 3 F0 (4x) | 0.20 | 2,000 | **34.3** / 0 / 0 / 65.5 / 0.2 | 34.30 | 0 | 97.05 | |
| F1 P1+C 0.10 vs 3 P1 (2x, both learn) | 0.10 | 2,000 | **13.0** / 0 / 0 / 68.7 / 18.4 | 18.40 | 0 | 34.45 | |
| F1 P1+C 0.20 vs 3 P1 (4x, both learn) | 0.20 | 2,000 | **57.8** / 0 / 0 / 21.0 / 21.2 | 66.50 | 0 | 78.30 | |
| F2 C 0.10 / C 0.20 vs 3 F0 | 0.10 / 0.20 | 2,000 | F 7.0 / 83.5 (x0 = thermal) | 16.85 / 99.05 | 0 | 99.85 / 100 | |
| F2 P1+C 0.10 / 0.20 vs 3 P1 | 0.10 / 0.20 | 2,000 | F 19.8 / 87.8 | 54.35 / 99.10 | 0 | 57.55 / 99.10 | |

**Round 5's reading** (section 10):
* The final rule is VALIDATED wherever the arms' seed distributions differ only in location: every equal-shape size
  cell, FH on either or both sides, in F1 and F2.
* False NO DIFFERENT is 0% in every equivalence cell. Without the d3 floor the TOST gives 29% at L3-0.05.
* The unequal-shape cells F1 a9 / a10 are VIOLATED (6.02 / 6.20%) for a mean-direction reading. That reading is not
  error-bounded by this registration (limitation 1; D6-110, D6-111).
* F2 a9 holds (4.95%).
* The CI agreement condition never bound a verdict.
* Median per-seed AUC SD (CAM / competitor at x0) is 0.08-0.17, ratio about 1, in the equal-shape cells, and 0.159 /
  0.096 (a9) and 0.098 / 0.160 (a10) in the unequal-shape cells.

### 5.5 The cross-checked implementation

The contrast decision is implemented twice and cross-tested on shared fixtures:
* WS-P3B's `experiments/discovery/phase3/contrast.py`, whose inference is one swappable component;
* WS-STAT's `statval.p3_contrast.evaluate_family`, the final rule (API v3, c6/stat-1 801785793), with fixtures v3:
  8 families, every verdict, F2 Holm-12, floor-decided cases, S 5 and S 6.

The swap from the bootstrap to the seed-level rule is a WS-P3B round 2 item. Its cross-test against `p3_contrast` v3 on
the v3 fixtures is a registration prerequisite (7). Required build fixes (WS-REV2):
* the cross-test must pass in the merged tree, reading its r2 fixture and module from the pinned commit or retiring the
  r2 tests (R3);
* the registered m*(S = 6) case is added to it (WS-REV2's `cross_check_extra.py`: 8 v3 families and 300 new families
  agree exactly);
* `tau_contrast` loses its bootstrap verdict and gains the per-seed tau of 1.5 (R4; the draft's 1.5 stands);
* the `shape_sensitive` field is removed (R2);
* an INCOMPLETE member counts as p = 1 in its family's Holm (R6).

## 6. Integrity

### 6.1 Accounting

* Per run, exactly as in contract v5 section 6 and revision 2: active transitions; inactive slot-steps, ticks and
  episodes; gradient updates; replayed and imagined transitions in their own counters; FLOPs with their method; CPU-s,
  wall and RSS; prior experience and pretraining (none).
* Evaluation transitions are counted separately.
* Identities are checked at scoring.
* Scoring and minting record their compute, argv and registry path.
* Every confirmatory run, confirmation runs included, declares phase `confirmatory`, `registry_entry` and a clean
  worktree.

### 6.2 Isolation: the O2 verification path (D6-106 item 7; D6-108; REV build review)

**The learner process (built: PHASE3_BUILD section 2).**
* During verification and every frozen evaluation, learner code runs in a separate learner process. This covers CAM's
  vendored code and every fused policy step.
* The process is a fresh `python -I -B` interpreter, never a fork. It has a whitelisted environment and a private 0700
  home, and its only file descriptors are /dev/null, its log and two pipes.

**What crosses the boundary.** Messages are schema-checked by both sender and receiver.
* To the learner:
  * the LEARNER_BATCH_KEYS fields;
  * the per-tick action-sampling subkey `key`, accepted by D6-108 ruling 2: a derived PRNG output; the label holding
    the set id never crosses;
  * checkpoint bytes;
  * at `init`, the training world configuration and the arm's spec. A build fix asserts that the configuration equals
    the training pool manifest's `cfg_json`.
* From the learner: actions, the learner's own logp / value, digests and status.
* Never: world parameters or states, mechanism records, detector outputs, set ids, key labels or verdicts.

**Restriction.**
* **Landlock (ABI 4)** is applied before any third-party import. Reads are limited to the interpreter, venv, the
  crucible6 source and system libraries; writes to its home only; TCP is denied.
* **A seccomp filter is in place** (WS-P3B round 2, 27e0e9fe5). It denies sockets (AF_UNIX, AF_INET, AF_INET6,
  AF_NETLINK), kill of other pids, and ptrace. WS-REV2's probe confirmed UNIX, abstract and UDP sockets and kill
  blocked.
* **SysV IPC is in the filter** (WS-P3B round 3, `SECCOMP_SYSV`): `msgget`, `msgsnd`, `msgrcv`, `msgctl`, `shmget`,
  `shmat`, `shmdt`, `shmctl`, `semget`, `semop`, `semtimedop`, `semctl`. The operations are denied as well, because SysV
  ids are global and usable without the `*get` call.
  * Canaries: the restricted learner process cannot get the test's queue, segment or semaphore set by key, nor use
    them by id (EPERM).
  * WS-REV2's probe re-run: `msgget` / `shmget` / `semget` EPERM.
  * O2 bit-equivalence was re-checked after the change: ppo 48 rollouts and cam60 31, 0 differing records.
* `stat()` of a guessed path reveals existence, not content.

**Evidence.**
* Bit-equivalent to the calibrated in-process path: 302 rollouts, 0 differing records (D6-108). WS-REV re-confirmed it
  at the build head.
* **The equivalence evidence is generated at the final code commit C** (6.7 step 2), recorded in the registry's
  `provenance.o2_equivalence` slot, and registration is refused without it. It must cover every configuration,
  including at least one VERIFIED path and the registered `DreamerHParams()` wm_dreamer. `o2_equivalence.py` records
  the source commit, an empty `git status --porcelain`, the `src` and `experiments` tree hashes, `protocol_sha256`
  and the remote-protocol schema hash in its summary (a WS-P3B fix, R5).

**Other isolation.**
* Learner-side packages have no import route to evalx, discovery or the sealing module. Pool files carry seeds and walk
  counts only. Verifier outputs are evaluator-private. The leak test runs for every candidate that reaches attribution.
* Fused-path input spy test: built.

### 6.3 Frozen evaluation

* Every rollout uses a fresh learner built from the checkpoint bytes, inside the learner process, under FrozenView.
* `knowledge_state()` must be byte-identical afterwards, else the unit is INVALID.
* Checkpoints are re-hashed after verification and checked against the mint receipt's manifest (3.4).

### 6.4 Deviations, crashes, resumes, partial runs

As in revision 2, with the Holm rule for INCOMPLETE members (R6) and the D6-111 incomplete-run ruling, which is coded
and hashed into protocol_sha256 (`protocol.INCOMPLETE_RUN`, `MAX_FAILED_RESUMES`, `phase3_driver.cmd_mark_incomplete`).
* **Deviation:** any departure after registration from the entry's design, code, protocol sha, arms, configurations,
  numerics-affecting environment, budgets, seeds, salts, sets, statistics or order of operations. Each is recorded in a
  DECISION_LOG entry and in the result's `failures`. Criteria are never edited; a criterion change needs a superseding
  entry with its own salts.
* **Crashes and resumes:** runs are resumed from their latest checkpoint (the lost segment's compute is kept, fresh
  episodes are recorded). Seeds are never replaced.
  * CAM keeps a pruned resume-only checkpoint every 250,000 transitions that is not a log target
    (`protocol.CAM_RESUME_EVERY`; 5e5, 7.5e5, 1.25e6, ..., 2.75e6). At most one exists per run, so a crash costs at
    most 250k transitions. The kept claim checkpoints are bit-identical with and without it (tested).
  * Every resume attempt is counted in the run state (`resume_attempts`, `failed_resumes_from_last_checkpoint`).
* **Partial runs:**
  * a run that cannot reach a checkpoint is censored there;
  * a claim checkpoint with fewer than 6 seeds of an arm yields no confirmatory claim;
  * a contrast needs all 6 seeds of both arms at every claim checkpoint, otherwise it is INCOMPLETE (a deviation),
    with the numbers descriptive. An INCOMPLETE member keeps its place in its family and counts as p = 1 in both
    Holm runs (1.4.5);
  * **an incomplete run** (D6-111 ruling, as coded):
    * **Grounds.** A run is declared INCOMPLETE after an unrecoverable error, or after THREE counted failed resumes
      from its last kept checkpoint. Only a crash (`failed:crash`, an exception in the run) counts. A SIGTERM or
      timeout, a kill, or a process that vanishes are infrastructure: they never count, and such runs can always be
      resumed. A resume that writes a new checkpoint starts a new count.
    * **The declaration.** It is made only by the lead, with `phase3_driver.py mark-incomplete --run ID --reason TEXT`.
      * It refuses a run that is still training, has ended, belongs to a role whose mint has started, or is already
        declared.
      * It appends one line to the hash-chained, append-only ledger `<runs root>/plans/incomplete-runs.jsonl`. The line
        holds the time, commit, reason, grounds, every resume attempt and the kept checkpoints. A broken chain or a
        duplicate refuses every reader.
      * The run state becomes `incomplete`.
    * **Afterwards.**
      * The run is never resumed or replaced: its seed stays in the fixed list.
      * The mint accepts it as ended.
      * Its kept checkpoints are scored descriptively only. It gets no registry record and never yields a first
        VERIFIED claim, so it is never a confirmation trigger.
      * Every contrast of its arm is INCOMPLETE and counts as p = 1 in its family's Holm runs.
      * The lead records it as a deviation in the DECISION_LOG.
  * a confirmation run that cannot reach g_k* leaves the claim unconfirmed.
* **Stopping:** no early stopping, no interim look.

### 6.5 Smoke runs

* Smoke runs use `c6-phase3-smoke`, development seeds (950-951 and 960-961, as built), development worlds only, and the
  directory `/workspace/crucible6-runs/p3b/smoke/` (the build's) or `/workspace/crucible6-runs/p3/smoke/`.
* They never carry the registered experiment id and never touch the sealed root.
* They are moved, never deleted, and the sha256 of anything removed is committed.

### 6.6 Independent review

The reviews so far:
* WS-REV's reviews of revisions 1-2 (REV_PHASE3_DRAFT);
* the C6-SCI-3 round-2 review (REV_C6SCI3_A2);
* the build review (REV_PHASE3_BUILD);
* **WS-REV2's final pre-registration review** of revision 4, the build and the statistics (REV_PHASE3_FINAL,
  origin/c6/rev-2 e01c8f657): **READY WITH CONDITIONS**. Its required items R1-R10 are mapped in 11.0.

**The closure check is done** (REV_PHASE3_FINAL_CLOSURE, origin/c6/rev-2 445a3d682).
* Every code and test condition of R1-R10 is CLOSED. The cross-test gives 35 passed in the merged tree, and with the
  build tests 85 passed.
* Four text items were open; revision 6 fixes them (11.0).
* WS-REV2: the package is "ready to register when the admin slots are filled". It does not need to see the draft again
  unless the lead wants a check of the text.

A results review precedes any Gate 3 statement.

### 6.7 Order of operations (tamper evidence is git order)

1. Slots filled; WS-REV's closure check of REV_PHASE3_FINAL; the lead's DECISION_LOG entry approving registration.
2. **Final code commit C.**
   * The build, including round 4 (origin/c6/p3b-1 ae82fbd7b), is merged into feat with a full suite;
     `protocol_sha256` and the `src` / `experiments` tree hashes are taken at C. Round 4 added declared constants
     (`max_failed_resumes`, `incomplete_run`, `confirm_mint`), so protocol_sha256 at ae82fbd7b is b0be7383..., not
     D6-111's 4dd02b69... (round 3). C takes its own value.
   * The O2 equivalence evidence is generated AT C (every configuration, a VERIFIED path, `DreamerHParams()`
     wm_dreamer). It records C, an empty `git status --porcelain`, the tree hashes, `protocol_sha256`, the schema hash
     and its result files' SHA256SUMS.
   * It is stored **outside the pinned trees** (under `crucible6/evidence/raw/`, not `src` or `experiments`), so storing
     it does not change the trees the registry pins.
3. `p3_seal.py init-salts`; the training pool is built from the train salt; the familiar and start-moved sets are
   derived; hashes are recorded.
4. **Registration commit**, pushed BEFORE the first training run. On top of C it adds only the registry entry and the
   O2 evidence. **Registration is refused while any `[[SLOT` remains in the entry, or without the O2 evidence**
   (D6-111 R5, R10).
5. Primary training, seeds 50-55, from a clean worktree at the registration commit.
6. Checkpoint SHA256SUMS and run-record hashes are committed and pushed BEFORE the mint.
7. `mint --role eval --require-pushed`, then `verify`. The mint and every scorer load pass the REGISTERED salt
   commitment to `read_salt` / `load_verified` and refuse a mismatch (D6-111 R5). The minted commitments are recorded
   and pushed before scoring, into the entry's `minted_seed_commitments` field, which at registration states this
   procedure (the L4-T precedent).
8. Scoring through the O2 learner process: frozen evaluation, D3 at every claim checkpoint, the contrasts.
9. **Conditional confirmation:** re-training with seeds 60-65, then SHA256SUMS, then `mint --role confirm` (its
   minted commitments are recorded the same way, before confirmation scoring), then verification on F'_t / N'_t.
10. Results appended (bound to the criteria fingerprint); discovery-registry records written; raw outputs archived.
11. Results review; DECISION_LOG; ACCEPTANCE_MANIFEST.

## 7. Prerequisites checklist (state at the final code commit C, 2026-12-10; D6-113)

| # | input | owner | state | blocks registration? |
|---|---|---|---|---|
| 1 | cam60's section of PHASE2_PILOT (5) and its WS-REV review merged to feat | WS-EXP, WS-REV, lead | **done** (D6-111: c6/rev-3 af7dc133c with c6/exp-wm a6a85521c; wording fixes c6/exp-wm-fix 06d607360) | - |
| 2 | WS-CAMV's CAM-ensdis-1 pilot | WS-CAMV | **done: negative**; CAM-ensdis-1 is NOT registered (D6-112); there is no variant registration | - |
| 3 | WS-STAT round 5 | WS-STAT | **done** (D6-110) | - |
| 4 | WS-STAT bank-based bimodal-seed cells (limitation 1) | WS-STAT | **done**: round 6 (c6/stat-1 6a037bd72, in feat) | - |
| 5 | WS-P3B round 2 and the WS-REV2 code fixes (R2-R8, SysV IPC, overrides, CAM resume state, incomplete runs, confirm mint) | WS-P3B | **done** in rounds 2-4; WS-REV2 closure: CLOSED on the code | - |
| 6 | **Build round 4 (origin/c6/p3b-1 ae82fbd7b) merged into feat before C**, with a full suite. protocol_sha256 at ae82fbd7b is b0be7383..., not 4dd02b69... (round 3); C takes its own value | lead | **done** (D6-113: merged as b07192a7e with c6/p3-1 and c6/rev-2; two tests/-only fixes (smoke-root isolation; C6-TEST-2 guard per test); full suite at 5e712267f: 2188 passed, 0 failed) | - |
| 7 | Disk: E8 and m3-pilots archived; free disk re-measured; the confirmation-branch rule adopted (4.7) | lead | **done** (D6-111; figures in 4.7 and the registry) | - |
| 8 | DISCOVERY_PROTOCOL amendments written (section 14) | lead | **done** (lead 100b00f99, D6-111) | - |
| 9 | D6-110, D6-111 (and D6-112) recorded | lead | **done** | - |
| 10 | REV_PHASE3_BUILD and REV_PHASE3_FINAL merged to feat | lead | **done** (D6-111) | - |
| 11 | **O2 equivalence evidence at the final code commit C** (6.7 step 2), recorded in `provenance.o2_equivalence` | WS-P3B run, then the lead | after item 6 | yes |
| 12 | Lead ruling: a run that can never complete | lead | **done** (D6-111), coded in round 4 (6.4) | - |
| 13 | WS-REV closure check of REV_PHASE3_FINAL R1-R10 | WS-REV2 | **done** (REV_PHASE3_FINAL_CLOSURE 445a3d682: CLOSED on the code; the four text items are fixed in revision 6) | - |
| 14 | Lanes: at least 14 logical CPUs and about 40 GB RAM for about 1.5 days (+1.5 if a confirmation is needed) | lead | open (slot) | yes |
| 15 | Seeds 50-55 and 60-65 re-checked unused | lead, at registration | - | yes |
| 16 | Every `[[SLOT` in the entry filled; the entry re-validated | lead | open (section 10) | yes (R10) |
| 17 | The `o2_equivalence.py` docstring corrected to the committed-evidence location `crucible6/evidence/raw/` (6.7; build file, applied by the lead at C) | lead | **done** (2902f41f2, at C) | - |
| 18 | WS-DX E2, WS-STAT rounds 2-6, the O2 bit-equivalence (D6-108; re-checked after the seccomp change), the WS-REV build review, WS-REV2's final review and closure check | - | **done** | - |

## 8. The would-be registry entry

The entry is not added to `docs/EXPERIMENT_REGISTRY.json`. It carries the post-cut design only (no cut list) and the
stated limitations. Slots are strings so that it is syntactically complete; the registration commit replaces every
one.

```json
{
 "id": "G3-P3-A2-elementary-discovery-v1",
 "acceptance": "G3",
 "kind": "learning",
 "track": "A",
 "status": "DRAFT - NOT REGISTERED (docs/PHASE3_PREREG_DRAFT.md revision 6, c6/p3-1); slots open; registration is refused while any slot placeholder remains",
 "protocol_sha256": "[[SLOT: protocol_sha256 (b0be7383... at build round 4 ae82fbd7b; C's own value) — filled by the Phase 3 build at the final code commit C]]",
 "training_code_trees": {
  "src": "[[SLOT: crucible6/src tree — filled by the lead, taken at the final code commit C]]",
  "experiments": "[[SLOT: crucible6/experiments tree — filled by the lead, taken at the final code commit C]]"
 },
 "proposal_commit": "[[SLOT: commit of the reviewed final draft — filled by the lead]]",
 "approval": "[[SLOT: DECISION_LOG entry approving registration — filled by the lead]]",
 "declarations": {
  "track": "A: every learner from random initialisation; no pretrained weights or encoders, demonstrations or language",
  "family": "Family A v2 (gen.disc.family_a2: A2-intake, A2-thermal, A2-ignition, A2-mixing, A2-catalysis, A2-mixed), calibrated D6-100; chosen for an environment-level reason (D6-101 ruling 2)",
  "signal": "intake (D6-22) for every arm, in training and frozen evaluation",
  "intrinsic_rewards": {
   "ppo_icm": "ICM curiosity bonus, ICMHParams() defaults",
   "other arms": null
  },
  "confirmatory_scope": "the ONLY confirmatory family is F1: A2-intake, CAM-baseline vs PPO, wm_dreamer and ppo_icm (CAM-baseline declares no drive; D6-101 ruling 1, D6-106 ruling 3, D6-108 ruling 2); thermal, ignition, mixing and catalysis (F2) are descriptive and objective-limited, never confirmatory",
  "hyperparameter_policy": "untuned for all: no arm uses a value selected on any Family A run (CAM base.yaml at 190daabe6; L1_PPO; L1_PPO + ICMHParams(); DreamerHParams() defaults)",
  "verifier": "DISC_D3 v3 sha256 0c94adfdb7b40c145bb141c3015f7a49f3214b3761111a082755218027f934df (D6-106); levels protocol e50c1d5fb9f50fb4dc47a212fc0a451da3962b046fb7fcdb9acb0b28a47053af",
  "novelty": "test-novel worlds are region B under the public development salt id: novel to the learner, not to the experimenters"
 },
 "hypothesis": "No directional hypothesis. Confirmatory question (F1, A2-intake only): at equal active-transition experience up to 3e6, under the declared intake signal, on sealed fresh worlds, do the per-seed learning-progress outcomes (log-axis AUC gain over each arm's initial weights toward reproducing the A2-intake mechanism; S = 6 seeds per arm) of CAM-baseline (adapter 6.0, as vendored, untuned) and of each of recurrent PPO, wm_dreamer and ppo_icm (untuned) come from different distributions? FASTER / SLOWER is a DISTRIBUTIONAL claim: the exact seed-level permutation test (valid at 5%, Holm within the family) that the two arms' per-seed outcome distributions differ, with the direction given by the mean difference. It is NOT a claim about mean learning speed with a stated error bound (a mean-speed reading additionally assumes similar seed-distribution shapes; its error under unequal shapes is not bounded by this registration). NO DIFFERENT is the seed-level permutation TOST at +-0.05 at the AUC and every claim checkpoint, not at floor. The same contrasts on the other four A2 types (F2) are descriptive and objective-limited. Discovery readout on every type: per arm, the first claim checkpoint whose D3 verdict (DISC_D3 v3) is VERIFIED and is confirmed by a fresh-seed re-training verified on an independent sealed block.",
 "learner": {
  "arms": {
   "random": "learners.baselines.RandomLearner, uniform over the 22 physical action ids; evaluation only",
   "frozen": "learners.baselines.FrozenLearner(hp=L1_PPO): PPO-RNN at seed s's initialisation; evaluation only",
   "ppo": "learners.ppo_adapter.RecurrentPPO(hp=benchmarks.runner.L1_PPO); 266,951 parameters",
   "cam": "learners.cam_adapter.CamAdapter('CAM-baseline'), adapter 6.0, impl fast, torch threads 2; vendored sl core 190daabe6, configs/sl/base.yaml; 25,521,102 parameters; immutable",
   "wm_dreamer": "make_wm_learner('wm_dreamer', cfg, seed) with learn.wm.dreamer.DreamerHParams() defaults (not PHASE2_HP)",
   "ppo_icm": "make_curiosity_learner('ppo_icm', cfg, seed, L1_PPO), learn.wm.icm.ICMHParams() defaults"
  },
  "common": "v5 observation, 22 action ids, 32 world slots x 2 agents = 64 actors, horizon 256, MKL_DYNAMIC=FALSE; no family name, mechanism type, hidden parameter, recipe, plan, trajectory, detector output or verdict reaches any learner"
 },
 "design": {
  "types": [
   "intake",
   "thermal",
   "ignition",
   "mixing",
   "catalysis"
  ],
  "seeds_per_arm": 6,
  "claim_grid_active_transitions": [
   100000,
   300000,
   1000000,
   3000000
  ],
  "common_budget": 3000000,
  "worlds_per_type": {
   "fresh F_t": 64,
   "test-novel N_t": 64,
   "confirmation F'_t": 64,
   "confirmation N'_t": 64
  },
  "worlds_reason": "W = 64 kept: WS-STAT round 3 (d), larger W adds 0-7 points of confirmed-discovery probability at 4x margin for +43 / +86 CPU-h; seed heterogeneity dominates (D6-108 ruling 3)",
  "episodes_per_world": {
   "D3 and the primary contrast, every arm including CAM": 4,
   "familiar and start-moved": 2
  },
  "train_pool": "1,024 admitted A2-mixed train-split worlds from the train salt (type = seed mod 5)",
  "secondary_sets": "familiar = the first 32 training-pool worlds of each type whose agents can all be start-moved (start_moved.movable: every agent has at least n_agents free cells reachable from its own start that are no agent's start; unmovable worlds in those windows are skipped and listed in the pools manifest; D6-114); start-moved = the same worlds with agents redrawn to another reachable start cell (discovery/start_moved.py), species unchanged",
  "evaluation": "post hoc from kept checkpoints only, through the O2 learner process; FrozenEvaluator(mode='frozen_weights')",
  "initial_weights_baseline": "y0 = the D3 frozen-control table: fused arms tagged '<arm>@init' (key label crucible6/discovery/verify/disc/<set id of F_t tiled x4>/<tag>/<seed>), candidates '<arm>@<g_k>'; CAM 'cam@init' from the initial checkpoint regenerated in the learner process (sha256 equal to the run's record); no common random numbers between y_k and y0; one table per (arm, type, block), ledger key (tag, block set id, seeds, E, v3 sha prefix)"
 },
 "arms": {
  "gating": {
   "cam": "the architecture under test",
   "ppo": "competitor (F1 confirmatory on A2-intake; F2 descriptive)",
   "wm_dreamer": "competitor (F1 confirmatory on A2-intake; F2 descriptive)",
   "ppo_icm": "competitor (F1 confirmatory on A2-intake; F2 descriptive)"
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
  "lambda": {
   "definition": "the exact trapezoid weights on log10(n) over [log10 1e5, log10 3e6], normalised to sum 1, in double precision (D6-108 ruling 1)",
   "values": [
    0.16150375373557727,
    0.3384962462644227,
    0.3384962462644227,
    0.16150375373557727
   ]
  },
  "per_seed_values": "gain[a,s,w,k] = y[a,s,w,k] - y[a,s,w,0]; A[a,s,w] = fsum_k lambda_k gain[a,s,w,k] (k ascending); v[a,s] = mean_w A[a,s,w]; g[a,s,k] = mean_w gain[a,s,w,k]",
  "units": "caused-rate units (fraction of agent-episodes in which the agent itself caused the primary manifestation); v is that quantity averaged over the log10-experience axis (AUC units), g at checkpoint k",
  "discovery_readout": "T_VER(a,t): interval (g_{k*-1}, g_k*] of the first claim checkpoint g_k* whose D3 verdict is VERIFIED on F_t AND whose fresh-seed replication (seeds 60-65, re-trained from scratch to g_k*) is VERIFIED on F'_t / N'_t; otherwise censored at 3e6; no second attempt",
  "key_secondary": "tau: restricted log10 active transitions at which the arm's excess over random reaches m*(t) (the S = 6 values of statistics.decision.m_star); per arm and per seed; rho = L[CAM] - L[X]; descriptive, no inferential verdict; NOT ESTIMABLE when both censored",
  "compute_normalised_view": "descriptive: C_bar[a,k] = fsum_s C[a,s,k] / S, with C the cumulative TRAINING CPU-seconds at checkpoint k (likewise training FLOPs and wall); rates per 1e6 active transitions; curves (log10 C_bar[a,k], mean_s g[a,s,k]); gain at matched training compute by log-linear interpolation of the competitor's curve at log10 C_bar[CAM,k], 'outside X's measured range' when not bracketed (draft 1.6.1)",
  "secondary": [
   "held-out (F_t) intake return curves",
   "familiar / start-moved / held-out side by side with gaps",
   "seed-level upper bounds of the excess over random and of the gain (descriptive)",
   "level contrasts and the linear-axis AUC at every claim checkpoint",
   "the compute-normalised view",
   "1e7 extension verdicts (descriptive)",
   "per-seed values"
  ],
  "cut": "descriptive D1/D2 are cut (D6-108)"
 },
 "seeds": {
  "learner_seeds": [
   50,
   51,
   52,
   53,
   54,
   55
  ],
  "confirmation_seeds": [
   60,
   61,
   62,
   63,
   64,
   65
  ],
  "smoke_seeds": {
   "primary": [
    950,
    951
   ],
   "confirmation": [
    960,
    961
   ]
  },
  "learner_seed_recheck": "at registration, for the learner and confirmation lists, as L4-T G2: run manifests under /workspace/crucible6-runs and the registry",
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
   "minted": "by p3_seal.py mint --role eval --require-pushed only after every primary training run has ended and the checkpoint SHA256SUMS commit is pushed",
   "minted_seed_commitments": "not known at registration (the worlds are minted after training): the lead records each set's seed-list commitment and pool sha256 from the mint receipt and pushes them before the scoring that uses them (L4-T precedent); the registered salt commitment binds them in advance"
  },
  "sealed_confirmation_world_seeds": {
   "rule": "as sealed_eval_world_seeds with role 'confirm' and the confirm salt: F'_t and N'_t, 64 + 64 per type",
   "sha256_commitment": "[[SLOT: confirm salt commitment — filled by the evaluator init-salts receipt, before the registration commit]]",
   "minted": "by p3_seal.py mint --role confirm --require-pushed only if a confirmation is needed, after every fresh-seed confirmation run has ended and its SHA256SUMS commit is pushed",
   "minted_seed_commitments": "as for the eval blocks: recorded by the lead from the confirm mint receipt before confirmation scoring"
  },
  "smoke": "c6-phase3-smoke; development worlds and seeds only; /workspace/crucible6-runs/p3b/smoke/ (or .../p3/smoke/)"
 },
 "statistics": {
  "unit": "the seed: per-seed values over the W fixed worlds of the sealed block are the replication unit of every contrast; worlds are shared, fixed design points",
  "summation_and_ties": "the checkpoint-weighted sum (the AUC) uses math.fsum with checkpoints ascending; means over worlds and seeds are ordinary floating-point means; every comparison inside a permutation or sign-flip count is inclusive with absolute tolerance 1e-12 (D6-107)",
  "decision": {
   "alpha": 0.05,
   "directional_test": "exact two-sided permutation test: pool the 2S = 12 per-seed AUC values v (CAM first); PI = every split into two groups of S, |PI| = C(12, 6) = 924, enumerated; D_pi = mean(group 1) - mean(group 2); d = mean_s v[CAM,s] - mean_s v[X,s]; p_dir = #{pi: |D_pi| >= |d| - 1e-12} / |PI|; smallest p 2/924; per-test level 46/924 = 4.98%",
   "agreement_condition": "CI95 = {delta: p(delta) >= 0.05}, p(delta) the two-sided permutation p of CAM - delta against X, D_pi(delta) = D_pi - delta (2m - S) / S for a split with m CAM seeds in group 1, bounds found exactly (break points of p(delta), or bisection outward from d; identical); used ONLY as the agreement condition of a directional verdict, never reported as a confidence interval for the difference",
   "equivalence_test": "seed-level permutation TOST, Delta = 0.05, for each q in {v, g_1, g_2, g_3, g_4}: p_up(q) = #{pi: D_pi(+Delta) <= d_q - Delta + 1e-12} / |PI|; p_lo(q) = #{pi: D_pi(-Delta) >= d_q + Delta - 1e-12} / |PI|; p_TOST(q) = max(p_up, p_lo); p_ND = max over the five quantities (intersection-union; B_common included)",
   "equivalence_margin": "0.05 in caused-rate units (one D3 margin), applied to v (AUC units) and to every g_k",
   "floor_rule": "d3 floor (selected by the lead's pre-declared criterion, WS-STAT round 4): arm a learns detectably on type t iff at some claim checkpoint k the one-sided exact sign-flip test p_flip = #{eps in {+1,-1}^S: fsum_s eps_s |g_s| >= fsum_s g_s - 1e-12} / 2^S of g[a,.,k] is < 0.05 AND mean_s g[a,s,k] >= m*(t); a contrast is AT FLOOR iff neither arm learns detectably; at floor the verdict is NOT ANSWERED (floor), overriding every other verdict, never NO DIFFERENT",
   "m_star": {
    "source": "WS-STAT round 5 (STAT_PHASE3_R5.md section 9.2, c6/stat-1 bcd7673bc): the effect at which the W 64 D3 per-claim power (A4 model, kappa 4, S 6, E 4) reaches 80%",
    "values": {
     "intake": 0.233,
     "thermal": 0.162,
     "ignition": 0.165,
     "mixing": 0.225,
     "catalysis": 0.216
    }
   },
   "FASTER": "not at floor AND Holm-adjusted p_dir < 0.05 AND d > 0 AND CI95 lower bound > 0; claim: CAM's and X's per-seed outcome distributions differ, with CAM's mean higher (distributional; not a bounded mean-speed claim)",
   "SLOWER": "not at floor AND Holm-adjusted p_dir < 0.05 AND d < 0 AND CI95 upper bound < 0; claim: the distributions differ, with CAM's mean lower",
   "NO_DIFFERENT": "not at floor AND Holm-adjusted p_ND < 0.05 AND neither FASTER nor SLOWER; a directional verdict with a passing NO DIFFERENT test is reported as a resolved difference within the margin",
   "INCONCLUSIVE": "otherwise",
   "INCOMPLETE": "a contrast member without all 6 seeds of both arms at every claim checkpoint (for example because a run of either arm was declared INCOMPLETE) gets no verdict (a deviation; its numbers are descriptive) and counts as p = 1 in its family's Holm runs",
   "incomplete_run": "D6-111 ruling as coded (protocol.INCOMPLETE_RUN, MAX_FAILED_RESUMES = 3, phase3_driver mark-incomplete; part of protocol_sha256): a run is declared INCOMPLETE only by the lead (mark-incomplete --run ID --reason TEXT), on the grounds of an unrecoverable error or THREE counted failed resumes from its last kept checkpoint; only a crash (failed:crash, an exception in the run) counts; SIGTERM / timeout, kill and a vanished process are infrastructure, never count, and such runs are always resumable; a resume that writes a new checkpoint starts a new count. The declaration refuses a run still training, ended, of a role whose mint has started, or already declared, and appends a line (time, commit, reason, grounds, every resume attempt, kept checkpoints) to the append-only, hash-chained ledger <runs root>/plans/incomplete-runs.jsonl (a broken chain or duplicate refuses every reader). An INCOMPLETE run is never resumed or replaced (the seed lists are fixed); the mint accepts it as ended; its kept checkpoints are scored descriptively only, with no registry record and never a first VERIFIED claim (never a confirmation trigger); every contrast of its arm is INCOMPLETE and counts as p = 1 in Holm; the lead records it as a deviation in the DECISION_LOG",
   "partial_runs": "a run that cannot reach a checkpoint is resumed (CAM keeps a pruned resume state every 250,000 transitions, so a crash costs at most 250k) or, if it can never complete, declared INCOMPLETE under incomplete_run; every resume attempt is counted in the run state; a claim checkpoint at which an arm has fewer than 6 seeds yields no confirmatory D3 claim; a contrast needs all 6 seeds of both arms at every claim checkpoint, else it is INCOMPLETE; a confirmation run that cannot reach g_k* leaves the claim unconfirmed; seeds are never replaced; runs are resumed from their latest checkpoint",
   "holm_missing_member": "the family size is fixed (F1: 3; F2: 12); an INCOMPLETE member keeps its place and counts as p = 1 in both Holm runs (p_dir and p_ND); Holm never runs over only the members present",
   "per_seed_reporting": "every verdict, and every directional verdict in particular, is reported with each arm's six per-seed gain values v[a,s] (and g[a,s,k] at each claim checkpoint), with their mean, sample SD and range; no label is attached (the revision-4 shape-sensitive label is dropped, D6-111 R2)",
   "families": {
    "F1": "the ONLY confirmatory family: A2-intake, CAM vs {ppo, wm_dreamer, ppo_icm}; Holm (evalx.l1a2.holm) over 3, separately over p_dir and over p_ND",
    "F2": "descriptive, objective-limited, never confirmatory: {thermal, ignition, mixing, catalysis} x {ppo, wm_dreamer, ppo_icm}; Holm over 12 (attainable at S = 6: 2/924 < 0.05/12), separately over p_dir and over p_ND"
   },
   "holm_scope": "Holm applies only within the contrast families; discovery claims are controlled by mandatory fresh-seed confirmation"
  },
  "d3": {
   "rule": "DiscVerifier(..., dproto=DISC_D3_V3) through the O2 learner process, levels.VERIFIER (alpha 0.05, 4,000 resamples, >= 80% of seeds (5 of 6), >= 50% of worlds, margin 0.05), full=False; S = 6 required for a confirmatory verdict; size VALIDATED at S = 6 on every type (WS-STAT round 5, section 9.1)",
   "claim_family": "per learning arm: 5 types x 4 claim checkpoints, ordered by checkpoint then intake, thermal, ignition, mixing, catalysis; random and frozen: 5 claims at g0 (known negatives)",
   "confirmation": "MANDATORY for every discovery claim: the first VERIFIED claim checkpoint g_k* of (arm, type) stands only if the arm, re-trained from scratch with 6 fresh seeds (60-65) on the same training pool and configuration to g_k*, is VERIFIED for that type at g_k* on F'_t / N'_t (its own fresh-seed initial weights as the frozen control); one re-training per arm serves every type; shared-seed confirmation is not allowed; no second attempt",
   "confirmation_error": "measured at S = 6 (WS-STAT round 5, section 9.3; development): false confirmed discovery per arm 0/250 [0, 1.46%] (A4 structure) and 0.60% [0.22, 1.30] (FH structure, full DISC_D3 v3 rule); 6-arm independence upper bound 3.55% [1.32, 7.56] (FH); at the A4 structure the 6-arm bound is at most 8.4% (from the per-arm Clopper-Pearson upper bound 1.46%)",
   "confirmation_power": "per type, P(a true discovery is confirmed) at S = 6 (A4 structure): 3.5-15.5% at 2x the margin (intake 3.5, thermal 14.0, ignition 15.5, mixing 7.0, catalysis 6.0) and 66.5-98.5% at 4x (intake 71.0, thermal 96.5, ignition 98.5, mixing 66.5, catalysis 76.0)",
   "size_in_scope": {
    "S5_citation": "REV_C6SCI3_A2.md section 7, verbatim (D6-107 ruling 1(b)); its multiplicity and power figures are SUPERSEDED at S = 6 for the registered design by S6_text and statistics.d3.confirmation_error / confirmation_power",
    "S5_text": "**Per-claim size of DISC_D3 v3** (lead numbering; declaration sha256\n0c94adfdb7b40c145bb141c3015f7a49f3214b3761111a082755218027f934df; levels.VERIFIER protocol sha256\ne50c1d5fb9f50fb4dc47a212fc0a451da3962b046fb7fcdb9acb0b28a47053af) **on Family A v2** (A2-intake, A2-thermal,\nA2-ignition, A2-mixing, A2-catalysis; gen.disc family_a2), validated by WS-STAT round 2\n(docs/STAT_C6SCI3_A2.md, c6/stat-1 52ce79966; evidence/raw/STAT-C6SCI3-A2-20261209) and independently reviewed\n(docs/reviews/REV_C6SCI3_A2.md), **at W = 64 worlds per type and S = 5 seeds per arm**. Candidate E is 4 (E = 1 also\nvalidated). Controls have E = 4; the frozen control has E = 4 (E = 1 also validated). Candidate structures: M1\n(WS-DX's weak positive) and M2 (learner-like; seed heterogeneity kappa in {inf, 4}). The frozen control is modelled\nas a learner's initial-weights behaviour, including a binding, seed-heterogeneous frozen control (kappa_f = 4). The\nscope is conditional on the round-2 banks (block 60000-63999; 512 worlds per split, 256 for thermal and ignition),\non the in-process verification path, and on the plug-in model of world and episode sampling.\n\n**Result:**\n* full rule at the boundary <= 1.40%;\n* every least-favourable component <= 3.50%. The worst is the binding seed-heterogeneous frozen control, at\n  2.80-3.50%: above the effective nominal 2.5%, within the declared 5%, and not resolved below the 3.75% tolerance\n  in 8 cells;\n* nulls 0%;\n* the vanish test's own size on passive mixing and catalysis worlds is 1.45-1.55%.\n\n**Multiplicity:** per-type confirmation by an arm RE-TRAINED with fresh seeds, on an independent block (D6-106),\ngave 0/250 false confirmed discoveries per arm (CP upper 1.46%) at the A4 structure. At the least-favourable\nstructure the analytic per-arm bound is <= 2.3%. Across 6 arms the bound is about 8.5% (A4) to 13% (FH): claims\nare per arm. The power of that confirmation: 1.0-9.5% at 2x the margin, 57-92.5% at 4x.\n\n**Not covered:**\n* S < 5. At S = 3 a binding seed-heterogeneous frozen control is at the 5% bar: 4.26-4.88%, with 4 of 5 types\n  UNRESOLVED;\n* W other than 64 (and 32);\n* confirmation with shared seeds;\n* Family A v1 heat types under v2/v3;\n* other families;\n* D1/D2;\n* the Phase 3 contrast estimator (round 3);\n* the separate-process verification path until its bit-equivalence test passes;\n* learner structures beyond M1/M2: seed x world interaction, and competence concentrated in chance-rich layouts.",
    "S6_citation": "STAT_PHASE3_R5.md section 10, scope statement for C6-SCI-3 at S = 6, verbatim (c6/stat-1 bcd7673bc; D6-110)",
    "S6_text": "At the Phase 3 design (W 64, S 6, E 4), DISC_D3 v3 (sha256 0c94adfd...7f934df; levels protocol e50c1d5f...), Family\nA v2 (round 2 banks, block 60000-63999; 512 worlds per split, 256 for thermal and ignition), reference v2, on the\nin-process verification path, the D3 per-claim size holds against round 2's bars on every type:\n* full rule at the boundary 0.32-0.72% (null 0%);\n* least-favourable per-control readings: repro 0.3-2.2%, generalisation 0.2-2.5%;\n* binding learner-like frozen control (FH-A, kappa_f 4, E 4) 1.9-3.4%, mixing 3.23% at n 8,000;\n* the vanish test on passive worlds 0.95-1.10%.\n\nPer-type fresh-seed confirmation gives a per-arm family-wise error of 0/250 [0, 1.46%] (A4 structure) and 0.60%\n[0.22, 1.30] (FH structure, full rule). Across 6 arms the independence upper bound is 3.55% (FH).\n\nm* at S 6: intake 0.233, thermal 0.162, ignition 0.165, mixing 0.225, catalysis 0.216.\n\nNot covered: the separate-process verification path until its bit-equivalence test passes (D6-106); real learners;\nseed x world interaction.",
    "separate_process_path": "the S = 6 scope is on the in-process verification path; the O2 separate-process path is covered once its bit-equivalence test passes: it passed in D6-108 (302 rollouts, 0 differing) and is generated again at the final code commit and recorded in provenance.o2_equivalence; registration is refused without it"
   },
   "calibration": "DISCOVERY_PROTOCOL 8.10 (WS-DX E2, A v2, W 32, 5 homogeneous seeds, E 4): reference v2 VERIFIED on every type (FNR 0/20); FPR 0/220 [0, 0.017]; MDE 0.15"
  },
  "validation": {
   "round3": "STAT_PHASE3_CONTRASTS.md (c6/stat-1 8b30d9d51): the hierarchical-bootstrap contrast NOT VALIDATED (11 of 28 primary cells VIOLATED); withdrawn",
   "round4": "STAT_PHASE3_R4.md (c6/stat-1 04534fd26): the seed-level rule holds in every equal-shape cell (3.5-5.0%, FH on either side) and fails under unequal seed-distribution shape; the d3 floor gives 0.00% false NO DIFFERENT in every late-learning cell; seed-count table S 5 / 6 / 8",
   "round5": "STAT_PHASE3_R5.md (c6/stat-1 bcd7673bc): D3 at S = 6 VALIDATED on every type; the final contrast rule at S = 6 VALIDATED wherever the arms differ only in location (every equal-shape size cell, FH on either or both sides, F1 and F2); false NO DIFFERENT 0% in every cell; the named unequal-shape limitation VIOLATED (F1 6.02 / 6.20%); the permutation-inverted CI never bound a verdict and misses the true difference in 4.4-5.9% (location-only) and 6.4-16.8% (non-shift) of cases",
   "classes": "WS-STAT round 5 section 4.4: bars: size P(FASTER or SLOWER) per family <= 5%; equivalence P(NO DIFFERENT) <= 5% wherever the truth differs by >= the margin somewhere; VIOLATED iff the Clopper-Pearson 95% lower bound > 5%; HOLDS iff not VIOLATED and the CP upper bound <= 6.0% (a Monte Carlo tolerance, not <= 5%); UNRESOLVED otherwise, extended once to n 12,000 on an independent stream and classified on the extension alone; point estimates above 5.5% flagged",
   "bimodal_seed_cells": "WS-STAT round 6 (STAT_PHASE3_R6.md section 5, c6/stat-1 6a037bd72; disclosure, no bar): F1 family directional error at a true mean difference of 0, registered rule (S 6, W 64, d3 floor, intake m* 0.233), n 4,000 each, Clopper-Pearson 95%: control (homogeneous seeds) 4.00% [3.41, 4.65]; CAM bimodal, 1 seed in 3 clicks at 3x, 11.10% [10.14, 12.11]; CAM bimodal near m*, 1 in 4 at 4x, competitors gain 0.24, 17.88% [16.70, 19.10]; competitors bimodal, 1 in 3 at 3x, 28.68% [27.28, 30.10]. Every false verdict comes from samples in which 0 or at least 5 of the bimodal arm's 6 seeds clicked; mostly SLOWER when CAM is bimodal, mostly FASTER when the competitors are. WS-REV2's synthetic model agrees within 1.4 points",
   "operating_characteristics_S6": {
    "citation": "STAT_PHASE3_R5.md section 9.4, the end-to-end table at S = 6 (registration-cited operating characteristics, including the power rows); development data on round-2 banks",
    "columns": "x0 = the first contrast (intake in F1; thermal in F2, m* 0.162); F / S / ND / NA / INC = FASTER / SLOWER / NO DIFFERENT / NOT ANSWERED / INCONCLUSIVE in %, within-the-margin counted in F and S; family dir = P(any directional verdict in the family); no floor = the same rule without the floor; kappa 4 unless stated",
    "rows": [
     {
      "block": "size: equal shape",
      "cell": "F1 a3 P2 vs 3 P2",
      "truth delta_AUC": "0",
      "n": "4,000",
      "x0: F / S / ND / NA / INC": "0.8 / 0.6 / 0 / 46.4 / 52.3",
      "family dir": "3.82 [3.25, 4.47]",
      "family ND": "0",
      "no floor: family dir": "4.30",
      "class (final rule)": "HOLDS"
     },
     {
      "block": "size: equal shape",
      "cell": "F1 a4 FH every arm",
      "truth delta_AUC": "0",
      "n": "4,000",
      "x0: F / S / ND / NA / INC": "0.8 / 0.7 / 0 / 43.3 / 55.2",
      "family dir": "3.62",
      "family ND": "0",
      "no floor: family dir": "3.72",
      "class (final rule)": "HOLDS"
     },
     {
      "block": "size: equal shape",
      "cell": "F1 a5 FH on CAM only",
      "truth delta_AUC": "0",
      "n": "4,000",
      "x0: F / S / ND / NA / INC": "0.9 / 0.7 / 0 / 44.0 / 54.4",
      "family dir": "4.15",
      "family ND": "0",
      "no floor: family dir": "4.50",
      "class (final rule)": "HOLDS"
     },
     {
      "block": "size: equal shape",
      "cell": "F1 a5x FH on competitors only",
      "truth delta_AUC": "0",
      "n": "4,000",
      "x0: F / S / ND / NA / INC": "0.8 / 0.9 / 0 / 44.0 / 54.3",
      "family dir": "4.23",
      "family ND": "0",
      "no floor: family dir": "4.62",
      "class (final rule)": "HOLDS"
     },
     {
      "block": "size: equal shape",
      "cell": "F1 a6 F0 (nobody learns)",
      "truth delta_AUC": "0",
      "n": "4,000",
      "x0: F / S / ND / NA / INC": "0 / 0 / 0 / 100 / 0",
      "family dir": "0.00",
      "family ND": "0",
      "no floor: family dir": "4.00",
      "class (final rule)": "HOLDS"
     },
     {
      "block": "size: equal shape",
      "cell": "F2 a3 (Holm 12)",
      "truth delta_AUC": "0",
      "n": "4,000",
      "x0: F / S / ND / NA / INC": "0.2 / 0 / 0 / 4.1 / 95.7",
      "family dir": "2.70",
      "family ND": "0",
      "no floor: family dir": "2.77",
      "class (final rule)": "HOLDS"
     },
     {
      "block": "size: equal shape",
      "cell": "F2 a4 (Holm 12)",
      "truth delta_AUC": "0",
      "n": "4,000",
      "x0: F / S / ND / NA / INC": "0.1 / 0.1 / 0 / 5.0 / 94.8",
      "family dir": "2.73",
      "family ND": "0",
      "no floor: family dir": "2.75",
      "class (final rule)": "HOLDS"
     },
     {
      "block": "size: unequal shape (named limitation)",
      "cell": "F1 a9 CAM kappa 2 vs 3 kappa 8",
      "truth delta_AUC": "0",
      "n": "4,000",
      "x0: F / S / ND / NA / INC": "0.2 / 2.2 / 0 / 47.0 / 50.5",
      "family dir": "**6.02 [5.31, 6.81]**",
      "family ND": "0",
      "no floor: family dir": "7.90",
      "class (final rule)": "**VIOLATED**"
     },
     {
      "block": "size: unequal shape (named limitation)",
      "cell": "F1 a10 CAM kappa 8 vs 3 kappa 2",
      "truth delta_AUC": "0",
      "n": "4,000",
      "x0: F / S / ND / NA / INC": "2.5 / 0.1 / 0 / 46.0 / 51.4",
      "family dir": "**6.20 [5.47, 6.99]**",
      "family ND": "0",
      "no floor: family dir": "10.67",
      "class (final rule)": "**VIOLATED**"
     },
     {
      "block": "size: unequal shape (named limitation)",
      "cell": "F2 a9 (Holm 12)",
      "truth delta_AUC": "0",
      "n": "4,000",
      "x0: F / S / ND / NA / INC": "0.1 / 0.5 / 0 / 4.1 / 95.3",
      "family dir": "4.95 [4.30, 5.67]",
      "family ND": "0",
      "no floor: family dir": "5.58",
      "class (final rule)": "HOLDS"
     },
     {
      "block": "equivalence (truth >= the margin somewhere)",
      "cell": "L3 0.05 / 0.10 / 0.15 / 0.20 (pairs)",
      "truth delta_AUC": "0.008 / 0.016 / 0.024 / 0.032",
      "n": "4,000",
      "x0: F / S / ND / NA / INC": "ND 0 in each; NA 99.9 / 98.0 / 89.1 / 69.0; F 0.1 / 1.7 / 10.2 / 30.1",
      "family dir": "",
      "family ND": "**0**",
      "no floor: family dir": "(no floor: false ND 29.2 / 4.9 / 0.5 / 0.03)",
      "class (final rule)": "HOLDS (all)"
     },
     {
      "block": "equivalence (truth >= the margin somewhere)",
      "cell": "L2 0.10 (pair)",
      "truth delta_AUC": "0.050",
      "n": "4,000",
      "x0: F / S / ND / NA / INC": "2.2 / 0 / 0 / 97.8 / 0",
      "family dir": "",
      "family ND": "**0**",
      "no floor: family dir": "(no floor: false ND 3.8)",
      "class (final rule)": "HOLDS"
     },
     {
      "block": "equivalence (truth >= the margin somewhere)",
      "cell": "P1+L3 0.05 / 0.10 / 0.20 (pairs)",
      "truth delta_AUC": "0.008 / 0.016 / 0.032",
      "n": "4,000",
      "x0: F / S / ND / NA / INC": "ND 0; F 2.1 / 6.3 / 21.1; NA 87.7 / 67.4 / 21.3",
      "family dir": "",
      "family ND": "**0**",
      "no floor: family dir": "",
      "class (final rule)": "HOLDS (all)"
     },
     {
      "block": "equivalence (truth >= the margin somewhere)",
      "cell": "F1 a7 / a7u / a8 (margin at every checkpoint)",
      "truth delta_AUC": "0.05",
      "n": "4,000",
      "x0: F / S / ND / NA / INC": "ND 0; F 3.1 / 1.3 / 99.9",
      "family dir": "",
      "family ND": "**0**",
      "no floor: family dir": "",
      "class (final rule)": "HOLDS (all)"
     },
     {
      "block": "equivalence (truth >= the margin somewhere)",
      "cell": "F2 a7 (Holm 12)",
      "truth delta_AUC": "0.05",
      "n": "4,000",
      "x0: F / S / ND / NA / INC": "ND 0; F 1.4",
      "family dir": "",
      "family ND": "**0**",
      "no floor: family dir": "",
      "class (final rule)": "HOLDS"
     },
     {
      "block": "power (reported)",
      "cell": "F1 C 0.10 vs 3 F0 (2x vs a non-learner)",
      "truth delta_AUC": "0.10",
      "n": "2,000",
      "x0: F / S / ND / NA / INC": "**2.4** / 0 / 0 / 97.4 / 0.2",
      "family dir": "2.45",
      "family ND": "0",
      "no floor: family dir": "68.45",
      "class (final rule)": ""
     },
     {
      "block": "power (reported)",
      "cell": "F1 C 0.20 vs 3 F0 (4x)",
      "truth delta_AUC": "0.20",
      "n": "2,000",
      "x0: F / S / ND / NA / INC": "**34.3** / 0 / 0 / 65.5 / 0.2",
      "family dir": "34.30",
      "family ND": "0",
      "no floor: family dir": "97.05",
      "class (final rule)": ""
     },
     {
      "block": "power (reported)",
      "cell": "F1 P1+C 0.10 vs 3 P1 (2x, both learn)",
      "truth delta_AUC": "0.10",
      "n": "2,000",
      "x0: F / S / ND / NA / INC": "**13.0** / 0 / 0 / 68.7 / 18.4",
      "family dir": "18.40",
      "family ND": "0",
      "no floor: family dir": "34.45",
      "class (final rule)": ""
     },
     {
      "block": "power (reported)",
      "cell": "F1 P1+C 0.20 vs 3 P1 (4x, both learn)",
      "truth delta_AUC": "0.20",
      "n": "2,000",
      "x0: F / S / ND / NA / INC": "**57.8** / 0 / 0 / 21.0 / 21.2",
      "family dir": "66.50",
      "family ND": "0",
      "no floor: family dir": "78.30",
      "class (final rule)": ""
     },
     {
      "block": "power (reported)",
      "cell": "F2 C 0.10 / C 0.20 vs 3 F0",
      "truth delta_AUC": "0.10 / 0.20",
      "n": "2,000",
      "x0: F / S / ND / NA / INC": "F 7.0 / 83.5 (x0 = thermal)",
      "family dir": "16.85 / 99.05",
      "family ND": "0",
      "no floor: family dir": "99.85 / 100",
      "class (final rule)": ""
     },
     {
      "block": "power (reported)",
      "cell": "F2 P1+C 0.10 / 0.20 vs 3 P1",
      "truth delta_AUC": "0.10 / 0.20",
      "n": "2,000",
      "x0: F / S / ND / NA / INC": "F 19.8 / 87.8",
      "family dir": "54.35 / 99.10",
      "family ND": "0",
      "no floor: family dir": "57.55 / 99.10",
      "class (final rule)": ""
     }
    ]
   }
  },
  "trip_wire": "a VERIFIED verdict for random or frozen on a type that is confirmed with fresh seeds 60-65 on F'_t / N'_t suspends every claim for that type (INVALID pending review)",
  "instrument_rule": "a type on which the obs-only reference v2 is not VERIFIED under v3 on fresh blocks is reported as 'instrument not validated on this type' (satisfied for all five types, DISCOVERY_PROTOCOL 8.10)"
 },
 "limitations": [
  "FASTER / SLOWER is a distributional claim (the exact permutation test, valid at 5%, that the arms' per-seed outcome distributions differ; direction by the mean difference). The mean-direction error under unequal seed-distribution shapes is NOT bounded by this registration (D6-111). Measured examples (development, equal expected learning, F1 family directional error with the d3 floor): Beta seed competences kappa 2 vs kappa 8 (WS-STAT round 5 a9 / a10, spread ratio about 1.6) 6.0-6.2% (6.02 [5.31, 6.81], 6.20 [5.47, 6.99]; 7.9-10.7% without the floor; F2 Holm-12 4.95%); bimodal seed outcomes on the Family A v2 banks (WS-STAT round 6, STAT_PHASE3_R6.md section 5; one arm's seeds either click or do not): CAM bimodal 11.10% [10.14, 12.11], CAM bimodal near m* 17.88% [16.70, 19.10], competitors bimodal 28.68% [27.28, 30.10], against a homogeneous control of 4.00% [3.41, 4.65]; WS-REV2's synthetic model corroborates (11.1 / 17.9 / 27.3%). The rule is unchanged (D6-110, D6-111)",
  "Every directional verdict reports each arm's six per-seed gain values (with mean, SD and range), so a reader can see whether one arm's seeds split into learners and non-learners; no label is attached",
  "A difference below m* (0.162-0.233 at S = 6) against a non-learner is NOT ANSWERED (floor) however precisely resolved; at S = 6, F1 FASTER against a non-learner occurs in 2.4% at 2x the margin and 34.3% at 4x (68.5% / 97.1% without the floor); when both arms learn, 13.0% at 2x and 57.8% at 4x (WS-STAT round 5, section 9.4)",
  "'No discovery' excludes only effects of about 4x the margin or more (an excess of about 0.20); confirmed-discovery power at S = 6 is 3.5-15.5% at 2x and 66.5-98.5% at 4x",
  "The permutation-inverted CI is an agreement condition only; it misses the true difference in 6.4-16.8% of cases under non-shift alternatives (WS-STAT round 5) and is never reported as a CI",
  "Not covered by the D3 size validation (round 5 section 10): real learners; seed x world interaction; the separate-process verification path until its bit-equivalence test passes (passed in D6-108; generated again at the final code commit, provenance.o2_equivalence)",
  "Untuned defaults (D6-106 ruling 4): the competitors' defaults were chosen inside Crucible (ladder L0 / L1 worlds, intake signal), CAM's in its own environment; untuned wm_dreamer did not learn intake in development (one seed); PPO's entropy coefficient 0.05 is kept although WS-DIAG found it contributing to PPO's failure. A CAM vs wm_dreamer verdict in particular is read with these in mind"
 ],
 "controls": {
  "chance": "random on the same worlds (every D3 verdict and the excess curves)",
  "initial_weights": "each learning arm's own initial weights, paired by seed (D3 frozen control; the gain baseline of the primary contrast)",
  "wait_only": "D3 reproducibility and generalisation control",
  "contingency_shuffled_replay": "D3 reproducibility control",
  "frozen_arm": "PPO-RNN at initialisation, seeds 50-55",
  "known_negatives": "random and frozen D3 verdicts at g0 (trip-wire)",
  "interventions": "world-level lab; learner-level do(trigger actions := WAIT) and cause knockout (DISC_D3 v3 vanish rule)",
  "leak_test": "observation-equivalence on role twins"
 },
 "budget": {
  "active_transitions_per_seed": {
   "cam": 3000000,
   "wm_dreamer": 3000000,
   "ppo": 10000000,
   "ppo_icm": 10000000,
   "random": 0,
   "frozen": 0
  },
  "common_budget": 3000000,
  "seeds_per_arm": 6,
  "cpu_hours_expected": "about 504 without a discovery at the planning rates (CAM 17 CPU-h per 1e6 per seed), about 398 at CAM's packed rate; upper bound of the primary about 938 (experiments/discovery/phase3/estimate.py)",
  "confirmation_conditional": "spent only if a discovery occurs: worst case +524 CPU-h (CAM +466: re-training 306 + scoring 160), about +35 h wall on a 14-CPU lane",
  "wall_clock": "about 26-34 h on a 14-CPU lane (CAM training on 12 CPUs is the critical path: 16.7 h at the packed rate, 14-21 h at cam60's measured 4.6-7.0 h per 1e6)",
  "ram": "about 37 GB for six concurrent CAM runs (peak RSS 6.2 GB each); lane request about 40 GB",
  "disk": {
   "kept": "primary about 11.2 GB at the peak (CAM 10.0 GB: 4 claim checkpoints of 334 MB plus one pruned resume state, 6 seeds; fused arms about 1.1 GB), about 9.2 GB at the end; a CAM confirmation up to another 10 GB",
   "archives_done": "acceptance/E12, acceptance/E8 and m3-pilots archived losslessly (D6-109 procedure; D6-109, D6-111)",
   "confirmation_branch_rule": "ADOPTED (D6-111): after primary scoring and before any confirmation re-training, the primary CAM checkpoints are archived losslessly by the D6-109 procedure and free disk is re-measured; confirmation re-training starts only if the re-measured disk holds it",
   "measured": "the lead, 2026-12-09 about 22Z: a CAM checkpoint compresses to 0.406 with zstd (334,517,066 bytes to about 136 MB, cam60-s0 at 1e5), so about 10 GB of primary CAM checkpoints becomes about 4 GB; free disk 33 GB, 18 GB above the 15 GB reserve; after the primary's 11.2 GB about 6.8 GB stays usable; archiving adds about 6 GB, about 12.8 GB against up to 10 GB for a CAM confirmation"
  },
  "lanes": "[[SLOT: lane allocation (at least 14 logical CPUs, about 40 GB RAM) — filled by the lead]]; never CPUs 0-23, 56-79, 48-55, 96-103; taskset outside every wrapper"
 },
 "scope_if_answered": "Gate 3 for CAM-baseline (adapter 6.0, untuned) against recurrent PPO, wm_dreamer and ppo_icm (untuned) on Family A v2 under the intake signal, up to 3e6 active transitions, S = 6, W = 64, Track A; confirmatory on A2-intake (F1) only; F2 descriptive; a NOT ANSWERED (floor) verdict answers nothing",
 "does_not_establish": [
  "compute or wall-clock efficiency as a gating result (the compute-normalised view is descriptive)",
  "superiority or equivalence at budgets above 3e6, for tuned configurations, other signals, curricula or other families",
  "mechanism understanding (D1/D2 are cut)",
  "the contribution of any CAM component (no ablation is registered)",
  "anything about CAM-improved variants (separate registration)",
  "discovery ability on thermal, ignition, mixing or catalysis for reward-only learners",
  "'no difference' when neither arm learns detectably (floor)",
  "a bounded-error statement about mean learning speed: FASTER / SLOWER is distributional, and its mean-direction error under unequal seed shapes is not bounded (limitation 1)",
  "the absence of effects below about 4x the margin from 'no discovery'"
 ],
 "provenance": {
  "runs": "crucible6.run_record v2, hash-chained; identity with experiment_id, phase confirmatory, registry_entry, source_commit, worktree_dirty false, learner_version (CAM adapter label, version, impl, threads, module sha256); confirmation runs carry seeds 60-65 and the run-id suffix -conf",
  "checkpoints": "SHA256SUMS of every kept checkpoint and the final run-record hash committed and pushed before each mint; the scorer checks kept checkpoints against the mint receipt's manifest",
  "scoring": "manifest with protocol and registry-entry hashes, argv, registry path, code state, sealed-set facts, versions, hardware; SHA256SUMS last; discovery-registry records (Observatory schema)",
  "o2_equivalence": {
   "order": "generated at the final code commit C (the commit whose src / experiments trees this entry pins), covering every configuration, at least one VERIFIED path and the registered DreamerHParams() wm_dreamer; stored outside the pinned trees (crucible6/evidence/raw/); the registration commit adds only this entry and that evidence on top of C; registration is refused without it or if any configuration is not bit-equivalent",
   "commit": "[[SLOT: O2 equivalence evidence: source commit C — filled by the lead from the evidence summary]]",
   "clean_tree": "git status --porcelain empty at C (recorded in the summary)",
   "tree_hashes": "[[SLOT: O2 equivalence evidence: src and experiments tree hashes at C — filled by the lead from the evidence summary]]",
   "protocol_sha256": "[[SLOT: O2 equivalence evidence: protocol_sha256 at C — filled by the lead from the evidence summary]]",
   "schema_hash": "[[SLOT: O2 equivalence evidence: remote-protocol schema hash — filled by the lead from the evidence summary]]",
   "result_sha256sums_sha256": "[[SLOT: O2 equivalence evidence: sha256 of its SHA256SUMS — filled by the lead from the evidence directory]]",
   "path": "[[SLOT: O2 equivalence evidence: directory under crucible6/evidence/raw/ — filled by the lead]]"
  }
 },
 "sealing": {
  "salts": "three secrets.token_hex(32) salts (train, eval, confirm) generated once by p3_seal.py init-salts before the registration commit, stored only in the sealed directory (0700 / 0600), never in an environment variable, never printed; commitments sha256('crucible6/G3-P3-A2-elementary-discovery-v1/salt-commitment/<role>/' + salt) in this entry",
  "salt_check": "the mint and every scorer load pass this entry's salt commitment to read_salt / load_verified and refuse a mismatch (D6-111 R5)",
  "confirm_mint": "mint --role confirm refuses, before the MINTING marker and before any confirm salt is read, unless the eval receipt exists and verifies (load_verified) and the confirmation arms are exactly the confirm plan's (plans/confirm-plan.json: training arms equal the manifest's; other planned arms are the manifest's controls_not_trained) (WS-P3B round 4)",
  "mint": "eval blocks only after every primary training run has ended and its checkpoint SHA256SUMS commit is pushed (--require-pushed mandatory); confirmation blocks only after every confirmation run has ended likewise; refuses while training of that role lives (argv including --role=, or per-run lock files) or a salt-like variable is set; a minting marker is written before any salt read; refuses on any overlap; never re-minted",
  "learner_side": "the training launcher refuses once the role's mint receipt or minting marker exists, while a salt-like variable is set, and for any --sealed-root other than the protocol's; the real root is compared by realpath; the training entry point imports no discovery, evalx, gen, iso or sealing module",
  "verification_isolation": "during verification and frozen evaluation, learner code (CAM's vendored code and every fused policy step) runs in a separate python -I process with a whitelisted environment, restricted by Landlock (ABI 4: filesystem read set, home-only writes, no TCP) and a seccomp filter denying sockets (AF_UNIX, AF_INET, AF_INET6, AF_NETLINK), kill of other pids, ptrace and SysV IPC (SECCOMP_SYSV: msgget, msgsnd, msgrcv, msgctl, shmget, shmat, shmdt, shmctl, semget, semop, semtimedop, semctl; use by id denied too; in the filter since WS-P3B round 3, with canaries; O2 bit-equivalence re-checked after the change); it receives only LEARNER_BATCH_KEYS fields, the per-tick sampling subkey, checkpoint bytes, and at init the training configuration (asserted equal to the training pool's cfg_json) and its arm spec; mechanism records, world parameters and states, detector outputs, set ids, key labels, sealed sets and verdicts stay in the evaluator process (D6-106 item 7, D6-108); residual: stat() of a guessed path reveals existence, not content",
  "region_partition": "public (PUBLIC_SALT_ID); novelty is to the learner",
  "isolation": "files: procedural (one root user), tamper evidence is git order; processes: separated and restricted during verification"
 },
 "registration_check": "registration is refused while any double-bracket SLOT placeholder remains in this entry, without the O2 equivalence evidence of provenance.o2_equivalence, or if the evidence is not bit-equivalent (D6-111 R5, R10)",
 "procedure": "docs/PHASE3_PREREG_DRAFT.md section 6.7, steps 3-11, from a dedicated clean worktree at the registration commit, every process under taskset in the allocated lanes",
 "registered_at": null,
 "registration": "[[SLOT: registration record (lead checks, decision id) — filled by the lead]]"
}
```

### 8.1 Validation (scratch copy, not committed)

The JSON block was extracted by a scratch script, appended to a copy of `docs/EXPERIMENT_REGISTRY.json` outside the
repository, and checked with the repository's validator under `taskset -c 24-25`. Results are in 11.3.

## 9. Open issues and amendments for the lead

### 9.1 Open

* (i) **The unequal-shape limitation** (1.10 item 1) is handled by registering FASTER / SLOWER as a distributional
  claim (D6-111 R1), with no rule change. The label is dropped (R2). The bank-based bimodal measurement (WS-STAT
  round 6) is cited.
* (v) **A run that can never complete:** ruled (D6-111) and coded (6.4). It is declared INCOMPLETE by the lead only,
  is never resumed or replaced, is scored descriptively, and counts as p = 1 in Holm.
* (ii) **The F2 Holm** is over 12 (D6-109 ruling 5, superseding D6-108's per-type Holm-3). Round 5: F2 size 2.7%
  (equal shape) and 4.95% (unequal shape).
* (iii) **Secondary intervals** (1.6) are seed-level t bounds, labelled descriptive and not validated. The
  hierarchical bootstrap is no longer used anywhere in Phase 3's analysis; the D3 verifier's own statistics are
  unchanged.
* (iv) **The tau secondary** (1.5) has no inferential verdict.

### 9.2 Amendments to other documents (WRITTEN: DISCOVERY_PROTOCOL section 14, lead commit 100b00f99, D6-111)

The lead wrote these as DISCOVERY_PROTOCOL section 14: A1, arm-level interval-censored discovery time with fresh-seed
confirmation (the per-seed Kaplan-Meier stays a development tool); A2, the sealing order and guards; A3, O2 resolved,
with the residual `stat()`; A4, DISC_D3 v3 for confirmatory use; O10 closed for the Phase 3 scope and O11 handled. The
items as this draft proposed them:

* **DISCOVERY_PROTOCOL 13, O1:** salts are generated and committed at registration; sets are minted only after every
  training run whose verdict uses them has ended and its checkpoint hashes are committed.
* **DISCOVERY_PROTOCOL 13, O2:** during verification, learner code runs in a separate process that receives only
  learner-visible data. It is restricted by Landlock and a seccomp filter (D6-108), with a no-privileged-path test and a
  bit-equivalence test required before confirmatory use.
* **DISCOVERY_PROTOCOL 9:** for confirmatory use, the per-seed Kaplan-Meier time to first verified discovery is
  superseded by the arm-level, interval-censored time to the first confirmed VERIFIED verdict (D6-106 ruling 1).

## 10. Slot index (registration is refused while any `[[SLOT` remains in the entry; D6-111 R10)

Every remaining slot is an administrative or evidence value that exists only at the final code commit C or at
registration:

| slot | filled by | section |
|---|---|---|
| O2 equivalence evidence at C (6 fields: commit, src / experiments tree hashes, protocol_sha256, schema hash, sha256 of its SHA256SUMS, path) | the evidence run at C (WS-P3B), recorded by the lead | 6.7, 8 |
| protocol_sha256 | the build at C (b0be7383... at ae82fbd7b; C's own value) | 4.1, 8 |
| src and experiments tree hashes | the lead, at C | 8 |
| proposal_commit, approval, registration record | the lead | 8 |
| salt commitments (train, eval, confirm) | the evaluator's init-salts receipt | 3.2, 8 |
| train pool content sha256 and seed-list commitment | the pool build | 3.3, 8 |
| lane allocation (at least 14 CPUs, about 40 GB RAM) | the lead | 4.5, 8 |

Filled or removed in revision 6:
* the disk slot (figures in 4.7);
* the cam60 slot (merged, D6-111);
* the CAM-improved-variant slot (none registered, D6-112);
* the WS-REV closure-check slot (done, 445a3d682).

**The minted seed-list commitments are not slots.** The minted seed lists cannot exist until training has ended, so at
registration the entry's `minted_seed_commitments` fields state the post-registration procedure: the lead records them
from each mint receipt, before the scoring that uses them, as in L4-T. The salt commitments, which ARE registered,
bind them in advance. The registration check refuses an entry that contains any `[[SLOT` (D6-111 R10).

## 11. Revision log

### 11.0 Revision 6 (this revision): WS-REV2's closure check (REV_PHASE3_FINAL_CLOSURE) and the final build

| item | change | where |
|---|---|---|
| 1 incomplete-run ruling (D6-111, as coded; in protocol_sha256) | declared INCOMPLETE after an unrecoverable error or three counted failed resumes (crashes only; SIGTERM, kill or vanish are infrastructure and never count); lead-only `mark-incomplete` with the hash-chained ledger `plans/incomplete-runs.jsonl`; never resumed or replaced; scored descriptively, no registry record, never a first VERIFIED; p = 1 in Holm; a deviation. In the registry's `partial_runs` / `INCOMPLETE`; "ruling needed" replaced in 6.4 and 9.1 (v) | 6.4, 9.1, 8 |
| 2 stale build statements | SysV IPC IS in the seccomp filter (6.2 and `sealing.verification_isolation`); CAM keeps a pruned resume state every 250k transitions (6.4); confirm-mint needs a verified eval receipt and arms exactly the confirm plan's (3.4, `sealing.mint`); guard fixes marked built | 3.4, 6.2, 6.4, 8 |
| 3 section 7 and 9.2 | items 1, 2 (CAM-ensdis-1 negative, D6-112; no variant registration), 3, 4, 5, 7, 8, 9, 10, 12, 13 done; new rows "build round 4 (ae82fbd7b) merged into feat before C" (protocol_sha256 at ae82fbd7b is b0be7383..., not 4dd02b69...; C takes its value) and the o2_equivalence docstring; 9.2: DISCOVERY_PROTOCOL section 14 is written | 7, 9.2, 6.7 |
| 4 disk | the confirmation-branch rule ADOPTED (primary CAM checkpoints archived losslessly after primary scoring and before any confirmation re-training; free disk re-measured); measured: a CAM checkpoint compresses to 0.406 (334,517,066 bytes to about 136 MB), so about 10 GB becomes about 4 GB; free disk 33 GB (18 above the reserve), about 6.8 GB usable after the primary, about 12.8 GB after the archive against up to 10 GB for a confirmation; the disk slot replaced by these figures | 4.7, 8 |
| build item for the lead at C | `experiments/discovery/phase3/o2_equivalence.py`'s docstring says the committed evidence goes "under docs/"; draft 6.7 and the registry say `crucible6/evidence/raw/` (both are outside the pinned trees). The lead corrects the docstring to `crucible6/evidence/raw/` when fixing C. The script's own default output stays `/workspace/crucible6-runs/p3/o2-evidence/<commit>/`, from which the evidence is copied | 7 item 17 |
| slots | removed: disk (filled), cam60 (merged), CAM-improved variant (none registered), WS-REV closure check (done); 18 entry slots remain, all admin or evidence values at C or registration | 10 |

### 11.0b Revision 5: WS-REV2's final review (REV_PHASE3_FINAL) and the lead's D6-111 rulings

| REV2 item / ruling | change | where |
|---|---|---|
| R1: directional claim | FASTER / SLOWER registered as a DISTRIBUTIONAL claim (the exact test, valid at 5%, that the per-seed outcome distributions differ; direction by the mean difference), not mean speed with a stated error bound; sections 0, 1.1, 1.4.5, 1.8 (O1, O2, O5), 1.10 and the registry hypothesis reworded; limitation 1: the mean-direction error under unequal shape is NOT bounded by the registration, with the measured examples kappa 2 vs 8 (6.0-6.2%, round 5) and bimodal seeds on the banks (11.10 / 17.88 / 28.68% against a 4.00% control, WS-STAT round 6), and REV2's synthetic figures as corroboration; every directional verdict reports both arms' six per-seed gain values | 0, 1.1, 1.4.5, 1.8, 1.10, 8 |
| R2: label | the shape-sensitive label removed everywhere, including the registry; raw per-seed reporting kept | 1.4.5, 1.10, 5.4, 8 |
| R3: cross-test | listed as a build fix (passes in the merged tree; the registered m* case added) | 5.5, 7 |
| R4: tau | draft 1.5 unchanged (per-seed tau, descriptive); the code is being fixed to match | 5.5, 7 |
| R5: evidence and salts | registry slot `provenance.o2_equivalence` (commit, tree hashes, protocol_sha256, schema hash, SHA256SUMS sha256); the order (generated at the final code commit C, stored outside the pinned trees, registration refused without it); the scorer and the mint check salts against the registered commitments | 3.4, 6.2, 6.7, 8 |
| R6: completeness | partial-run and INCOMPLETE rules in `statistics.decision`, with an INCOMPLETE member counting as p = 1 in its family's Holm and Holm over the fixed family size; 6-arm confirmation bound 3.55% [1.32, 7.56] (FH) and at most 8.4% (A4); HOLDS / VIOLATED definitions; untuned-defaults disclosures in `limitations`; `S5_text` labelled superseded at S = 6; the fsum and bisection wording corrected | 1.2, 1.4.2, 1.4.5, 1.10, 5.2-5.4, 6.4, 8 |
| R7: controls in the confirmation plan | listed as a build fix | 7 |
| R8: stale text | 6.2 (the seccomp filter is in; SysV IPC is being added); section 7 states; seed ranges (the build documents' 50-54 / 60-64 listed for correction); protocol constants listed | 6.2, 7 |
| R9: prerequisites | the E8 / m3-pilots archives with a re-measured disk plan and a confirmation-branch plan; DISCOVERY_PROTOCOL amendments; D6-110 and D6-111; cam60 section and reviews merged; REV documents merged; lanes of at least 14 CPUs and about 40 GB RAM; the wall range 26-34 h from cam60's measured rate | 4.5, 4.7, 7 |
| R10: slots | registration refused while any slot remains; the minted-commitment fields became plain procedure text (no longer slots); entry re-validated | 6.7, 10, 11.3 |
| other | WS-REV2 recorded as the final review, with a closure-check slot; the CAM resume-state gap and the never-completing-run ruling noted | 6.4, 6.6, 9.1 |

### 11.0a Revision 4: every change since revision 3 (2af709698)

| # | change | source | where |
|---|---|---|---|
| 1 | m* at S = 6 (d3 floor thresholds): intake 0.233, thermal 0.162, ignition 0.165, mixing 0.225, catalysis 0.216; they replace round 3's provisional S = 5 values | STAT_PHASE3_R5 9.2 | 1.4.4, 1.10, 8 |
| 2 | C6-SCI-3 scope at S = 6: round 5 section 10 quoted verbatim beside REV_C6SCI3_A2 section 7; its "Not covered" items addressed (the separate-process path passed in D6-108; equivalence evidence regenerated at the registration commit) | STAT_PHASE3_R5 10, D6-110 | 5.2, 1.10, 8 |
| 3 | Confirmation at S = 6: false confirmed discovery 0/250 (A4) and 0.60% [0.22, 1.30] (FH, full rule); 6-arm bound 3.55%; power 3.5-15.5% at 2x, 66.5-98.5% at 4x | STAT_PHASE3_R5 9.3 | 1.3, 5.3, 8 |
| 4 | The end-to-end table (round 5 9.4) inserted verbatim as the registration-cited operating characteristics, power rows included; in the registry as `statistics.validation.operating_characteristics_S6` (parsed from the file) | STAT_PHASE3_R5 9.4 | 5.4, 8 |
| 5 | Limitations: F1 unequal-shape directional error 6.0-6.2% with the d3 floor at S = 6 (VIOLATED; 7.9-10.7% without; F2 holds at 4.95%); accepted with no rule change; every directional verdict reports both arms' spread and their ratio and is labelled "shape-sensitive" when the ratio > 1.4 (a label only); the label rule is in the registry | D6-110 | 1.4.5, 1.10, 8 |
| 6 | Every slot round 5 fills is removed; remaining slots are listed in section 10. Also: the D3 size is validated at S = 6 (5 of 6 seeds); the CI miscoverage figures are updated (6.4-16.8% under non-shift alternatives); the cross-test target is `p3_contrast` v3; the disk plan is updated (E12 archived, E8 and m3-pilots next); the prerequisite states are updated | STAT_PHASE3_R5, D6-109 | 1.3, 1.10, 4.7, 5, 7, 10 |

### 11.1 Revision 3: every change since revision 2 (2bc80ab76)

| # | change | source | where |
|---|---|---|---|
| 1 | Contrast rule replaced: an exact two-sided permutation test over seeds (all C(2S, S) = 924 splits) on per-seed log-axis AUC gain; Holm within the family; the 4-of-5 seed rule removed; the permutation-inverted CI is an agreement condition only, never reported as a CI; NO DIFFERENT = seed-level permutation TOST at +-0.05 on the AUC and every claim checkpoint; the floor = d3 (seed-level sign-flip p < 0.05 AND gain >= the per-type m*). The hierarchical bootstrap and the Phase 2-based provisional precision are withdrawn | D6-108, STAT rounds 3-4, D6-109 item 1 | 1.4, 5.4, 8 |
| 2 | Families: F1 (A2-intake, CAM vs 3; Holm over 3) is the only confirmatory family; F2 (the other four types) is descriptive and objective-limited, with Holm over 12 at S = 6 | D6-108 ruling 2, D6-109 item 2 | 1.4.5, 1.7, 8 |
| 3 | S = 6 seeds per arm; primary seeds 50-55, confirmation 60-65, smoke 950-951 / 960-961 (disjoint); the D3 seed condition becomes 5 of 6; compute re-estimated (504 expected, conditional confirmation +524) | D6-109 item 3 | 0, 1.3, 4, 8 |
| 4 | W = 64 kept, with the round-3 (d) reason | D6-108 ruling 3 | 3.1 |
| 5 | lambda defined as the exact trapezoid weights in full precision; fsum for every sum; ties inclusive within 1e-12 | D6-107, D6-108 ruling 1 | 1.2, 1.4.1, 8 |
| 6 | Stated limitations (unequal-shape error 7-10% without the floor, about 5% with d3; seed spread with every verdict; differences below m* against a non-learner not answerable; "no discovery" excludes only effects of at least about 4x the margin), also in the registry | D6-109 item 6, STAT round 4 10.2 | 1.10, 8 |
| 7 | Round-5 slots: m* per type at S = 6, D3 size at S = 6, confirmation FWER and power at S = 6, the end-to-end table; round 3's m* at S = 5 (0.18-0.25) is provisional | D6-109 item 7 | 1.4.4, 5, 10 |
| 8 | Descriptive D1/D2 removed | D6-108 | 1.6, 4.4, 4.6 |
| 9 | The compute-normalised view's formula written | D6-108 ruling 3, D6-109 item 9 | 1.6.1 |
| 10 | Scope citation: REV_C6SCI3_A2.md section 7 verbatim, with a slot for re-validation at S = 6 | D6-107 ruling 1(b), D6-109 item 10 | 5.2, 8 |
| 11 | Build references: the O2 path (Landlock + the seccomp filter being added), the guard fixes from the build review, equivalence evidence regenerated at the registration commit | D6-108, REV_PHASE3_BUILD | 3.4, 6.2, 7 |
| 12 | Prerequisite checklist: cam60 (about 19:45Z), WS-CAMV pilot (separate registration), WS-STAT round 5, WS-P3B round 2, the disk archive, WS-REV final review | D6-109 item 12 | 7 |
| 13 | Consequential: the tau secondary is descriptive (no bootstrap verdict); secondary intervals are seed-level and descriptive; the confirmation-error and confirmed-discovery power figures are quoted from rounds 2-3 | follows from 1 | 1.3, 1.5, 1.6 |
| 14 | estimate.py: S = 6; the D1/D2 allowance removed; the cut ladder (optional arm, extensions, packed CAM rate); the seed-level tests' exact properties by enumeration replace the Phase 2 bootstrap precision; quoted round 3-4 numbers | - | estimate.py |

### 11.2 Revisions 1-2

Revision 2 (2bc80ab76) implemented WS-REV's draft review (a2d4c1512) and D6-106:
* fresh-seed confirmation;
* checkpoint-wise equivalence;
* the floor;
* the initial-weights keying;
* O1 / O2;
* the cut order;
* ruling (c) wording.

Its section 11 table is in git history. Revision 1 is 9ab2a664e.

### 11.3 Registry validation (revision 6)

* **Entry checks:** `entry_kind` = learning; `validate_entry` = [] (no problems).
* **Temporary registry:** `validate_registry` on the 5-entry temporary registry is ok, with no duplicates, no missing
  superseded ids and no entry with problems.
* **Criteria fingerprint** of the entry as printed in section 8:
  33290b2fd209a8e56d8f4bd3f7d25d9fbad3c936d899fbcd5575abba092d926c. It changes when any slot is filled, as it should.
* **Test module:** a copy of `tests/test_evalx_registry.py` with `REG` pointed at the temporary registry gives 5
  passed, 1 skipped (the proposals test, pointed at no file). The unmodified module on the repository's registry gives
  6 passed.
* **Negative checks** on the same entry: removing `seeds.learner_seeds`, `seeds.sealed_eval_world_seeds` or
  `seeds.train_world_seeds`, emptying the sealed `sha256_commitment`, or removing `statistics.decision` each produces
  the validator's expected problem.
* **Content checks:**
  * no cut list, no bootstrap in `statistics.decision`, no Holm in `statistics.d3`;
  * no shape-sensitive label or field anywhere;
  * the learner and confirmation seed lists are disjoint;
  * `statistics.decision` carries the INCOMPLETE, partial-run and Holm-missing-member rules;
  * the 6-arm confirmation bound appears with its interval (3.55% [1.32, 7.56]), together with the A4 figure (8.4%);
  * the HOLDS / VIOLATED classes are defined (CP upper bound <= 6.0%);
  * the untuned-defaults disclosure is in `limitations`, with round 6's bimodal figures (4.00 / 11.10 / 17.88 / 28.68%);
  * `provenance.o2_equivalence` has the commit, clean-tree, tree-hash, protocol_sha256, schema-hash, result-sha and
    path fields, plus the order;
  * the `registration_check` field is present;
  * the minted-commitment fields are procedure text, not slots;
  * revision 6:
    * `statistics.decision.incomplete_run` carries the D6-111 ruling as coded;
    * `sealing.verification_isolation` names `SECCOMP_SYSV` and says nothing is "being added";
    * `sealing.confirm_mint` is present;
    * `budget.disk` holds the measured figures and no slot;
  * every literal `[[SLOT` in the entry belongs to a complete slot placeholder (18 of 18).
* **Read programmatically from the source files**, and checked verbatim in this document:
  * `statistics.d3.size_in_scope.S5_text` from REV_C6SCI3_A2.md section 7;
  * `S6_text` from STAT_PHASE3_R5.md section 10;
  * `statistics.validation.operating_characteristics_S6.rows` (21 rows) from STAT_PHASE3_R5.md section 9.4.
* **Slots:** the entry carries 18 distinct slot strings, all admin or evidence slots filled at the final code commit or
  at registration (section 10). **Registration is refused while any `[[SLOT` remains in the entry** (D6-111 R10).
