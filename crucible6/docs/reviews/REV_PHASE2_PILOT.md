# Independent review: WS-EXP Phase 2 development pilot (`c6-phase2-dev-pilot-1`)

Reviewer: WS-REV (independent and skeptical; did not write the driver, the learners, the verifier or the report).
Date: 2026-12-09. DEVELOPMENT data only.

Subject:
- Branch `origin/c6/exp-wm` c6c0c9f29. It contains `origin/c6/exp-1` 067cc3630 (arms 1-4), arms 5-6 and cam60.
- Protocol `experiments/discovery/phase2/PROTOCOL.md`: base 3f26aec7f (22:15:02Z); amendments A 35afed6db, B a53e277c7,
  C 2c08cfec3.
- Report `docs/PHASE2_PILOT.md` (a4a7440e6, 09:45Z).
- Results `experiments/discovery/phase2/results/` (summary.json generated 09:38:47Z at d2c46d952).
- Driver `phase2_pilot.py`; tests `tests/test_phase2_pilot.py`.
- Run tree `/workspace/crucible6-runs/exp/phase2/` (read only).

Reviewer evidence: `docs/reviews/rev_phase2_evidence/` (scripts and their outputs). Nothing of WS-EXP's was edited.
Compute for this review: under 0.1 CPU-h (record parsing and bootstrap recomputation only).

## Overall verdict: conclusions SUPPORTED IN SUBSTANCE, NOT AS WRITTEN

**What holds.**
* Every headline number I recomputed from the run records reproduces, to floating-point rounding.
* The pre-registration held:
  * no criterion changed;
  * every run started after the protocol text that governs it;
  * the training and evaluation code paths changed only in metadata.
* Accounting identities hold in all 21 finished runs.
* Frozen evaluation left knowledge state unchanged in every one of the 175 evaluations recorded by 10:17Z.
* No arm passes "learns at all" at its final checkpoint, and no (arm, type, checkpoint) passes the screen.
* "No learner reproduced a Family A mechanism beyond chance" is supported. The frozen-evaluation estimates bound the
  per-type excess over random at <= 0.08 (CI95 upper bound) for every arm and type at the final checkpoint, except
  ppo_icm thermal (0.24).

**What has to change** before the report's conclusions can be cited:
1. **ppo_icm.** "Curiosity moved behaviour away from the declared reward ... Heating cells is what an
   observation-novelty bonus would favour" is contradicted by the pilot's own verifier evidence.
   * On the D3 fresh thermal worlds, ppo_icm's caused rate barely moves under do(trigger actions := WAIT): 0.128 ->
     0.117, drop CI95 lower bound 0.0. The verifier's ablation check FAILED.
   * So its thermal "caused" firings do not go through its own heating. The body-heat chance floor, which the report
     itself documents in section 3, together with its agents living 13.5 ticks longer, explains them at least as
     well.
   * The attribution to curiosity is also untested: no comparison with ppo at the same budget was made.
2. **wm_dreamer.** "The one learner whose reward-seeking transferred to unseen layouts, at least partly" is a
   held-out-competence claim. Amendment B rules such claims out for this tuned arm. The numbers do not support it
   either: vs random +0.078 [-0.014, 0.238]; vs initial weights +0.065 [-0.020, 0.201]; generalisation gaps +-0.2
   wide.
3. **"0 discoveries" needs its power stated.** At this design (W = 32, S = 3, E = 4) the D3 verdict detects only large
   effects:
   * WS-DX's MDE is 0.15 at S = 5 (DISCOVERY_PROTOCOL 8.7);
   * WS-STAT's S = 3 kappa 4 cells verify an effect of 0.10 in 5.8-8.2% of cases.

   The 0 verdicts therefore add little beyond the frozen-evaluation estimates, and the report should say so.
4. **Smaller corrections.**
   * A numeric error: CAM's training FLOPs "per 1e6 transitions per seed" in section 0 are the 3-seed total (3.4e15;
     per seed 1.1e15, as section 6 says).
   * "Sample efficiency unfavourable" for CAM: no arm reached competence, so sample efficiency is undefined.
   * "ppo_icm's heating (a trend, below the margin)": the point estimate is about 2x the margin, and per point 1 it
     is not heating.
   * The borderline "significant" results (wm_dreamer@3e5, ppo_icm's return fall, PPO's familiar gain) sit on
     bootstraps that see only about 2/3 of the seed variance at S = 3, and on many looks.

The CAM adapter 6.0 arm (cam60) is still training. Its section below is PENDING.

## Verdict per item

| # | item | verdict | evidence in one line |
|---|---|---|---|
| 1 | Pre-registration | CONFIRMED | The protocol (22:15:02Z) precedes the first run (cam-s0, 22:16:00Z). A (23:42Z) precedes its first labelled run (cam-s2, 01:25Z). B and C (01:36 / 01:56Z) precede the first arm-5 run (01:57:19Z). Every run's source commit precedes its start. A, B and C add arms, labels and scoring only. The criteria code (summarize, 22:35Z) implements section 8's text unchanged. |
| 2 | Isolation and accounting | CONFIRMED (isolation partly by construction) | 175 / 175 evaluations (at 10:17Z) frozen with knowledge state unchanged. active + inactive = 2 x ticks in 21 / 21 finished runs. Evaluation transitions equal the sum over evaluations. PPO replayed = 3 x active exactly. Imagined transitions (wm_dreamer 31,088,640 per seed) are counted separately. The pool files are mechanism-free (test). The input spy covers the object path only. |
| 3 | Statistics | CONFIRMED numerically; PROBLEM in wording | 11 headline quantities recomputed with my own code; the driver's streams give equal CIs (to 1e-15), and an independent bootstrap agrees to within about 0.005. Clustering (seeds x worlds) is correct. The learns-at-all rule and the screen are implemented as written. Wording problems: items 3a-3e. |
| 4 | Is "0 discoveries" meaningful? | PROBLEM (power unstated) | D3 at S = 3 detects only effects of roughly 0.15-0.20 or more. The frozen-evaluation upper bounds (<= 0.08 except ppo_icm thermal) are the real evidence that no learner learned. |
| 5 | Fairness | PROBLEM | wm_dreamer was tuned on this family, and its transfer claim breaks amendment B. The PPO budget is 10x the others'. CAM is untuned and defective (5.0). The CAM comparisons in section 6 over-reach. |
| 6 | World reuse (D3 on val 0-31) | CONFIRMED: no bias in the learner-vs-control comparisons | Learners never saw these worlds: all 19 pool sets are pairwise disjoint (checked from the run-tree manifest), and every arm and control runs on the same worlds. Residual: the verifier was developed on them, so this pilot is not independent evidence about the verifier. |
| 7 | CAM labelling | CONFIRMED with two small gaps | Every cam run, score file and table carries "v5.0 (stale chunks after deaths)". Never pooled: `load_runs` refuses mixed groups, and cam60 is a separate group. Gaps: section 0's compute row omits the label, and the registry outcome records for cam carry no adapter label. |
| 8 | Deleted smoke runs | CONFIRMED (no reported number depends on them); CANNOT CHECK the retained sha256 | summary.json reads 24 run records, all under `exp/phase2/runs/` with protocol ids and fresh hash chains (seq 0 prev = 0). The smoke runs (`exp/smoke/phase2/runs/{random-s0, ppo-s0, cam-s0, cam-tp}`) appear only in the Observatory's live snapshots of the pilot id from 21:59-22:12Z, before the protocol. I found no committed record of their sha256 on exp-1, exp-wm or feat. |
| 9 | Honesty of negatives | PROBLEM (mostly complete; three omissions) | Stated: the intake signal rewards 1 of 5 types; the body-heat floor; tuning and budget disparity; C6-CAM-1; world reuse. Omitted: power; that the heat-type caused metric (DISC_D3 v1 attribution) credits passive firings, which matters for ppo_icm; the S = 3 / multiplicity weakness of the borderline positives. |
| - | cam60 | PENDING | Its runs are still training. What can be checked already: started after amendment C (cam60-s2 06:28Z, s0 / s1 08:20Z, source 2c08cfec3); adapter 6.0 label recorded; separate group; evaluations frozen and unchanged. |

## Evidence

### 1. Pre-registration

**Run census** (`p2_runs.py`, log `logs/p2_runs.log`). From each `run_record.jsonl`: run_start `time_utc` and
`source_commit`, record types, flags, run_end, and an independent hash-chain check. For every line, prev_sha256 is
the sha256 of the previous line, and it holds in 24 / 24 files.

| runs | start (UTC) | source commit (time) | governing text |
|---|---|---|---|
| cam-s0, random-s0 | 22:16:00, 22:16:04 | 8d6afccf9 (22:15:43) | protocol 3f26aec7f (22:15:02) |
| random-s1 / s2 | 22:17, 22:18 | 0c7e0dc71 (22:16:14) | protocol |
| frozen-s0..s2, ppo-s0 | 22:19-22:30 | a6df0604d (22:18:56) | protocol |
| ppo-s1 | 23:29 | f614b3bc1 (22:37) | protocol |
| ppo-s2, cam-s2 | 00:32, 01:25 | 4e32c51ba (23:43) | protocol + A (35afed6db 23:42) |
| cam-s1 | 02:48 | 7449c8b3f (01:57) | protocol + A |
| wm_dreamer*, wm_dreamer_frozen*, ppo_icm*, cam60* | 01:57:19 onward | 2c08cfec3 (01:56:15) | + B (a53e277c7 01:36, final text 2c08cfec3) and C (2c08cfec3) |

* All worktrees were clean (`worktree_dirty` False).
* Push times could not be checked: `gh` is not available on this host. Commit times precede every run.
* **The amendments add, they do not change.** A adds CAM labelling and the no-pooling rule. B adds arms 5-6, their
  D3 budgets and in-context D1/D2, and states their tuning disparity. C adds cam60. None changes a section 8
  criterion, a budget of arms 1-4, a metric or a set.
* **The criteria code came after the runs started.** `summarize` (10bf80ea1, 22:35Z) was committed after random and
  frozen had finished. I checked it against section 8:
  * learns-at-all is the paired (seed, world) difference from the initial checkpoint, hierarchical bootstrap with
    2,000 resamples, percentile CI95 lower bound > 0 and every seed > 0;
  * the screen is heldout caused minus random's on the same worlds, CI95 lower bound > 0.05, per type.
  No threshold differs from the protocol text.
* **Training and evaluation paths did not change.** Between 3f26aec7f and the later source commits, `phase2_pilot.py`
  changed in `Phase2Evaluator` / `episode_metrics` / `make_learner` / `cmd_train` / the harness class only by labels,
  run groups, annotations, the `protocol()` declaration and the CAM_ARMS membership.
  * Arms 5-6 ran on feat's harness.
  * The discovery rollout and detector changed between the two code bases only additively: an optional evaluator
    `action_map` and a `knowledge_state` report. The attributed detector is unchanged.
  * So arms 1-3 and 5-6 are evaluated by the same metric.
  * Consistent with this, the random, frozen and wm_dreamer_frozen evaluations are byte-identical at every
    checkpoint (common random numbers): random's checkpoint-0 comparator equals its 1e6 evaluation.

### 2. Isolation and accounting

**Isolation.**
* `test_pools_disjoint_balanced_and_mechanism_free`: pool files carry no mechanism words, and the npz keys are params
  / states only.
* The evaluator directory is 0700. All processes run as root in one process with the evaluator, so this is
  convention plus code review, not enforcement.
* `test_learner_receives_only_v5_inputs_in_training_and_evaluation`: spies the object path (CAM) only; act / observe
  numeric streams, with no forbidden words in inputs or checkpoints.
* Fused arms receive `env.observe` arrays inside the jitted rollout by construction; there is no spy test for them.
* I found no path from evaluator records to a learner.

**Frozen evaluation.** In 175 / 175 evaluation records (all 24 runs, at 10:17Z), `frozen` and `knowledge_state_unchanged` are true.
`run_set` raises `EvaluationViolation` if the state changes, so the flag cannot be written true after a change. For
fused arms the check is trivially true: the rollout is a pure function of copied params.

**Accounting** (`p2_accounting.py`, every run_end):
* active + inactive slot-steps = 2 x environment ticks in 21 / 21 finished runs;
* evaluation transitions = the sum of the evaluation records' transitions in 21 / 21;
* PPO replayed = 3 x active exactly (4 epochs), and gradient updates = 16 x learner updates;
* wm_dreamer imagined 31,088,640 per seed, in its own counter (93,265,920 over 3 seeds; the report's section 2 table
  prints the 3-seed totals without saying so);
* the per-arm CPU-h, wall, FLOPs and RSS equal the report's section 6 table.

### 3. Statistics

`p2_recompute.py` reads the run records directly (not the driver). For each quantity it builds the [seed, world]
matrices and computes the mean, the per-seed values, the difference to random (random at target 0) and the paired
difference to the initial checkpoint. It bootstraps them twice:
* with `hierarchical_replicates` under the driver's stream labels: equal to summary.json to <= 1e-15;
* with my own two-way bootstrap (numpy, 4,000 resamples): equal to within about 0.005.

| quantity | report | recomputed |
|---|---|---|
| random@1e6 held-out return | 0.024 [0.001, 0.062] | 0.0236 [0.0006, 0.0615] |
| cam@1e6 held-out return; vs init (seeds) | 0.045 [0.011, 0.089]; +0.008 [-0.029, 0.045] (+0.021, -0.013, +0.015) | 0.0455 [0.0113, 0.0885]; +0.0077 [-0.0285, 0.0450] (+0.0209, -0.0127, +0.0149) |
| ppo@1e7 held-out vs init (seeds) | +0.019 [-0.011, 0.053] (+0.043, +0.004, +0.009) | +0.0186 [-0.0107, 0.0535] (+0.0433, +0.0038, +0.0086) |
| ppo@1e7 familiar return; vs init (seeds) | 0.438 [0.004, 1.181]; +0.67, +0.40, +0.23 | 0.4379 [0.0036, 1.1805]; vs init CI [0.000, 1.110] (+0.669, +0.404, +0.227) |
| ppo@1e7 held-out minus familiar | -0.395 [-1.141, 0.033] | equal (summary; per seed -0.61, -0.36, -0.22) |
| ppo@1e7 ep_len vs init | +8.0 [3.1, 11.5] | +7.97 [3.15, 11.52] |
| wm_dreamer@1e6 return; vs random; vs init | 0.101 [0.011, 0.264]; +0.078 [-0.014, 0.238]; +0.065 [-0.020, 0.201] | 0.1015 [0.0112, 0.2636]; +0.0779 [-0.0141, 0.2381]; +0.0646 [-0.0200, 0.2015] |
| wm_dreamer@3e5 vs init | +0.059 [0.004, 0.133] | +0.0590 [0.0044, 0.1333] (also vs random +0.072 [0.007, 0.158], not reported) |
| ppo_icm@1e6 return vs init | -0.034 [-0.076, -0.001] | -0.0344 [-0.0761, -0.0014] (my bootstrap [-0.0762, -0.0025]) |
| ppo_icm@1e6 thermal caused vs random | 0.214 vs 0.117: +0.096 [-0.036, 0.242] | 0.2135, +0.0964 [-0.0365, 0.2422] |
| learns at all, final checkpoint, every arm | none | none (wm_dreamer would pass at 3e5 only) |
| screen, every arm x type x checkpoint (>= 2 seeds) | none passes | none passes |

* **Clustering.** The unit is the (seed, world) cell. Worlds are resampled with one draw shared by the arms compared,
  and seeds per arm. The paired vs-init differences are formed per (seed, world) before the bootstrap. Generalisation
  gaps resample seeds jointly and each set's worlds independently. This is correct.
* **The S = 3 caveat.** Resampling 3 seeds sees about 2/3 of the between-seed variance, so every CI here is somewhat
  too narrow. In WS-STAT's C6-SCI-3 setting (my review REV_C6SCI3.md, probe FH4), this moves a nominal 2.5%
  one-sided test to about 4-5% when seed variance dominates.
* **Wording stronger than the numbers:**
  * (3a) wm_dreamer: "the one learner whose reward-seeking transferred to unseen layouts, at least partly" and "the
    same gain on familiar and novel layouts". The gains vs random and vs init are not significant at 1e6, and the
    gap CIs span +-0.2, so "the same" is not established.
  * (3b) ppo_icm: "curiosity moved behaviour away from the declared reward" and "heating cells". See item 9 and the
    ablation evidence below. Its return fall vs init has a CI upper bound of -0.001 at S = 3. It was never compared
    with ppo@1e6 (-0.009 [-0.045, 0.018]), which is the comparison that would isolate curiosity.
  * (3c) Section 7: "ppo_icm's heating (a trend, below the margin)". The held-out point estimate (+0.096) is about
    2x the margin; only its CI lower bound is below it.
  * (3d) PPO "layout memorisation": every seed's gap is negative, but the CI includes 0 ([-1.141, 0.033]), and the
    familiar-vs-init CI lower bound is exactly 0.000. The conclusion is right, but it rests on WS-DIAG's later
    start-cell test (D6-101: +0.005 [-0.033, 0.035] when the start cell moves), which the report should cite.
  * (3e) The intermediate-checkpoint positives (wm_dreamer@3e5 learns-at-all; CAM D1 neg-MSE at 1e4 and 3e5) are
    single passes among about 6 looks per arm, at S = 3. Report them as such.

### 4. Is "0 discoveries" meaningful?

* **What the D3 verdict could detect at this design** (32 fresh worlds per type, 3 seeds, E = 4, also for CAM: its
  ObjectArm uses the verifier's default E):
  * WS-DX (DISCOVERY_PROTOCOL 8.7, merged D6-102): the MDE at power 0.8 is 0.15 above the strongest chance control
    for a learner with E = 4 and 5 seeds. At 2x margin, the detection probability is 0.27-0.79 by type.
  * WS-STAT (STAT_C6SCI3 11.3), learner-like candidates with seed heterogeneity at S = 3 (P5): an effect of 0.10 is
    VERIFIED in 5.8-8.2% of cases.
  * At this pilot's 3 seeds, the D3 verdicts reliably flag only effects of roughly 0.15-0.20 or more.
* **What the pilot can still say.** The frozen evaluation estimates each effect directly. At each arm's final
  checkpoint, the CI95 upper bound of heldout caused minus random is:
  * <= 0.081 for every arm and type, except ppo_icm thermal (0.242);
  * 0.08 for cam intake and wm_dreamer intake;
  * 0.06 for ppo thermal.

  Per-type cells have 16 worlds x 4 episodes x 3 seeds.
* **Reading.** "No learner learned to reproduce a mechanism" is supported for effects above about 0.08, except
  ppo_icm thermal. "The instrument could not have seen it" applies to effects of 0.05-0.15 in the D3 verdicts, which
  add little beyond the screen here. The report says sensitivity is "not measured by this pilot" and cites WS-DX's
  0.25-0.33 weak positives at 5 seeds; it should state the pilot's own MDE.

### 5. Fairness

* **wm_dreamer** was tuned (PHASE2_HP) on development A-intake train-split worlds of this family and signal.
  * Amendment B: "its numbers therefore carry NO held-out-competence claim".
  * Section 4's transfer statement and section 0's "largest held-out return of any arm" (an inter-arm ranking) carry
    that tuning advantage. The first breaks amendment B.
* **PPO at 1e7 vs the others at 1e6.**
  * Section 0's "the only learning that appeared did not transfer" is a within-arm statement and fair.
  * At the common 1e6 point PPO learned nothing either (held-out -0.009 [-0.045, 0.018]; familiar 0.060).
* **CAM is untuned by design and runs on the defective adapter 5.0.**
  * Section 6's "CAM costs about 70x PPO's CPU and 90x its training FLOPs per real transition, and learned no more"
    is a fair cost statement. The ratio is 68x; CAM's figure includes its in-process evaluation, about 16% of its
    wall.
  * "Sample efficiency ... unfavourable" is unsupported: no arm reached competence, so neither arm has a defined
    sample efficiency.
  * Every CAM-vs-other comparison must carry "adapter 5.0, untuned, 1e6".
* **ppo_icm** shares PPO's L1-tuned settings plus ICM defaults. Its comparison with its own initial weights is fair.
  Its causal attribution to curiosity needs ppo@1e6 as the comparator (3b).

### 6. World reuse

* The D3 fresh sets are `dev_seeds("A-<type>", 32, "val")`, i.e. val block 0-31, inside WS-DX's development blocks
  0-63.
* **Learners never saw them.** The run tree's `pools/manifest.json` has 19 sets (amendment B's pstore sets
  included), with requested and used seeds pairwise disjoint. I checked this. The committed `results/pools.json` is
  an older copy without the pstore sets.
* **Comparisons are paired by world.** Every candidate and control is evaluated on the same worlds, so reuse cannot
  create or hide a learner-vs-control difference.
* **What reuse does affect.**
  * Any verifier design choice tuned on those worlds would shift sensitivity rather than the rejection of
    chance-level learners.
  * The pilot's D3 rejections are not independent evidence about the verifier.
  * The CAM first-observation D1/D2 uses the same `d3-fresh-intake` worlds.
* The report's caveat 5 states the reuse and the fix (another block or sealed worlds). That is adequate.

### 7. CAM labelling

* Run records:
  * cam-s1 / s2 carry the 5.0 label in run_start;
  * cam-s0's run_start predates the field (adapter_version 1); its `annotations.json`, written post hoc, carries the
    label, as amendment A says.
* summary.json `runs.*.cam_adapter`, the score files (`cam_adapter` in every row) and tables.md (header line) are
  labelled.
* `load_runs` raises on a group with mixed adapter labels. cam60 is its own group; its 0-3e3 checkpoints evaluate
  identically to cam's, as they should, since no update has happened yet.
* Gaps:
  * section 0's compute row ("CAM-baseline: 17 CPU-h ...") has no adapter label;
  * the registry's 12 cam outcome records carry no adapter label (the candidates do).

### 8. Deleted smoke runs

* summary.json lists 24 runs, all under `/workspace/crucible6-runs/exp/phase2/runs/` with protocol run ids.
  `load_runs` admits only `<group>-s<seed>` ids from that directory.
* Every run file begins at seq 0 with prev_sha256 = 0: none was appended to a smoke record.
* The registry has no smoke entry (0 matches).
* So no number in PHASE2_PILOT.md, summary.json or tables.md depends on the smoke runs.
* The smoke runs themselves (`exp/smoke/phase2/runs/random-s0, ppo-s0, cam-s0, cam-tp`, 8,127-43,417 transitions)
  carried the pilot's experiment id. They appear in the Observatory's live snapshots for that id from 21:59Z to
  22:12Z. Those snapshots are still in the Observatory's report store, labelled as the pilot's experiment, before
  the protocol existed. I read that store read-only, for this item only.
* I found no committed record of the deleted directories' sha256 on exp-1, exp-wm or feat. The Observatory's
  `DELETED-live-20261208.sha256` lists WS-OBS's own smoke runs only. CANNOT CHECK the stated hashes.

### 9. Honesty of negatives

**Stated, and adequately:**
* the intake signal rewards the primary manifestation of intake only (sections 1, 3 and caveat 4);
* the WAIT-only body-heat floor of 9-13% (section 3);
* the tuning and budget disparity (caveat 3);
* C6-CAM-1 (caveat 2);
* world reuse (caveat 5);
* the two verifier versions (caveat 6);
* the MKL_DYNAMIC differences. cam-s1's setting is documented in `logs/lane-L1.log`, not in its run_start.

**Omitted:**
1. **Power.** See item 4.
2. **The heat-type metric credits passive firings, and it decides the one positive-looking learner effect.**
   * ppo_icm thermal on the D3 fresh worlds (`scores/feat-d694/d3/ppo_icm-1000000/p2-ppo_icm-1000000-thermal.json`):
     * do(trigger actions := WAIT) leaves its caused rate at 0.117 against 0.128 unablated (drop 0.010, CI95 lower
       bound 0.0), with chance 0.108;
     * so `trigger_actions_to_wait` FAILs (intervened excess hi 0.079 > 0.05);
     * the cause-species knockout removes it (0.0).
   * The firings need the cause species but not ppo_icm's own trigger actions: they are passive.
   * Its agents also live 13.5 ticks longer. Under DISC_D3 v1's proximity attribution, both raise the credited
     rate. Under DISC_D3 v2 (E1, adopted by D6-102) such firings are credited to nobody.
   * The report instead reads them as curiosity-driven heating.
3. **The S = 3 and multiplicity weakness** of the borderline positives (3e).

## Required fixes (before PHASE2_PILOT.md's conclusions are cited)

1. **ppo_icm** (sections 0 if mentioned, 4 and 7).
   * Replace the curiosity and heating reading with the verifier's ablation result: its thermal firings survive
     do(trigger actions := WAIT), so they are not its own heating. They are consistent with passive body heat from
     longer-lived agents near deposits under the v1 attribution.
   * Either compare ppo_icm with ppo at 1e6 before attributing anything to curiosity, or drop the attribution.
   * Section 7's "a trend, below the margin" should read: "a held-out point estimate of +0.096 (about 2x the
     margin), not significant, and passive per the ablation".
2. **wm_dreamer** (sections 0 and 4). Remove "the one learner whose reward-seeking transferred to unseen layouts" and
   "the same gain on familiar and novel layouts", or restate them as non-significant and carrying the
   tuning-on-this-family caveat, as amendment B requires.
3. **Power** (sections 0 and 7). Add the pilot's own detectable effect:
   * the D3 verdict at W = 32 and S = 3 detects only effects of about 0.15-0.20 or more (WS-DX 8.7; WS-STAT P5);
   * the frozen-evaluation upper bounds (<= 0.08 except ppo_icm thermal) are what support "no learner reproduced a
     mechanism".
4. **Numbers and wording.**
   * Section 0: CAM's training FLOPs per 1e6 transitions per seed are 1.1e15 (3.4e15 is the 3-seed total).
   * Section 6: drop "sample efficiency ... unfavourable".
   * Section 2: say that the gradient-update and imagined-transition columns are 3-seed totals.
   * Section 0's compute row: label CAM "adapter 5.0".
5. **Borderline positives.** Flag wm_dreamer@3e5, CAM's intermediate D1 gains and ppo_icm's return fall as single
   passes at S = 3 among about 6 looks per arm. Cite WS-DIAG's start-cell test for PPO memorisation.

## Nice to have

* Refresh `results/pools.json` from the run-tree manifest (it lacks the amendment-B pstore sets).
* Commit the deleted smoke directories' sha256 (or point to where they are). Mark or purge the Observatory's live
  snapshots of the pilot id taken before 22:15Z.
* Add the adapter label to the registry's CAM outcome records.
* A fused-path input spy test, matching the object-path one.
* Record `MKL_DYNAMIC` in run_start for runs on exp-1 too (cam-s1).

## cam60 (CAM-baseline, adapter 6.0): PENDING

Status at this review (10:17Z):
* cam60-s2 at 301,871 transitions (7 evaluations); cam60-s0 / s1 at about 100,000 (6 evaluations each); no run_end.
* Scoring at 1e5 / 1e6 is queued.

Checked already:
* start times after amendment C (cam60-s2 06:28:17Z, s0 / s1 08:20:13Z; source 2c08cfec3, clean);
* adapter 6.0 label, `impl` fast and threads 2 recorded in run_start and `annotations.json`;
* a separate run group, never pooled with cam (5.0);
* every evaluation frozen with knowledge state unchanged;
* `MKL_DYNAMIC=FALSE` recorded.

To review when scores are committed (the coordinator will message):
* the same recomputation (`p2_recompute.py` covers any arm);
* learns-at-all and the screen at 1e6;
* the accounting identities, including adapter 6.0's dropped transitions (counted toward the budget);
* D3 / D1 / D2 verdicts and power;
* labelling in the updated PHASE2_PILOT.md sections 0 and 5.

## Reproduction

```
python -I docs/reviews/rev_phase2_evidence/p2_runs.py          # run census, hash chains, start times, sources
python -I docs/reviews/rev_phase2_evidence/p2_accounting.py    # accounting identities and per-arm totals
python -I docs/reviews/rev_phase2_evidence/p2_recompute.py <crucible6/src> <summary.json from results/>
```

All three ran under `taskset -c 28-29,84-85` with `CUDA_VISIBLE_DEVICES=""`, `JAX_PLATFORMS=cpu` and
`OMP_NUM_THREADS=1`; their outputs are in `rev_phase2_evidence/logs/`.
