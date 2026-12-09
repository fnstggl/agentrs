# Independent review: Phase 2 pilot, cam60 section and the review fixes (WS-REV3)

Reviewer: WS-REV3. I am independent and skeptical: I did not write the driver, the adapter, the verifier or the
report, and I did not write the earlier review. Date: 2026-12-09. DEVELOPMENT data only.

This review closes the Phase 2 review. The earlier review is `docs/reviews/REV_PHASE2_PILOT.md` (c6/rev-1 cb9716e43).
It left its cam60 section PENDING.

**Subject**
* Branch `origin/c6/exp-wm` a6a85521c, which holds three commits under review:
  * 2d683c7dc: the review fixes;
  * 29b92c72b: the registry annotation;
  * a6a85521c: the cam60 section and the final results.
* Report: `docs/PHASE2_PILOT.md`, sections 0, 2, 5, 6, 7 and 9.
* Results: `experiments/discovery/phase2/results/` (summary.json generated 19:40:10Z at 29b92c72b).
* Run tree, read only: `/workspace/crucible6-runs/exp/phase2/` (runs cam60-s0..s2 and cam-s0..s2, random-s0..s2,
  checkpoints, scores, registry, pools).
* Protocol: `experiments/discovery/phase2/PROTOCOL.md`, amendment C.
* Rulings: `docs/DECISION_LOG.md` D6-101 to D6-104 (on feat).

**Evidence.** Scripts and logs are in `docs/reviews/rev_phase2_cam60_evidence/`. Nothing of WS-EXP's was edited.
* Compute: under 0.2 CPU-h, on CPUs 30-31 and 86-87, with no GPU.
* The work was record parsing, reading 12 CAM checkpoints' counters, bootstraps, and two driver tests.

## Overall verdict: Phase 2 pilot COMPLETE as reported; cam60 numbers CONFIRMED; nine fixes CONFIRMED; cam60 reading SUPPORTED IN SUBSTANCE, worded slightly too strongly

**What holds.**
* **Order.** All three cam60 runs started after amendment C was committed and pushed, from that commit, with a clean
  worktree.
* **Numbers.** I recomputed 74 cam60 quantities from the raw run records. Each equals summary.json exactly. An
  independent numpy bootstrap agrees to within 0.005 on return and caused rate.
* **Criteria.** cam60 fails "learns at all" at all 7 checkpoints. The screen passes for none of the 40
  (checkpoint, type) cells.
* **Verdicts.** All 14 cam60 claims are REJECTED: 10 D3, 2 D1 and 2 D2.
* **Whole registry.** It holds 149 outcomes (105 D3, 22 D1, 22 D2). All are rejected and none is verified. The
  registry is append-only: each earlier committed registry hash is reproduced by a prefix of the current file.
* **Accounting.**
  * Adapter 6.0 dropped 9.1-9.4% of observed transitions.
  * From the checkpoints' own counters, observed = learned + dropped + still open, exactly, with the learned part a
    whole number of 32-step rows.
  * Observed equals the harness's active count at all 9 non-zero kept checkpoints.
* **The nine fixes.** All nine required fixes of REV_PHASE2_PILOT / D6-104 are implemented. The pools.json and
  smoke-run records are in. The fix commit changed no number, except "about 70x" -> "68x", which was the correction
  asked for.

**What should still change.** These are wording changes in sections 0 and 5, plus one ruling-compliance mark (R1-R4
below). No number changes, and no conclusion reverses.
* "Fixing C6-CAM-1 did not change the outcome" is true for every declared pass/fail outcome. It is not evidence that
  the defect was harmless, for three reasons:
  * The pilot cannot detect a moderate difference between the adapters. The difference in held-out return gain,
    cam60 minus cam, is -0.013 [-0.070, +0.041].
  * The one behavioural difference measured goes unmentioned: cam60's agents live 11.2 ticks longer than cam's at
    1e6, [3.7, 21.9].
  * Adapter 6.0 changes more than the defect.
* "Effects above about 0.04 are excluded" holds only nominally, under the 3-seed bootstrap.

**Blockers:** none. The pilot's runs, scoring, records and results are complete and reproduce. R1-R4 should be
applied before the CAM conclusions of PHASE2_PILOT.md are cited (Gate 2, Phase 3 documents).

## Verdict per item

| # | item | verdict | evidence in one line |
|---|---|---|---|
| 1 | Order (cam60 after amendment C, clean committed code) | CONFIRMED | Amendment C 2c08cfec3 was committed at 01:56:15Z and pushed at 01:56:22Z (local reflog of origin/c6/exp-wm, "update by push"). run_start: s2 06:28:17Z (cam-s2 ended 06:27:54Z), s0 and s1 08:20:13Z. source_commit 2c08cfec3 in all three; worktree_dirty False; MKL_DYNAMIC=FALSE and threads 2 recorded. The adapter module sha256 in run_start equals the file at 2c08cfec3 and at a6a85521c. |
| 2 | cam60 numbers and CIs | CONFIRMED | 74 quantities, recomputed with the library bootstrap and the driver's stream labels: 0 difference from summary.json. My own bootstrap agrees within 0.0053 on return and caused, 0.016 on discrimination and 0.11 ticks on ep_len. Every number in sections 0 and 5 that I checked matches (table below). |
| 3a | Fix: power statement | CONFIRMED | Present in sections 0 and 7 and caveat 10. The sources it cites exist (DISCOVERY_PROTOCOL 8.7, STAT_C6SCI3). |
| 3b | Fix: frozen-evaluation upper bounds | CONFIRMED (one nit) | The section 7 table matches summary.json: 40 cells, 0 mismatches, and its max-upper-bound column matches. Nit: "<= 0.08" against cam (5.0) intake at 0.0807 (printed 0.081). |
| 3c | Fix: ppo_icm passive heat | CONFIRMED | Sections 0, 4 and 7 and caveat 11 are corrected, and nothing is attributed to curiosity. 0.128 -> 0.117, drop 0.010, lower bound 0.0, excess upper bound 0.079, FAIL: all equal to the evidence file's `trigger_actions_to_wait`. |
| 3d | Fix: no wm_dreamer transfer claim | CONFIRMED | "Largest held-out return" and "transferred" were deleted. Section 0 now reads "No transfer was shown ... no held-out-competence claim", and section 4 reads "Numbers only, side by side ... None of the 1e6 gains is significant". |
| 3e | Fix: CAM FLOPs per seed | CONFIRMED | Section 0: 1.1e15 per seed (3.4e15 for 3 seeds). cam60 is 1.0e15 per seed (recomputed 1.03-1.06e15). |
| 3f | Fix: registry annotation; registry not rewritten | CONFIRMED | 76 annotated records cover every CAM line (cam 24+24, cam60 14+14), with 0 mismatches of line, record_sha256, discovery_id or label. The annotation's registry sha256 equals the current file. My own chain check of 298 lines passes. The sha256s committed at 08:33Z, 09:38Z and 18:06Z are each reproduced by a prefix of the current file. The new test passes. |
| 3g | Fix: deleted_smoke_runs.json | CONFIRMED | It holds 4 hashes plus the unhashed smoke cam-s0 and the unhashed checkpoints and logs, with reason and times. The 4 hashes equal those in WS-EXP's session scratch file `smoke_hashes.txt` (mtime 2026-12-08 22:25:12Z). This upgrades REV item 8's CANNOT CHECK as far as it can go: the deleted files cannot be re-hashed. |
| 3h | Fix: pools.json keeps both disjointness checks | CONFIRMED | 20 sets; its pool entries equal the run-tree manifest's, and the 15 earlier entries are unchanged. `disjoint_checks` keeps the 21:59:12Z check (14 sets), the 01:36Z amendment-B check (6 sets; reconstructed and labelled approximate) and a 10:28Z pairwise check of 19 sets. My own check: 1,702 seeds, no clash. familiar is a declared subset of train. |
| 3i | Other fixes (PPO memorisation, sample efficiency, single passes, 3-seed totals, 5.0 compute label) | CONFIRMED | These are in sections 0, 2, 3, 4, 6 and 7. The fix commit removed only two numbers: 0.024, in the deleted wm_dreamer ranking, and 70 (-> 68x). |
| 4a | "9% dropped from segments" accounting | CONFIRMED (one interpretation note) | It is an exact identity from the checkpoint counters, and counting the dropped transitions as experience is correct. Note: the drops are not a random 9% (see below). |
| 4b | "Fixing C6-CAM-1 did not change the result" | SUPPORTED for the declared outcomes; PROBLEM in wording | The arms are not shown equivalent: return-gain difference -0.013 [-0.070, +0.041]; survival differs by +11.2 [3.7, 21.9]. Adapter 6.0 bundles further changes. R1, R2. |
| 4c | "every upper bound <= 0.036, so effects above about 0.04 are excluded" | Numbers CONFIRMED; PROBLEM (minor wording) | The claim holds nominally per type. A seed-level t interval allows 0.063 for thermal. Four of the five types are objective-limited. R3, R4. |
| 4d | Labelling, never pooled, frozen evaluation | CONFIRMED | Every run_start, annotations.json, score row (14/14) and registry annotation carries the 6.0 label. cam60 is its own group. 24/24 evaluations are frozen with knowledge state unchanged. There are no resume or failure records. Hash chains: 3/3 OK, and the file sha256 equals summary.json's. |
| 5 | Anything blocking "Phase 2 pilot complete" | NONE | Nothing is running (checked with ps during this review, after 19:51Z). The remaining items are wording (R1-R4) and records nice-to-haves (N1-N8). |

## Evidence

### 1. Order

From `c60_census_accounting.py` (log `logs/c60_census_accounting.log`) and git.

| run | run_start (UTC) | source commit | worktree_dirty | CPUs (siblings) | run_end |
|---|---|---|---|---|---|
| cam60-s2 | 06:28:17 | 2c08cfec3 | False | 44, 45 (two physical cores: siblings 100, 101) | 11:06:39, budget reached |
| cam60-s0 | 08:20:13 | 2c08cfec3 | False | 36, 92 (one core and its hyperthread) | 15:18:57, budget reached |
| cam60-s1 | 08:20:13 | 2c08cfec3 | False | 37, 93 (one core and its hyperthread) | 15:22:22, budget reached |

**When amendment C was published.** 2c08cfec3 (amendment B final text and amendment C) was committed at 01:56:15Z.
The local reflog of `origin/c6/exp-wm` records "update by push" at 01:56:22Z. Both are 4.5 h before the first cam60
run.

**The code the runs used, and the code after them.**
* No file under `crucible6/src` changed between 2c08cfec3 and a6a85521c.
* After 2c08cfec3, `phase2_pilot.py` changed only in:
  * `cmd_summarize` and `render_tables` (c6c0c9f29 and earlier);
  * the pools-manifest merge and `registry_adapter_annotations` (2d683c7dc).

  Training, evaluation and scoring code are therefore the run-start commit's.
* `module_sha256` cf971dab… in run_start equals sha256 of `learners/cam_adapter.py` at 2c08cfec3 and at a6a85521c.
* The configuration differs from cam's run_start (cam-s1) only in:
  * adapter version, label and implementation;
  * segment-collection fields;
  * `threads` 2 instead of 8;
  * feat's identity and evaluation_protocol blocks.

  No hyperparameter differs.

**Scoring.** The registry's `architecture_commit` is d2c46d952 for the 1e5 claims and c6c0c9f29 for the 1e6 claims.
Both were pushed (08:39:28Z and 09:46:10Z) before scoring began (10:14Z and 15:22Z). Every score row uses all 3 seeds.

### 2. Numbers

**Method.** `c60_recompute.py` (log `logs/c60_recompute.log`, rows in `logs/c60_recompute.json`):
* It reads `run_record.jsonl` with json and hashlib only, and checks each hash chain.
* It builds the per-(seed, world) matrices, asserting the same world order across seeds, arms and checkpoints.
* It bootstraps them twice:
  * the library `hierarchical_replicates` with the driver's stream labels;
  * my own numpy two-way bootstrap (worlds shared by the arms compared, seeds per arm, 4,000 resamples).

| quantity (held-out unless stated) | report | recomputed (library bootstrap = summary.json) |
|---|---|---|
| return @1e6 | 0.032 [0.000, 0.074] | 0.0321 [0.0001, 0.0745] |
| vs init @1e6 (seeds) | -0.006 [-0.054, 0.043] (-0.018, -0.030, +0.031) | -0.0057 [-0.0537, 0.0430] (-0.0179, -0.0301, +0.0310) |
| vs init @1e5; @3e5 | -0.014 [-0.052, 0.021]; -0.002 [-0.028, 0.024] | -0.0137 [-0.0521, 0.0210]; -0.0019 [-0.0278, 0.0236] |
| learns at all, all 7 checkpoints | fails at every one | fails at every one: no CI lower bound > 0; no checkpoint has all seeds > 0 |
| ep_len vs init @1e6 | +18.1 [15.6, 20.5] | +18.12 [15.65, 20.49] (seeds +15.4, +20.6, +18.3) |
| caused per type @1e6 | 0.021 / 0.089 / 0.049 / 0.003 / 0.000 | 0.0208 / 0.0885 / 0.0495 / 0.0026 / 0.0000 |
| caused minus random @1e6, upper bounds | +0.036 / +0.016 / +0.023 / +0.010 / +0.000; max 0.036 | 0.0365 / 0.0156 / 0.0234 / 0.0105 / 0.0000 (deltas and lower bounds also equal) |
| screen, 8 checkpoints x 5 types | no pass | no pass; the largest lower bound is intake@1e4 at +0.0026 |
| familiar; novel return | 0.078 [-0.000, 0.191]; 0.061 [-0.006, 0.177] | 0.0783 [-0.0001, 0.1907]; 0.0607 [-0.0063, 0.1768] |
| held-out minus familiar; novel minus held-out | -0.046 [-0.162, 0.032]; +0.029 [-0.049, 0.144] | -0.0462; +0.0286 (my resampling: [-0.166, 0.035], [-0.052, 0.147]) |
| D1 neg-MSE @1e6; vs init | -2.641; +0.039 [-0.012, 0.094] | -2.6410; +0.0392 [-0.0123, 0.0938]. The zero predictor is -2.6397 |
| D2 discrimination @1e6; vs init | 0.542; +0.039 [-0.109, 0.193] | 0.5417; +0.0391 [-0.1094, 0.1927] |
| neg-MSE single passes @1e4; @1e5 | +0.046 [0.021, 0.066]; +0.038 [0.007, 0.073] | +0.0463 [0.0211, 0.0661]; +0.0375 [0.0074, 0.0729] |
| D3 @1e6, candidate vs random (fresh worlds) | 0.018 / 0.089 / 0.133 / 0.000 / 0.001 vs 0.030 / 0.108 / 0.129 / 0.001 / 0.003 | equal (score file); 5/5 REJECTED (reproducibility, generalisation, attribution) |
| D3 @1e5; D1 / D2 @1e5 and @1e6 | REJECTED | 5/5 REJECTED; D1 REJECTED; D2 REJECTED (also fails intervention) |
| registry | 149 outcomes (105 / 22 / 22), 0 verified | equal; cam60 has 14. Per group: random 10, frozen 10, ppo 30, cam 24, wm_dreamer 34, wm_dreamer_frozen 17, ppo_icm 10, cam60 14 |
| cam (5.0) reference row | 0.045 [0.011, 0.089]; +0.008 [-0.029, 0.045]; ep_len +6.9 [-3.8, 13.5] | 0.0455 [0.0113, 0.0885]; +0.0077 [-0.0285, 0.0450]; +6.93 [-3.79, 13.51] |
| compute | 36.8 CPU-h, 18.7 h; per seed 9.0-14.0 CPU-h, 4.6-7.0 h, 1.0e15 FLOPs; 53-85 transitions/s; 6.2 GB | 36.84, 18.65; 8.98-13.98, 4.64-7.04, 1.03-1.06e15; 52.9-85.4; 6.17 GB. Evaluation 7.8-14.1 min per checkpoint (report: "about 12-14") |

* The frozen@1e6 and cam60@1e6 intake rows of section 7 are identical: +0.010 [-0.013, +0.036].
  * I checked that this is not a copying error. The two arms have the same count of caused agent-episodes (8 of 384).
  * Their bootstraps were computed separately: the CI ends differ in the 17th digit.
* The section 7 table (`c60_section7_table.py`): 40 cells checked against summary.json, 0 mismatches.

### 3. The nine fixes

These are the required fixes of REV_PHASE2_PILOT, as listed in D6-104.

| fix | where | verdict |
|---|---|---|
| 1. wm_dreamer transfer claim removed | sections 0, 4 | CONFIRMED. Section 4's numbers are unchanged; the amendment-B caveat is stated next to them. |
| 2. ppo_icm heating -> passive body heat; no curiosity attribution | sections 0, 4, 7; caveat 11 | CONFIRMED. The numbers equal `scores/feat-d694/d3/ppo_icm-1000000/p2-ppo_icm-1000000-thermal.json` (`checks.intervention.policy.trigger_actions_to_wait`). |
| 3. PPO memorisation softened; WS-DIAG cited | sections 0, 3, 7 | CONFIRMED ("consistent with memorisation"; +0.249 -> +0.005). |
| 4. CAM "sample efficiency" removed | section 6 | CONFIRMED ("no arm's sample efficiency is defined"; 68x). |
| 5. Power, and frozen upper bounds as the main negative evidence | sections 0, 7; caveat 10 | CONFIRMED (one nit, above). |
| 6. Single passes at S = 3 flagged | sections 0, 3, 4, 5, 7 | CONFIRMED, including cam60's D1 passes at 1e4 and 1e5. |
| 7. CAM FLOPs per seed | sections 0, 6 | CONFIRMED. |
| 8. CAM 5.0 labels; registry annotation without rewriting | section 0 compute row; section 7; results | CONFIRMED. The registry is append-only, by prefix hashes. `test_registry_annotation_labels_cam_records_without_rewriting` and `test_cam_adapter_versions_are_separate_arms` pass (`logs/pytest_annotation.log`, 2 passed). |
| 9. Deleted smoke runs' sha256 committed | section 8; results | CONFIRMED. The hashes match the scratch record of 22:25:12Z. |

Also implemented:
* the 3-seed-total column headers (section 2);
* pools.json refreshed with both checks (3h).

Still open, but disclosed: the fused-path input spy test (caveat 12) and cam-s1's MKL_DYNAMIC record (caveat 13).

### 4. Interpretation

**4a. Dropped transitions.**

The identity (`ckpt_counters.py` reads the adapter counters of the 12 kept cam60 checkpoints; log
`logs/ckpt_counters.json`):

| seed | observed (= harness active) | dropped | still open | learned = 32 x rows | learned share | updates (rows per update) | Adam steps |
|---|---|---|---|---|---|---|---|
| s0 | 1,000,009 | 94,126 (9.41%) | 379 | 905,504 = 32 x 28,297 | 90.55% | 256 (110.5) | 1,950 |
| s1 | 1,000,047 | 91,983 (9.20%) | 128 | 907,936 = 32 x 28,373 | 90.79% | 256 (110.8) | 1,990 |
| s2 | 1,000,026 | 91,392 (9.14%) | 890 | 907,744 = 32 x 28,367 | 90.77% | 254 (111.7) | 1,976 |

* The identity also holds at 1e5 and 3e5: 9/9 checkpoints, where observed equals the record's active count and the
  learned part is a whole number of rows.
* **Counting.** Counting the dropped transitions as experience is right:
  * the learner acted on them, and its recurrent state saw them;
  * only the loss never saw them;
  * amendment C declared this before the runs;
  * it is the conservative choice for any cost figure.
* **Not a random 9%.** By construction (CAM_ADAPTER 3.5c), what is dropped at each update is the open partial chunk
  of each actor put out of phase by a death. These are the transitions of agents that died or revived in that epoch,
  so they concentrate around deaths and new-episode starts (the first-dying agent of a world waits for its partner).
  Whether this matters is not measured. Say so (N5).
* **Less optimisation.** Against adapter 5.0, cam60 had:
  * 254-256 updates against 481-482;
  * 5,916 Adam steps against 7,015, i.e. 16% fewer (cam: 2,289 / 2,342 / 2,384 per seed);
  * a similar number of Adam steps per learned transition (2.15-2.19e-3, against 2.28-2.38e-3 per active transition).

**4b. "Fixing C6-CAM-1 did not change the outcome at 1e6"** (section 5 Reading; section 0, "gives the same answer").

Script: `c60_between_arms.py`, log `logs/c60_between_arms.log`. Comparisons are between arms, side by side, never
pooled: worlds shared, seeds per arm.

**Supported: every declared outcome is the same.**
* Learns at all fails at every checkpoint for both arms.
* Neither arm passes the screen.
* All 14 + 14 claims are REJECTED. (The cam-group registry also holds 10 integrated-verifier D3 rejections.)

**Not supported: that the adapters perform equivalently, or that C6-CAM-1 was harmless.**

| held-out @1e6 | cam (5.0) vs init | cam60 (6.0) vs init | cam60 minus cam, gain difference |
|---|---|---|---|
| return | +0.008 [-0.029, 0.045] | -0.006 [-0.054, 0.043] | -0.013 [-0.070, +0.041] |
| ep_len (ticks) | +6.9 [-3.8, 13.5] (seeds +13.5, +11.6, -4.3) | +18.1 [15.6, 20.5] (+15.4, +20.6, +18.3) | +11.2 [3.6, 21.8] (level difference +11.2 [3.7, 21.9]) |
| REACT attempts per agent-episode | +7.2 | +10.6 | +3.5 [-7.0, 12.2] |
| successful REACTs | +0.008 | +0.010 | +0.002 [-0.023, 0.029] |

* **Power.** At S = 3 the return comparison cannot exclude a difference between the adapters larger than either arm's
  own gain. The arms are 0.03-0.045 in level, and random's return is 0.024.
* **Survival.** cam60's agents live 11 ticks longer than cam's at 1e6. The two arms were equal at 3e5 (+4.6 and +5.1).
  * This is a single look at S = 3 and not a criterion.
  * But it is the one behavioural difference measured, and the Reading does not mention it.
  * cam60's own +18.1 is reported in section 5. Section 0 omits it: there, "No measurable learning on held-out
    worlds" for adapter 5.0 is followed by "the adapter 6.0 arm ... gives the same answer".
* **What changed between the arms.** Adapter 6.0 is a bundle, so neither a difference nor its absence can be credited
  to C6-CAM-1 alone. Against 5.0 it has:
  * exact replay (the fix);
  * about 91% of observed transitions learned;
  * about half as many updates, each larger;
  * 16% fewer Adam steps;
  * 2 torch threads instead of 8.
* The report's qualifier ("a statement about this design ..., not about CAM at larger budgets") is right, but not
  enough on its own.

**4c. "Every upper bound <= 0.036, so effects above about 0.04 are excluded for this arm."**

The numbers are right. The word "excluded" is stronger than 3 seeds allow.

| cam60 @1e6 caused minus random, CI95 upper bound | intake | thermal | ignition | mixing | catalysis |
|---|---|---|---|---|---|
| hierarchical bootstrap (driver, report) | 0.036 | 0.016 | 0.023 | 0.010 | 0.000 |
| seed-level t interval (3 seed means minus random's mean, t with 2 df) | 0.033 | **0.063** | 0.020 | 0.014 | -0.003 |
| bootstrap normal, seed variance inflated by S / (S - 1) = 1.5 | 0.033 | 0.020 | 0.024 | 0.010 | 0.004 |

* **Thermal under a seed-level interval.** Seed differences are -0.016, -0.070 and 0.000, so the bound is 0.063.
  * The seed-level t interval ignores world sampling and is conservative.
  * The 3-seed bootstrap is too narrow (REV_PHASE2_PILOT 3, repeated in the report's own caveat 10).
  * The truth lies between them, so "about 0.04" is a nominal figure.
* **Multiplicity.** There are five types per arm, with no adjustment.
* **Objective scope.** Thermal, ignition, mixing and catalysis are not reward-driven under the declared intake signal
  (D6-101 ruling 1). For them, a small upper bound says that CAM was not pushed toward these mechanisms. It does not
  say that CAM could not discover them.
  * The report states this at document level (section 1; caveat 4).
  * It does not mark the per-type results: sections 0, 3, 4, 5 and the section 7 table.
  * D6-101 ruling 1 requires the mark "in every Phase 2 and Phase 3 report".

### 5. Records outside the nine fixes (nice to have)

* **Integrated-scorer cam D1/D2 verdicts are not registered.**
  * Both score files for cam contain D1/D2 rows: integrated and feat-d694, at 1e5 and 1e6.
  * Only feat's 4 verdicts are registry outcomes (12:18Z and 16:16Z). The integrated scorer's 4 (all REJECTED) are
    not.
  * So "149 verification outcomes ... arms 1-4 by both verifiers" is exact for D3 only. The score files hold 153
    verdicts, all REJECTED.
* **verified.jsonl.** `registry/verified.jsonl` does not exist. The report calls it "empty", which says the same in
  substance.

## Required fixes

These are wording only, before PHASE2_PILOT.md's CAM conclusions are cited. No number or conclusion changes.

**R1. Section 5, "Reading".** Replace it with, for example:

> Adapter 6.0 did not change any declared outcome at 1e6: neither CAM arm passes learns-at-all, the screen or any
> D3 / D1 / D2 claim. This does not show that C6-CAM-1 was harmless:
> * the two arms' held-out return gains differ by -0.013 [-0.070, +0.041] (cam60 minus cam; 3-seed bootstrap), so
>   this pilot cannot detect a moderate difference between the adapters;
> * cam60's agents live 11.2 ticks longer than cam's at 1e6 ([3.7, 21.9]; a single look at S = 3, not a criterion);
> * adapter 6.0 changes more than the defect: it learns from about 91% of observed transitions, with about half as
>   many, larger updates, 16% fewer Adam steps (5,916 vs 7,015) and 2 torch threads instead of 8.
>
> This describes this design (untuned CAM-baseline, intake signal, 3 seeds, 1e6 transitions), not CAM at larger
> budgets.

**R2. Section 0, "Does CAM learn at all?", cam60 clause.**
* Change "gives the same answer" to "gives the same answer on every declared criterion".
* Add: "not a criterion: its agents live 18.1 ticks longer than at initialisation (+18.1 [15.6, 20.5], every seed +15
  to +21; adapter 5.0: +6.9 [-3.8, 13.5])".

**R3. Section 5, the upper-bound bullet.** Change "so effects above about 0.04 are excluded for this arm" to
"effects above about 0.04 are excluded nominally (3-seed bootstrap, somewhat too narrow; a seed-level t interval
allows up to 0.063 for thermal)".

**R4. D6-101 ruling 1, whole report.** Mark thermal, ignition, mixing and catalysis "not reward-driven under the
declared intake signal (objective-limited)" next to the per-type results:
* section 0, reproduction answer;
* the per-type columns of the tables in sections 3, 4 and 5;
* the section 7 table;
* the section 5 verifier bullet.

A column-header footnote is enough.

## Nice to have

* **N1. Section 5 placement.** "One physical core + its hyperthread per run" is wrong for cam60-s2. CPUs 44 and 45 are
  two physical cores (their siblings are 100 and 101). That explains its 85 against 53 transitions/s and its 9.0
  against 14.0 CPU-h. Numerics are unaffected: 2 threads in every seed.
* **N2. Section 5 compute.** Evaluation took 7.8-14.1 min per checkpoint, not "about 12-14".
* **N3. Section 5 prediction; section 0 prediction row.**
  * cam60's neg-MSE at 1e6 (-2.641) equals the zero predictor (-2.640). Its gain from initialisation (-2.680) is
    consistent with learning that reward is rare.
  * Add cam60 to section 0's prediction answer.
* **N4. Section 2.** Give cam's gradient updates (7,015; per seed 2,289 / 2,342 / 2,384) instead of "see
  summary.json", so that 6.0's 16% fewer Adam steps is visible.
* **N5. Section 5 runs paragraph.** Say that the dropped 9% are the partial chunks of actors put out of phase by
  deaths (concentrated near deaths and respawns), not a random thinning, and that their effect is not measured.
* **N6. Sections 0 and 7.** Say "149 registered outcomes; the integrated scorer's 4 cam D1/D2 verdicts (REJECTED) are
  in the score files only". Or register them.
* **N7. Section 7.** "<= 0.08" should read "<= 0.081" or "about 0.08" (cam 5.0 intake is 0.0807).
* **N8. Section 7.** `verified.jsonl` does not exist; it is not "empty".

## Reproduction

From `crucible6/`, with `CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1`, under
`taskset -c 30-31,86-87`:

```
PYTHONPATH=src python docs/reviews/rev_phase2_cam60_evidence/ckpt_counters.py <out.json>     # adapter counters of the kept cam60 checkpoints
python -I docs/reviews/rev_phase2_cam60_evidence/c60_census_accounting.py <ckpt_counters.json> experiments/discovery/phase2/results/summary.json
python -I docs/reviews/rev_phase2_cam60_evidence/c60_recompute.py src experiments/discovery/phase2/results/summary.json
python -I docs/reviews/rev_phase2_cam60_evidence/c60_between_arms.py src
python -I docs/reviews/rev_phase2_cam60_evidence/c60_scores_registry.py experiments/discovery/phase2/results
python -I docs/reviews/rev_phase2_cam60_evidence/c60_section7_table.py docs/PHASE2_PILOT.md experiments/discovery/phase2/results/summary.json
PYTHONPATH=src python -m pytest -q tests/test_phase2_pilot.py -k "registry_annotation or adapter_versions_are_separate"
```

`python` is `/workspace/venvs/crucible/bin/python`. Outputs are in `docs/reviews/rev_phase2_cam60_evidence/logs/`.
