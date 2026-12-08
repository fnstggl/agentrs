# Independent review: L4-T-L0toL1-ppo_rnn-intake-v1 (acceptance criterion L4, transfer)

Reviewer: independent adversarial audit (read-only), 2026-12-08.
Evidence reviewed: /workspace/crucible6-runs/l4/ (sources, targets, mint.log, score-20261208, score-20261208.log),
registered code at 0d4f05a95 (/workspace/agentrs-wt-c6-l4ev, clean), feat/crucible-6-universe at e44b251e2
(/workspace/agentrs-wt-c6). Reviewer scripts (own code; they do not import l4_protocol or the scorer's statistics) are
copied under review/scripts/.

## Verdict: ACCEPT-SCOPED

The registered PASS rule is met and I reproduce it from the raw evaluation arrays. The timeline, code identity,
integrity, and isolation evidence holds. I found no blocker. The registered scope (D6-71 (h)) is supported. It must
carry the qualifiers in section 9. The most important one: the effect is measured at a 5.24M-step target budget at
which every from-scratch control is still at the floor, and the experiment shows no total-compute advantage over
training directly on level 1.

## 1. Recomputed result (own code, from score-20261208/eval/*.npz)

The per-(seed, world) score is the mean of ep_net_chem over the world's 4 agents and 2 eval episodes, using the
`recorded` mask. All 71,168 agent-episodes are recorded. The arm mean is the grand mean over 5 seeds x 128 worlds.

| quantity | reviewer | decision.json |
|---|---|---|
| PT-FT mean | 45.938 | 45.938 |
| SCRATCH mean | 0.097 | 0.097 |
| PERM-FT mean | 0.086 | 0.086 |
| SHUF-FT mean | 0.078 | 0.078 (via arm_means) |
| PT-FT - SCRATCH | **45.840** | 45.840 |
| PT-FT - PERM-FT | **45.852** | 45.852 |
| CI95 vs SCRATCH (seeds per arm, worlds paired; 10,000 resamples, numpy PCG64) | **[31.24, 63.25]** | [31.24, 63.44] |
| CI95 vs PERM-FT | **[31.30, 63.35]** | [31.22, 63.46] |
| CI95 vs SCRATCH, seeds also paired (sensitivity) | [31.31, 62.93] | n/a |
| CI95 vs PERM-FT, seeds also paired (sensitivity) | [31.19, 63.80] | n/a |
| 5-seed paired t-interval vs SCRATCH / PERM-FT (sensitivity) | [37.2, 54.5] / [37.0, 54.7] | n/a |
| one-sided p (H0: delta <= 15), each test | 1/10,001 (0 of 10,000 replicates <= 15; min replicate 20.2 / 20.6) | 9.999e-5 |
| Holm-adjusted p, each test | 2.0e-4 | 2.0e-4 |
| per-seed PT-FT_s - SCRATCH_s (20..24) | 44.81, 49.59, 40.95, 38.19, 55.65 | identical |
| positive seeds | **5 / 5** | 5 / 5 |
| SHUF-FT - SCRATCH | -0.019 [-0.81, 0.83] | -0.019 [-0.79, 0.81] |
| L1REF transfer ratio (seeds 20, 21) | 1.025 | 1.025 |
| reviewer verdict | **PASS** | PASS |

Every arm's ep_net_chem and ep_len mean equals decision.json's arm_means exactly. The max absolute difference is 0.
The CI differences are Monte Carlo noise, at most 0.2.

## 2. Confirmed timeline (UTC, 2026-12-08)

| event | time | evidence |
|---|---|---|
| Registration commit 0d4f05a95 (D6-73) | committed 00:36:46, pushed 00:36:50 | git log; origin reflog |
| launch.log and first source run.log created | 00:37:04.10 | stat birth |
| Sources started | 00:37:05 (src-A, src-B, shuf-A); 03:10:31 (shuf-B); 05:16:54 (shuf-C) | manifests |
| Sources finished | src-B 03:10:27, shuf-A 04:03:02, src-A 05:16:51, shuf-B 05:51:14, shuf-C 06:30:40 | manifests, mtimes |
| Source-hash commit c6e81951e (D6-82) | committed 06:34:00, pushed 06:34:12 | git log; reflog |
| First target runs started | run.log births 06:35:02.21; manifests 06:35:03 (t-ptft, t-l1ref-20, t-l1ref-21) | stat, manifests |
| Targets finished | t-ptft 07:31:09, t-l1ref-21 07:44:06, t-l1ref-20 08:12:31, t-shufft 08:20:59, t-scratch 08:24:01, t-permft 08:46:43 | manifests, SHA256SUMS mtimes |
| Newest evaluated snapshot file | 08:46:43 (t-permft seed24 u00320) | mtime |
| mint.log created | 08:47:22.5 | stat birth |
| Sealed set created_at | 08:47:59 | mint.log, score manifest "sealed" |
| Commitment commit e82c2a5f9 (D6-86) | committed 09:40:05, pushed 09:40:11 | git log; reflog |
| Scorer started | 09:40:32.5 (score-20261208.log birth). Also 10:02:12 - 1,299.2 s total wall = 09:40:32.8 | stat; score manifest |
| Scorer finished | 10:02:12 | score manifest |
| Evidence archive tar.zst written (not yet committed) | 10:05:11-10:05:47 | /workspace/crucible6-runs/l4-archive |

All four ordering requirements hold:
* Registration preceded every run, by 14 s after the push.
* The source-hash commit was pushed 50 s before the first target process.
* The mint came 76 s after the last target finished.
* The commitment was pushed 21 s before the scorer created its log.

## 3. Findings

### F1 (major: scope, not a validity defect). The gating contrast is taken where every from-scratch control is at the floor; no total-compute advantage is shown
* SCRATCH is 0.10 and PERM-FT is 0.09 at u = 320. L1REF_5M is -0.04: it is the same start with a slower learning-rate
  anneal, so it independently replicates SCRATCH.
* On the training pool, direct level-1 training first reaches a 20-update running mean of ep_chem_net >= 15 at
  update 881 (seed 20) and 1,186 (seed 21). That is 14.4M and 19.4M agent-steps, about 3-4x the target budget
  (t-l1ref-*/seed*/curve.json).
* The 45.8 delta is therefore essentially PT-FT's absolute level. The 15-unit margin tests "PT-FT reaches more than
  about 15 on sealed level-1 worlds after 5.24M target steps". It does not test a measured speed-up over a control
  that is learning.
* At matched total compute there is parity. PT-FT uses 55.4M agent-steps in total and scores 47.5 on seeds 20 and 21.
  L1REF_50M uses 50.1M on level 1 and scores 46.3 (seeds 38.1 and 54.5). Transfer ratio 1.03, n = 2.
* This was visible in the pilots (D6-71: "SCRATCH and PERM-FT stay near 0 at 5.24M") and is the registered design, so
  it does not affect the verdict. The scope statement must still say it (section 9).

### F2 (minor). Target snapshot hashes were not committed before the mint
* Only the source hashes were committed before phase 2 (D6-82), as registered. The target snapshot hashes exist only
  on disk (manifests, SHA256SUMS) and in the score manifest written after the mint.
* All processes run as root (isolation is procedural, D6-13 not implemented). So the git record alone cannot rule
  out a post-mint substitution of a target snapshot.
* Mitigations:
  * every snapshot's mtime is before the seal;
  * the start parameters are recomputed from the committed sources;
  * my bit-exact retraining spot check (F3).
* Recommendation for future L-experiments: commit the target SHA256SUMS before minting.

### F3 (note: positive). Bit-exact reproduction spot check of a target snapshot
I retrained PT-FT seed 20 from the committed source to its first milestone (u = 160) on CPUs 104-111:
* code imported read-only from the evidence worktree at 0d4f05a95;
* the same XLA flags, 4 host devices, keys and hyperparameters;
* the level-1 training pool rebuilt from scratch with cache_dir=None;
* no checkpoint directory; nothing written outside the reviewer scratchpad.

Results (review/scripts/repro_target.py, log in review/scripts/repro_ptft20.log):
* The rebuilt pool's content sha256 is e43da3c6... = the registered TARGET_POOL_SHA256, rebuilt in 467 s.
* The start parameters equal the manifest's.
* The parameters after 160 updates have sha256 b1094a522a6c5b07... = the recorded params_sha256 of
  t-ptft/seed20/learner_u00160.msgpack. **Bit-identical.**
* All 160 curve rows (ep_chem_net, loss, entropy, ep_len) are identical to the recorded curve.json.

What this shows:
* The recorded snapshot was produced by the registered code from the committed source on the registered target pool.
* The training computation is deterministic under these settings, independent of the hyperthread-sibling lane it ran
  on.
* It strongly mitigates F2 for this snapshot. It is one seed and one milestone; the others are not reproduced.

### F4 (minor). Record inaccuracies in D6-86
* D6-86 says t-permft finished at 08:47:07. Its manifest "finished", its run.log "done" line and its SHA256SUMS mtime
  all say 08:46:43. The 08:47:07 may be the time the process exited.
* D6-86 says the scorer ran under taskset 28-35. The score manifest affinity is 28-39 (12 CPUs). That is still EL's
  CPUs and none of 0-23/56-79.
* Neither changes any ordering or result. The decision-log text should be corrected.

### F5 (minor). The score manifest does not record argv or the registry path
* The scorer's default `--registry` is the evidence worktree's own registry (0d4f05a95). There the commitment is the
  placeholder string, so a default run would have refused (good: it fails safe). The lead therefore passed the feat
  checkout's registry.
* The recorded registry_entry_sha256 f92491f1... equals sha256(json.dumps(entry, sort_keys=True)) of the L4-T entry at
  e82c2a5f9 (and at HEAD e44b251e2, unchanged). It differs from the 0d4f05a95 entry (1f28c80d...) and the D6-75 entry
  (98baef7b...). So the entry used is identified unambiguously.
* The registry diff from 0d4f05a95 to e82c2a5f9 is limited to:
  * the D6-75 restatements (controls, seeds.train_world_seeds, registry_format_corrections);
  * status;
  * the reserved sealed fields (sha256_commitment, pool_sha256, created_at, recorded).
* protocol_sha256 and training_code_trees are unchanged. I recomputed protocol_sha256 at 0d4f05a95: 4118f394... equals
  the registry. l4_protocol.DECISION equals the registry's statistics.decision exactly.
* Recommendation: the scorer should record its argv and the registry path.

### F6 (note, resolved during the review). The archive step
* The frozen procedure ends with "raw outputs archived to a pre-release with a committed manifest".
* The file l4-archive/c6-l4t-evidence-20261208.tar.zst exists (written 10:05). It verifies against its .sha256
  (11bbbb77...). It has 352 entries, including score-20261208. None of its entries has a sealed-set-like name (I
  counted only).
* When I started, no commit recorded the archive. During the review the lead committed
  crucible6/evidence/raw/L4-T-20261208/ARCHIVE.json (0d5f497f7 at 10:12:44, merged 4cc2fb820, pushed with 8004e13fb at
  10:17:38). It records tag c6-l4t-evidence-20261208 and sha256 11bbbb77..., the file I verified.
* The e3b0c442... entries in it are the empty lane-*.log files.
* I did not check the remote pre-release asset itself.
* After my checks the feat branch also moved to 8004e13fb (D6-88, "L4-T scored PASS (review pending)"). None of these
  commits touches the registered code or the L4-T registry entry used by the scorer.

### F7 (note). The "resumes" in the target manifests are by design, not crashes
* Every target seed records "resumed from checkpoint at update 160" (l1ref: 320). l4_target calls FusedTrainer.run
  once per milestone with the same ckpt_dir, so the second call reloads the full carry saved at the first milestone:
  env state, RNG, optimiser and parameters.
* All 22 target curves are contiguous: 320 or 3,060 rows, updates 1..N, monotone wall time.
* The scorer's checks confirm that every snapshot's stored n_updates equals its milestone and its params hash equals
  the manifest (I re-checked all 44 snapshots).
* No process was restarted: no "process_restart_at" entries in any manifest.

### F8 (note). Sealed-set disjointness is partly vacuous by construction, but the guarantee is real
* The sealed seeds have the top bit set (>= 2^31; checked at mint).
* The level-0 and level-1 training candidate sets are 3,000,000-3,020,479 and 4,000,000-4,020,479. Their overlap count
  of 0 is guaranteed by construction, so that part of the check is vacuous.
* The generator keys worlds on the full 32-bit seed (gen.world.generate: seed & 0xFFFFFFFF; Draws uses uint32), so
  distinct seeds give distinct world streams.
* The checks against the level-0/1/2 validation candidates (1,280 each), the L1 pilot validation set (128) and the
  other sealed sets (l1a2 301, l1c 128) are meaningful, because those seeds also have the top bit set. A chance overlap
  is about 1e-4 per set.
* The permitted `l4_seal.py verify --registered-commitment 86b2b363...` passed on my run. It printed:
  * commitment 86b2b363... and pool 6f5ae122...;
  * 8 selected worlds regenerated identically;
  * 8 skipped candidates re-rejected.
* The spot checks are keyed by the commitment, so every verify (mint-time, lead, scorer, mine) checks the same 8
  worlds and 8 skipped candidates. Re-running verify adds no new coverage.

### F9 (note). Leakage and isolation
* No training process could have read the sealed set or its salt:
  * the salt is created by secrets.token_hex in the mint at 08:47:59;
  * every training process had finished by 08:46:43 (manifests, SHA256SUMS, run.log "done" lines);
  * the mint refuses while any l1_run.py or l4_target.py process lives;
  * l4_target.guard_learner_side refuses at start and before each milestone if /root/.crucible6_sealed/l4 exists;
  * l1_run refuses at start for an L4-T experiment id.
* No other score output, dry run or evaluation of L4 snapshots exists under /workspace/crucible6-runs between the mint
  and 09:40. The only files written in that window are the L2 v2 stage-0 development runs, mint.log and the score log.
* Minor wording gap: the registry's "learner_side" says the source runs refuse on any salt-like variable. l1_run
  checks only CRUCIBLE6_L1_EVAL_SALT. l4_launch.sh refuses on `env | grep -i salt` before launching either phase, which
  covers this.
* Minor wording gap: "the learner-side code never imports the sealing module" is true of l4_seal.py. l4_target and
  l1_run do import crucible6.evalx.l1a2_sealed, but only for salt_env_vars and the pool hashing helpers.

### F10 (note). The validity checks are real; one is structural
I read l1a2.update_acc / react_attribution, l1a2_harness.make_functional / make_scorer and the vecenv step.
* **credit_checked 33,477,084, mismatch 0.**
  * The world's per-tick intake (env.signals.intake_energy, i.e. info["chem_step"]) is derived from the post-tick
    state: last_denergy + basal + react_cost for a successful REACT.
  * It is compared, for every alive agent and tick, with the independent pre-tick replay of the REACT rule
    (react_attribution.credited).
  * The comparison is informative only on REACT ticks; elsewhere both sides are 0 by construction. Those are about
    1.68M tries over the full 512-tick scans, of which 495,781 tries and 69,563 successful credited reactions fall in
    scored first episodes.
* **energy_checked 1,680,071; ok_checked 1,677,051; carry_checked 1,669,591; all mismatches 0.** Each REACT attempt
  is compared with the world's actual energy change, success flag and carry change. These are genuine checks against
  the simulator.
* **survival_bound_violations 0.** I recomputed it: 0 of 71,168 agent-episodes violate ep_len <= 300 + ep_net_chem.
* **all_recorded** is true by construction: the scorer scans exactly horizon = 512 ticks, so every first episode ends
  within it. It guards against a misconfigured horizon only.
* My additional consistency checks on the arrays all hold exactly, in every file:
  * ep_net_chem (harness accumulator of chem_step) equals ep_chem_net (VecEnv's own accumulator);
  * ep_rx_gain + ep_rx_loss = ep_net_chem;
  * the sum of ep_rx_counts = ep_rx_ok = ep_react_ok;
  * ep_spill_unattributed = 0;
  * 16 x ep_return = ep_net_chem.
* Sealed-set and checkpoint verification failures raise before scoring rather than producing "INVALID". Either way
  there is no PASS.

### F11 (note). The SHUF control collapsed to a near-uniform policy
* All 5 SHUF sources end level-0 training at a policy entropy of 3.089-3.090. ln 22 = 3.091 is uniform. Their
  training ep_chem_net stays about 1, against 113-147 for the PT sources.
* zs_shuf (0.14) is indistinguishable from frozen (0.06) and random (-0.02).
* SHUF-FT - SCRATCH = -0.02 [-0.79, 0.81], so the pre-declared reading (D6-71 (c)) is not triggered and no scope note
  is required.
* The control shows that a source trained without feedback contingency transfers nothing. Its weights carry no
  behaviour, so it does not separate "contingent content" from "any non-random level-0 behaviour". PERM-FT (0.09,
  weight marginals kept) and SHUF-FT together rule out weight-statistics and experience-volume explanations.

### F12 (note). Zero-shot carries about 40% of the effect
* zs_pt is 17.96 vs frozen 0.06: delta 17.9 [11.0, 28.3]. Few-shot steps to the threshold of 15 is 0 for PT-FT.
* PT-FT at u = 160 is 38.7 and at u = 320 is 45.9.
* Zero-shot alone would not pass the gate (CI lower bound 11.0 < 15). Fine-tuning roughly doubles the zero-shot level.

### F13 (note). Intake, not viability; heavy tails
* PT-FT agents live 152 ticks vs 300 for WAIT-only (survival delta -147.6 [-153.1, -141.2]). 98.6% of PT-FT
  agent-episodes end by death before the horizon.
* 23.2% of PT-FT agent-episodes have positive net chemistry. The top 10% of sealed worlds (13) supply 51% of PT-FT's
  per-world total. 111 of 128 worlds have a positive seed-averaged PT-FT - SCRATCH delta. The mean per-world SD is
  about 98 (the registry assumed 74-103).
* The world-paired bootstrap accounts for this. The gate is robust to the inference choice: the paired-seed bootstrap
  and the 5-seed t-interval both have lower bounds above 31.

### F14 (note). L1REF_50M shows a train/sealed gap that PT-FT does not
* At the end of training on the level-1 training pool, L1REF's ep_chem_net is 72.8 / 75.0. On the sealed set it is
  38.1 / 54.5.
* PT-FT's final training value is 41-53 and its sealed value 38-56.
* L1REF has seen each of the 1,024 training worlds about 10x more often. It appears to fit them. This bears only on the
  reported transfer ratio (reported, n = 2), not on the gate.

### F15 (note). Disclosed deviations, checked
* **Hyperthread-sibling lanes A (28-35) and C (84-91).** This is the registered cpu_plan. It affects wall time only:
  per-process computation does not depend on load, and F3 is relevant here.
* **run.log hash quirk in the 5 sources.** Every run.log matches its SHA256SUMS line once the final
  "[hh:mm:ss] done (train only): <dir>" line is removed. Every other file verifies.
  * File sets on disk equal the SHA256SUMS file sets in all 12 directories.
  * The 6 target directories (38, 38, 38, 38, 10 and 10 entries) and the score directory (72 entries) verify in full.
  * The committed L4T_sources.json matches the disk for every run: manifest sha256, SHA256SUMS sha256 and lines,
    final run.log sha256, and the init and checkpoint hashes.
* **Two load-sensitive suite flakes (C6-TEST-1).** These are test-suite timing issues recorded at merges (D6-85, D6-86).
  None touches the evidence processes.
* **XLA_FLAGS token `intra_op_parallelism_threads=2` without the leading `--`** (D6-73). It is identical for every arm,
  source and pilot. It is recorded in every manifest.

## 4. Code identity

* Every source manifest (5), target manifest (6) and the score manifest records:
  * commit 0d4f05a95ca3384561812996b6e1381eac7fc159;
  * worktree_dirty false;
  * code trees src 7945765080f47f0e989a95d1f5a48f5dff4020fc and scripts 87420884930f80787eed82bb17524c8ebcbe3e84.
* These equal the registry's training_code_trees. The evidence worktree is still detached at 0d4f05a95 with a clean
  status. Its HEAD:crucible6/src and HEAD:crucible6/scripts trees equal the registered ones.
* Every target manifest's protocol_sha256 is 4118f394.... The score manifest's code_commit is 0d4f05a95 and its code
  is clean.
* Versions: jax 0.12.1, flax 0.12.12, optax 0.2.9, numpy 2.5.4, python 3.12.16.

## 5. Integrity of starts and sources

I recomputed every arm's start-parameter sha256 with my own code: flax msgpack plus numpy, and my own implementation of
the perm rule over leaves in sorted-key (tree_flatten) order. The results equal every target manifest's
start_params_sha256 for all 5 seeds:

| arm | start | check |
|---|---|---|
| PT-FT | the source's final params | src learner.msgpack params |
| SCRATCH | the recorded init | sha256(init_params.msgpack) = recorded = regenerated |
| PERM-FT | 27 of 28 leaves permuted | the unchanged leaf is the critic's 1-element output bias; per-leaf multisets kept |
| SHUF-FT | the SHUF source's final params | |
| L1REF 20, 21 | the recorded init | |

* SHUF sources start from byte-identical init_params.msgpack files to the PT sources for all 5 seeds.
* All 44 evaluated snapshots match the manifest sha256 and params_sha256, and their stored n_updates equals the
  milestone.
* The score manifest's 44 checkpoint records and 10 source records equal the disk and the committed record.

## 6. Statistics code against the registered rule

### evalx.l1a2.decide
* margin = min_effect["ep_net_chem"] = 15.
* Replicates come from hierarchical_replicates: worlds are resampled once per replicate and shared by all arms; seeds
  are resampled independently per arm.
* ci95 is the 2.5/97.5 percentile interval of (candidate - control).
* One-sided p = (1 + #{d* - 15 <= 0}) / (n + 1), testing H0: delta <= 15. This is stricter than testing against 0.
* Holm step-down is applied over exactly the 2 tests in DECISION["tests"]. The implementation is correct: sorted,
  adjusted p = max(running, (m - i) p), stops at the first non-rejection.
* A test passes iff Holm rejects AND ci95_lo - 15 > 0.
* Note: there is no separate "point delta > 15" check. It is implied by the CI bound here (45.8).

### l4_protocol.decide
* Calls P.decide on {ptft, scratch, permft} only.
* The per-seed rule is paired: the mean over worlds of ptft_s - scratch_s > 0, with at least 4 of 5 required. It
  refuses if ptft and scratch are in different seed orders; both are [20..24].
* PASS iff the gate passes and the seed rule passes. l4_score turns any validity failure into INVALID.
* This matches the frozen text and D6-71 (e). The registry's DECISION and the protocol hash are pinned. The
  statistics code is pinned by the src tree hash the scorer ran with.

## 7. Scope assessment

The registered scope is "transfer across one declared non-mechanism shift (resource density and abundance, level 0 ->
1) under the intake signal, Track A". It is supported:
* Level 0 differs from level 1 only in deposit density and amount (0.35/24 vs 0.10/12) and in the abundance-near-agents
  predicate.
* The chemistry generator and configuration, the option structure (a single-species option exists in both levels),
  the interfaces, the agent count and the horizon are identical.
* The source is randomly initialised and trained only on its own level-0 worlds.

Two facts shape how far "transfer" reaches:
* This is an easy-to-hard density shift of the same task structure: a curriculum step, not out-of-family
  generalisation.
* The evaluation metric is the training signal itself: 16 x ep_return = ep_net_chem.

## 8. What was not checked
* I did not open the sealed directory. I ran only the permitted verify, which prints counts.
* I did not retrain any full arm. F3 reproduces one seed to its first milestone.
* I did not re-run the scorer's evaluation. The arrays were taken as produced. Their internal consistency (F10) and
  their exact agreement with decision.json were checked.
* I did not review the L1-C recipe or the PPO implementation beyond the code paths listed.

## 9. Required scope text (ACCEPT-SCOPED)

L4 PASSED-SCOPED, as registered (D6-71 (h)): transfer across one declared non-mechanism shift (resource density and
abundance, level 0 -> 1) under the intake resource signal, Track A. Not chemistry-structure or mechanism transfer; not
viability; not observation-only learning; not transfer across interfaces or agent counts. Add:

1. **Target budget.** The advantage is measured after 5.24M level-1 agent-steps. At that budget training from the same
   initialisation on level 1 has not yet begun to acquire energy:
   * SCRATCH 0.10, PERM-FT 0.09, L1REF_5M -0.04;
   * direct level-1 training first reaches about 15 at about 14-19M steps.

   The result is a target-sample (jump-start) benefit, not a measured speed-up against a learning control.
2. **No total-compute claim.** At about equal total compute, PT-FT (55.4M agent-steps: 50.1M level 0 + 5.2M level 1)
   matches direct level-1 training at 50.1M (L1REF_50M): 47.5 vs 46.3 on seeds 20 and 21, transfer ratio 1.03, n = 2.
3. **Zero-shot share.** About 40% of the effect is present zero-shot: zs_pt - frozen = 17.9 [11.0, 28.3].
4. **SHUF control.** The SHUF source learned nothing at level 0 (near-uniform policy). The SHUF control therefore shows
   only that a feedback-free source gives no transfer.
5. **Intake, not viability.** PT-FT agents survive about half as long as WAIT-only (152 vs 300 ticks).

Before marking L4 PASSED:
* correct the D6-86 timestamps and CPU lane (F4);
* confirm the remote pre-release asset digest equals ARCHIVE.json's 11bbbb77... (F6).

Recommended for future registered experiments:
* commit target SHA256SUMS before the mint (F2);
* record the scorer's argv and registry path (F5).
