# Final pre-registration review: Phase 3 confirmatory comparison (WS-REV2)

Reviewer: WS-REV2 (fresh context; did not write the draft, the build, the statistics or the earlier reviews).
Date: 2026-12-09, about 19:40-20:30Z. Pre-registration review; DEVELOPMENT data only. Nothing was registered, minted,
trained or scored.

**Material (all merged into one tree, branch `c6/rev-2`, from `origin/feat/crucible-6-universe` 90e3b3341).**
* The draft: `docs/PHASE3_PREREG_DRAFT.md` revision 4 and `experiments/discovery/phase3/estimate.py`,
  `origin/c6/p3-1` d908af695 (the registry entry is section 8).
* The build: `origin/c6/p3b-1` 3e0fa8df3 (`docs/PHASE3_BUILD.md`, `experiments/discovery/phase3/*`,
  `discovery/o2.py`, `learners/{remote_protocol,remote_host,arm_factory,scripted_adapter}.py`, the tests).
* The statistics: `origin/c6/stat-1` bcd7673bc (`STAT_PHASE3_CONTRASTS.md`, `STAT_PHASE3_R4.md`,
  `STAT_PHASE3_R5.md`, `STAT_C6SCI3_A2.md`, `statval/p3_contrast.py`, `evidence/raw/STAT-*`).
* Earlier reviews: `REV_C6SCI3`, `REV_C6SCI3_A2`, `REV_PHASE2_PILOT`, `REV_PHASE3_DRAFT` (in feat) and
  `REV_PHASE3_BUILD` (`origin/c6/rev-1` cd7c88f5a, read with `git show`; not in feat).
* Rulings: DECISION_LOG D6-88 to D6-109 (feat) and the lead's D6-110 rulings as relayed in my brief (not yet in the
  log). Governing: RECOVERY_DIRECTIVE Gate 3.

The merge was clean. The build code in the merged tree is byte-identical to `c6/p3b-1`; the draft and `estimate.py`
to `c6/p3-1`; `p3_contrast.py`, `p4_rule.py` and the v3 fixtures are unchanged between 801785793 (the build's
cross-test target) and bcd7673bc.

**What I did not touch.** I never opened, created, listed or stat-ed `/root/.crucible6_sealed`. Every guard and
sealing check used a temporary stand-in, with `protocol.SEALED_ROOT` replaced before any guard was imported or called
(the guards' `realpath` would otherwise stat the real root). No other workstream's worktree or run directory was read
(other branches only through `git show`). Scratch output is under `/workspace/crucible6-runs/rev2/` (148 KB).

**Evidence and compute.** Scripts, logs and JSON outputs are in `docs/reviews/rev_phase3_final_evidence/`
(SHA256SUMS). About 0.6 CPU-h on CPUs 34-35,90-91 (budget 3). Process note: a handful of short read-only commands
(`grep`, `sed`, `ls`, `mkdir`, one `cp`, one `python3 -c` that printed a JSON file) were started without the `taskset` prefix
early in the session; every computation ran pinned.

## Overall verdict: READY WITH CONDITIONS

The design, the build and the statistics agree with each other far better than at any earlier review. Everything I
recomputed reproduces, the two independent contrast implementations agree exactly (also on 300 new families and with
the registered m*), and the sealing order holds: I found no path to minting before training ends, to training after a
mint, or to a learner reaching evaluator data through the O2 boundary. The O1 guard fixes all fail closed.

Registration should wait for the conditions below. One is substantive:

* **The unequal-shape limitation is materially understated.** The registry presents 6.0-6.2% as THE directional error
  under unequal seed distributions. That number is one configuration (Beta seed spreads kappa 2 vs 8, ratio about
  1.6). With the registered code end to end (S 6, W 64, intake m*, d3 floor), equal expected learning and one arm
  whose seeds either learn or do not (a common reinforcement-learning pattern), the F1 family directional error is
  **11.1% [9.7, 12.5]** (bimodal CAM), **17.9% [16.0, 19.9]** (bimodal CAM near m*) and **27.3% [25.0, 29.6]**
  (bimodal competitors); the homogeneous control is 4.6% [3.4, 6.1]. The "shape-sensitive" label does not separate
  these cases: it fires on 62% of directional verdicts in the equal-shape control and misses 23-33% of the false ones.
  The rule itself need not change. The exact test is valid at 5% for "the arms' seed outcome distributions differ",
  so the cheapest honest fix is to register the directional verdict as that distributional statement (direction by
  the mean difference), or to keep the mean-speed reading and disclose that its error is unbounded by the
  registration. This needs the lead's ruling (R1).

The other required items are cheap code and wording fixes (R2-R9) plus the admin slots. If the lead wants FASTER /
SLOWER to keep a mean-learning-speed meaning with a stated error bound, the package is NOT READY until WS-STAT measures
bimodal cells on the banks and the rule or the bound changes.

## Verdict per item

| # | item | verdict | evidence (details below) |
|---|---|---|---|
| 1 | Draft and code agree | **CONFIRMED** for the contrast rule, families, Holm, floor and m*, S = 6 and the seed lists, grid, lambda, ties, fresh-seed confirmation, the label rule's formula and the D1/D2 cut. **PROBLEM** in five places: (a) the cross-test file fails in the merged tree (17 failed, 9 passed); (b) `tau_contrast` still emits a hierarchical-bootstrap verdict and no per-seed tau, against draft 1.5; (c) `shape_sensitive` is set on every record, not only directional verdicts (draft 1.4.5); (d) Holm runs over the members present, which the registry does not state; (e) the confirmation manifest crashes when a control arm is in the plan | A1-A6 |
| 2 | Registry entry | **PROBLEM** (wording, no design change): limitation 1 and the label (R1, R2); the 6-arm confirmation bound printed without its interval (3.55% [1.32, 7.56] FH; <= 8.4% A4); the partial-run / INCOMPLETE rule and the Holm treatment of a missing member absent; "HOLDS" not defined (CP upper <= 6.0%); the untuned-defaults disclosures of draft 2.2 absent; no slot for the O2 equivalence evidence. CONFIRMED: validator `[]`, kind learning, fingerprint 92df2ec1... as the draft states, 14 distinct slots, no cut list, no bootstrap in the decision | B1-B4 |
| 3 | Statistics as cited | **CONFIRMED** (the cited table and the FH confirmation reproduce from the committed evidence; the registered rounded m* moves no size cell); **I DISAGREE** with the disclosure accepted in D6-110, not with keeping the rule | C1-C4 |
| 4 | Sealing, isolation, order | **CONFIRMED** no path to minting before training ends, to training after a mint, or to evaluator data through O2; guard tests and my probes pass on a stand-in root. **PROBLEM**: nothing enforces that the O2 equivalence evidence was regenerated at the registration commit (it records no commit or tree), and neither the scorer nor the mint checks the salt against the REGISTERED commitment. Residual channel: SysV IPC is open under Landlock + seccomp (no data path) | D1-D5 |
| 5 | Earlier reviews | **CONFIRMED** resolved, except: REV_PHASE3_DRAFT item 8 (DISCOVERY_PROTOCOL O1 / O2 / section 9 amendments: ruled, text not amended; the draft itself marks it blocking); REV_PHASE3_BUILD item 5 (equivalence at the registration commit: pending by design, see D3); REV_PHASE2_PILOT fixes are applied only on `c6/exp-wm` (2d683c7dc, a6a85521c), not in feat | E |
| 6 | Feasibility | **CONFIRMED** compute (504 CPU-h expected, +524 worst-case confirmation; recomputed) and wall (about 29 h on 14 CPUs; cam60's measured 4.6-7.0 h per 1e6 puts the CAM critical path at 14-21 h). **PROBLEM** disk: free disk fell from 28 to 25 GB during this review; 10 GB usable today does not hold the primary's kept checkpoints, and a CAM confirmation does not close even after the E8 / m3-pilots archives at E12's ratio | F |
| 7 | Anything else | **PROBLEM** (small): stale text in the draft (6.2 still says the seccomp filter "is being added"; section 7 states), PHASE3_BUILD and guards (seeds 50-54 / 60-64); the protocol declaration (hashed into protocol_sha256) still carries `SEED_RULE`, `EQUIV_DECADES`, `BOOTSTRAP`; CAM keeps no resume state between 1e6 and 3e6, so a crash can cost up to 2e6 transitions | G |

## Evidence

### 1. Draft and code

**A1. What agrees (CONFIRMED).**
* `contrast.SeedComparison`: two-sided p = share of all C(12, 6) = 924 splits with |T| >= |T_obs| - 1e-12; TOST by
  shifting CAM by +-0.05 (`p_le(-0.05)`, `p_ge(+0.05)`) at the AUC and each g_k, p_ND = max; Holm with
  `evalx.l1a2.holm` separately over p_two and p_ND in F1 (intake x 3) and F2 (4 types x 3); FASTER / SLOWER need the
  Holm p < 0.05 and the agreement interval strictly on one side; floor = some checkpoint with sign-flip p < 0.05 AND
  mean gain >= m*(type); AT FLOOR overrides. `protocol`: S = 6, seeds 50-55 / 60-65 / 950-951 / 960-961 (disjoint,
  tested), the grid, B_common 3e6, `LAMBDA` = the exact trapezoid weights (I recomputed 0.16150375373557727,
  0.3384962462644227), `TIE_TOL` 1e-12, `M_STAR_BY_TYPE` = the draft's values (no fallback), `SHAPE_RATIO` 1.4,
  `D1_D2` cut and never invoked.
* The sign-flip test counts `sum eps g >= sum g` rather than the draft's `sum eps |g|`; over all 2^S patterns the two
  multisets are identical, so the counts are equal.
* The agreement interval is the hull of the accepted break points and midpoints, not the draft's 60-step bisection.
  Every split's acceptance set {delta : |T_pi(delta)| >= |d - delta|} is an interval containing d (a concave quadratic
  in delta, since |k_pi| <= 1), so p(delta) is unimodal around d and both methods find the same bounds; the interval
  is redundant with the Holm p (it can never bind, as round 5 observed).
* `discovery_readout` and `first_verified`: T_VER = (g_{k*-1}, g_k*] only if the fresh-seed replication is VERIFIED
  at the same checkpoint; extension checkpoints never enter a plan. Confirmation runs: plan-driven, seeds 60-65,
  `<arm>-conf@init` from their own initial weights, the same pool and code; refused without a plan.
* `ceil(0.8 x 6) = 5` in `verifier._per_seed_rule` (D3's 5-of-6 seeds).
* Cross-implementation (`cross_check_extra.py`, log `cross_check_extra.log`): with the REGISTERED m* table, all 8 v3
  fixture families agree exactly with `statval.p3_contrast.evaluate_family` (verdicts, floors, every p-value and
  Holm p; estimates and bounds within 1e-9), and so do 300 new F1 families (homogeneous and bimodal seeds; FASTER,
  SLOWER, SLOWER_WITHIN, NO_DIFFERENT and INCONCLUSIVE verdicts): 300 / 300.

**A2. The cross-test fails in the merged tree (PROBLEM, required R3).** `tests/test_phase3_contrast_cross.py`: 17
failed, 9 passed. Once `c6/stat-1` is in the tree, the module's first fixture (`stat`) loads the in-tree fixture file,
which is now API v3 (bcd7673bc renamed the old ones `_v2`), and the r2 / v1 tests fail with `KeyError: 'resamples'`.
The 9 v3 tests pass. Draft 6.7 step 2 requires the build "merged with a full suite"; this file must read its v1
fixture and module from the pinned commit regardless of what is in the tree (or be retired with the r2 rule).

**A3. tau (PROBLEM, R4).** Draft 1.5 and the registry: "No inferential verdict ... the bootstrap verdict on rho is
withdrawn"; tau is also computed per seed. `contrast.tau_contrast` (called by `analyse`, so by the driver's
`contrast` command) still draws `hierarchical_replicates` and writes `verdict` = "CAM faster" / "CAM slower" /
"equivalent" (CI90 inside +-`EQUIV_DECADES`) / "inconclusive" into `contrast.json`, and computes no per-seed tau.
An anti-conservative, withdrawn verdict would sit in the registered output next to the primary.

**A4. The label (PROBLEM, R2).** Draft 1.4.5 and the registry label only DIRECTIONAL verdicts. `contrast.shape_label`
sets `shape_sensitive = ratio > 1.4` on every record (NOT ANSWERED, NO DIFFERENT and INCONCLUSIVE included;
`test_shape_label_never_changes_a_verdict` pins it that way). The formula is right (larger SD over smaller, ddof 1;
both 0 -> 1, one 0 -> inf).

**A5. Holm with a missing member (PROBLEM, R6).** `analyse` and `evaluate_family` adjust over the contrasts present;
an INCOMPLETE contrast (draft 6.4) shrinks F1 from Holm-3 to Holm-2. The registry states neither the INCOMPLETE rule
nor this. The conservative reading (a missing member counts as p = 1) should be registered and coded.

**A6. Controls in the confirmation plan (PROBLEM, R7).** The draft (1.3, last bullet; O8) re-verifies a random or
frozen VERIFIED at g0 with seeds 60-65 without training. `cmd_confirm_plan` lists such controls; `cmd_sums --role
confirm` then reads `runs/random-s960-conf/state.json` and dies (`confirm_controls_probe.py`, stand-in root:
`FileNotFoundError`), and `check_checkpoint_manifest` would expect those runs too. A control in the plan therefore
blocks the confirm mint for every arm, real discoveries included. Separately, `register_confirmed` would write a
verified discovery for a confirmed control; the draft says that is an instrument failure (INVALID). Unlikely (a
control's candidate and frozen control are the same weights), but it is in the mint path and cheap to fix.

### 2. Registry entry

**B1. CONFIRMED.** Extracted from section 8 and checked with the repository validator (`registry_entry_check.py`):
`entry_kind` learning, `validate_entry` [], criteria fingerprint 92df2ec19d28c8de31a803ab6bef7763b52ecd9c61db6a0b0168583cbbd09de8
(as draft 11.3), 14 distinct slots, no cut list (the optional arm and the cut ladder are absent), no bootstrap in
`statistics.decision`, m* = the protocol's values, seeds 50-55 / 60-65, the label rule present, tau without a verdict,
D1/D2 cut, every decision rule of 1.4 with its margin and units.

**B2. A reader of the entry alone could misreport (PROBLEM).**
* Limitation 1 and `shape_sensitive_label` (R1, R2; section C3).
* `confirmation_error` gives "6-arm independence upper bound 3.55% (FH)" without its interval [1.32, 7.56] and
  without round 5's A4 figure (<= 8.4% from the CP upper bound, STAT_PHASE3_R5 9.3). 3.55% is a point estimate.
* The operating-characteristics table prints "HOLDS" / "VIOLATED" without round 5's definitions (VIOLATED iff CP
  lower > 5%; HOLDS iff not VIOLATED and CP upper <= 6.0%). F2 a9 "HOLDS" at 4.95 [4.30, 5.67] reads as "<= 5%".
* The partial-run rules (draft 6.4: no confirmatory claim with fewer than 6 seeds; a contrast needs all 6 seeds of
  both arms, else INCOMPLETE) and the Holm treatment of an INCOMPLETE member are decision rules and belong in
  `statistics.decision`.
* The untuned-defaults disclosures of draft 2.2 (competitors' defaults chosen inside Crucible, CAM's elsewhere;
  untuned wm_dreamer did not learn intake in development; PPO's entropy coefficient kept) bear directly on reading a
  CAM vs wm_dreamer verdict and are not in `limitations`.

**B3. Things that do not belong (minor).** The S = 5 citation (`S5_text`) carries superseded multiplicity and power
figures ("about 8.5% (A4) to 13% (FH)", "1.0-9.5% at 2x") beside the S = 6 ones; label it "superseded at S = 6 for the
registered design". The smoke seeds and directories are operational but harmless (they keep the registered seeds
unused).

**B4. Missing slot.** There is no slot for the registration-commit O2 equivalence evidence (D3), so the registry
cannot record that it exists and passed.

### 3. Statistics as cited

**C1. The table reproduces (CONFIRMED).** `r5_table_recompute.py` decodes `records_contrast.npz` from its documented
encoding and applies the rule as written in draft 1.4.4-1.4.5 (my own Holm and floor; not p4_rule). Every row of the
cited 9.4 table reproduces, e.g. F1 a3 3.83 [3.25, 4.47] (printed 3.82), a9 6.03 [5.31, 6.81] (printed 6.02),
a10 6.20 [5.47, 6.99], F2 a9 4.95 [4.30, 5.67], a6 0.00, L3 0.05-0.20 false ND 0 with F 0.12 / 1.65 / 10.25 / 30.15,
C 0.10 / 0.20 x0 FASTER 2.4 / 34.3, P1+C 0.10 / 0.20 13.0 / 57.75 (family 18.4 / 66.5), F2 C 0.10 / 0.20 7.05 / 83.5.
Differences are half-unit rounding only.

**C2. The registered m* is rounded (CONFIRMED harmless).** Round 5 applied the unrounded m* (intake 0.23267, thermal
0.16232, ignition 0.16464, mixing 0.22456, catalysis 0.21646); the protocol registers 3 decimals. Re-applied with
the registered values, no size cell's family directional rate moves by more than 0.02 points and none rises; false
NO DIFFERENT stays 0 in every equivalence cell; FASTER rates move by at most 0.15 points (F1 C 0.20 34.30 -> 34.15). The m* values themselves follow from the 9.2 power table by the stated
interpolation (I recomputed all five).

**C3. The FH confirmation figures reproduce (CONFIRMED).** `fh_confirm_recompute.py` on `records_fh.npz`: per claim
1.32-2.30%, first VERIFIED per type 4.5-8.6%, base per arm 33.1%, confirmed per arm 6 / 1000 = 0.60%, 6-arm
independence 3.55%.

**C4. The unequal-shape limitation (I DISAGREE with the disclosure).**
* *What round 5 measured is right:* 6.02 / 6.20% per F1 family with the floor in a9 / a10 (Beta seed competences,
  kappa 2 vs 8, ratio about 1.6). Round 4 already explained the cause: the exact test is exact for exchangeable seed
  outcomes, not for equal means.
* *But the error depends on shape, and grows fast with skew.* Generic single contrast at S 6, no floor
  (`shape_label_sim.py`, 40,000 replicates each): normal seeds with SD ratio 1 / 1.6 / 2 / 3 / 10 give 5.05 / 5.31 /
  5.96 / 6.62 / 8.30%; a zero-inflated arm (one seed in six learns) against a homogeneous arm gives 22.0%.
* *With the registered code and floor* (`click_family_sim.py`: `contrast.evaluate_family`, `M_STAR_BY_TYPE`, W 64,
  8 agent-episodes per world, binomial worlds, equal expected caused rate at every checkpoint, so truth delta = 0):

  | F1 family scenario (CAM vs 3 competitors) | n | family directional | label among directional verdicts |
  |---|---|---|---|
  | control: every seed of every arm learns alike | 1,000 | 4.6% [3.4, 6.1] | 61.5% |
  | CAM bimodal (1 seed in 3 learns 3x, the rest nothing) vs homogeneous | 2,000 | **11.1% [9.7, 12.5]** | 76.8% |
  | CAM bimodal (1 in 4 learns 4x; competitors just above m*) | 1,500 | **17.9% [16.0, 19.9]** | 67.2% |
  | competitors bimodal (1 in 3) vs homogeneous CAM | 1,500 | **27.3% [25.0, 29.6]** | 77.2% |

  The false verdicts come from samples in which none (or almost all) of the bimodal arm's six seeds learned: the floor
  does not stop them, because the homogeneous arm learns detectably. "Some seeds click, others never do" is common in
  RL, so this is not an exotic case.
* *The label carries little information at S = 6.* The sample SD ratio of two 6-seed samples exceeds 1.4 about half
  the time when the true ratio is 1 (48% of rejections in the generic simulation; 62% of the directional verdicts in
  the equal-shape control above), and it misses 23-33% of the false verdicts in the bimodal scenarios.
* *What I think is defensible.* Keeping the rule (no new validation round) is defensible, because the test IS valid at
  5% for "the two arms' seed outcome distributions differ", and FH, equal-shape and equivalence cells all hold. What
  is not defensible is a registry that reads as "under unequal shapes the directional error is about 6%". Either the
  directional verdict is registered as the distributional statement, or the limitation must say the error under
  shape differences is not bounded by the registration and can be several times 5% (with these numbers as an
  example), and every directional verdict must be read beside its per-seed values. The label, if kept, must carry its
  base rate.

### 4. Sealing, isolation and order

Followed from `phase3_driver.cmd_train` / `cmd_sums` / `cmd_score` / `cmd_confirm_plan`, `guards.py` and
`p3_seal.py`; tests and probes on stand-in roots only.

**D1. Order (CONFIRMED).**
* *Minting before training ends:* the mint needs (i) no live training of the role (the argv scan in both `--role`
  forms, and per-run flocks held for each training process's life), (ii) a manifest of every expected run (all
  learning arms x 6 seeds for the primary), tracked, clean and on a remote branch (forced for registered mints),
  (iii) every run `completed` with checkpoint, byte and run-record hashes equal to the manifest. The MINTING marker is
  written before any salt read and live training is checked after it and again before writing; training re-checks the
  guards after taking its lock.
* *Training after a mint:* refused once the role's receipt, marker or `sets/` exists; a registered run cannot point
  at another sealed root (realpath).
* *The real protection:* the scorer checks every scored checkpoint (initial included) against the manifest the mint
  copied, so a checkpoint trained or altered after the mint cannot be scored even if a guard were bypassed by hand.
* Tests run: the guard, sealing and contrast subset of `test_phase3_build.py` (19 passed: launcher refusals, salts /
  pool / mint / verified load, WS-REV bypasses a-e, selection, protocol constants, m*, label, seed rule, readout) and
  the O2 subset of `test_o2_learner_process.py` (13 passed, including the UNIX / abstract / UDP / kill canaries).

**D2. Learner isolation (CONFIRMED, one residual).** `o2_channel_probe.py` runs `remote_host.restrict()` exactly as
the learner process does (Landlock ABI 4 + the seccomp filter) and then tries other channels: reads outside the read
set and `/proc/<parent>/environ` EACCES; `io_uring_setup` EPERM (the container's filter; io_uring would bypass a
seccomp filter otherwise); POSIX `mq_open` EACCES; **SysV `msgget` / `shmget` / `semget` succeed** (removed
immediately). Like the UNIX sockets WS-REV found, this is a channel to other local processes, not a path to evaluator
data (the evaluator uses no SysV IPC). Add `msgget`, `msgsnd`, `msgrcv`, `shmget`, `shmat`, `semget`, `semop` to
`SECCOMP_DENY` before the registration-commit equivalence run, or disclose it. Training-time isolation stays
procedural, as disclosed (the training entry point imports no evaluator module; F_t / N_t exist on disk during
confirmation re-training).

**D3. "Registered without the equivalence evidence regenerated" is possible (PROBLEM, R5).** Nothing in code or in
the registry binds the evidence to the registration commit. `o2_equivalence.py` records no source commit, dirty flag,
tree hash, protocol sha256 or schema hash in `summary.json` (only the output directory name carries a commit, by
convention); the registry has no slot for it. There is also an ordering trap: the evidence is produced FROM the code
at the registration commit, so it cannot be in that commit, and committing it under `experiments/` (as the round-2
check was, `experiments/discovery/phase3/results/`) changes the `experiments` tree hash the registry pins.

**D4. The registered salt commitment is never checked (PROBLEM, R5).** `load_verified` and `read_salt` accept
`registered=`, but the scorer (`load_blocks`) and the mint call them without it, so a salt that differs from the
registry's commitment (regenerated after registration, say) would be scored as long as it matches its own receipt.
The check costs one read of the registry entry.

**D5. Fail-open by hand only (nice to have).** `p3_seal.py mint` accepts `--n` / `--types` for registered mints (a
test-config mint that `load_verified` later refuses, burning the role); `mint --role confirm` does not require the eval
receipt or a non-empty plan, and takes its expected arms from the manifest rather than the plan; `score --dev` is not
refused in registered mode (it needs hand-placed dev blocks; it would overwrite the registered tables and write
non-development registry records); `contrast --m-star` can override the registered m* (recorded in the output).
None is reachable by the documented procedure.

### 5. Earlier reviews (E)

| review | required items | state |
|---|---|---|
| REV_PHASE3_DRAFT | 1 confirmation (per-type, measured FWER, fresh seeds); 2 NO DIFFERENT (checkpoint TOST, floor -> NOT ANSWERED); 3 cut order and no cut list in the registry; 4 y_0 keying; 5 ruling (c) wording; 6 registry completeness; 7 WS-STAT additions; 8 rulings | 1-7 RESOLVED (2: O4 requires "at least one arm learns", not "both"; the d3 floor and round 5's 0% false ND make this acceptable). 8: O2 ruling, minting after training and the launcher refusal are done; **the DISCOVERY_PROTOCOL O1 / O2 / section 9 amendments are ruled but not written** (draft 7 item 8, marked blocking) |
| REV_PHASE3_BUILD | 1 five guard fixes; 2 O2 statement + filter; 3 cfg check; 4 scorer vs manifest; 5 equivalence at the registration commit; 6 not-built items | 1-4 and 6 RESOLVED (tests pass; the compute view's interpolation is still to be coded before the results review, as allowed). 5 pending by design, see D3. The draft's 6.2 still describes the filter as future (G) |
| REV_C6SCI3_A2 | 1 extension records committed; 2 scope cited verbatim; 3 repeat on O2 if not equivalent | RESOLVED (`records_ext.npz` holds the 8 `+ext` cells; 5.2 quotes it; O2 bit-equivalent) |
| REV_C6SCI3 | v1 scope wording and S = 3 conditions | RESOLVED or superseded (round 2 and round 5 validate A v2 / DISC_D3 v3 at W 64, S 5 and 6) |
| REV_PHASE2_PILOT | wording fixes before the pilot's conclusions are cited | applied on `origin/c6/exp-wm` (2d683c7dc; cam60 section a6a85521c, 19:49Z), **not yet in feat**. The draft cites only the pilot's costs and "0 of 122", which those fixes do not change |

### 6. Feasibility (F)

* **Compute (CONFIRMED).** I recomputed `estimate.py`: training CAM 6 x 3 x 17 = 306, PPO 15.0, ppo_icm 25.8,
  wm_dreamer 19.1; evaluation 19.2; D3 scoring 101.6 (CAM 88.9: about 20 million object-path decisions, 5 types x
  (4 claim tables + the frozen-control table) x 6 seeds x 131k, at 4.5 CPU-h per 1e6); generation and allowance 17.5;
  total 504 (398 at the packed rate). The O2 measurements (1.9 CPU-h per 1e6 CAM
  decisions) put scoring below plan. Conditional confirmation +524 (CAM 306 + 160) is a worst case.
* **Wall (CONFIRMED, with a range).** The 16.7 h CAM critical path assumes 50 transitions/s per 2-CPU run (the packed
  rate) while CPU-h uses 17. cam60's measured numbers (PHASE2_PILOT on `c6/exp-wm`: 4.6-7.0 h wall and 9.0-14.0 CPU-h
  per 1e6 per seed, 53-85 transitions/s, peak RSS 6.2 GB) give 14-21 h, so about 26-34 h in all on 14 CPUs. Six
  concurrent CAM runs need about 37 GB of RAM (add it to the lane request).
* **Disk (PROBLEM, prerequisite).** Free disk was 28 GB at the start of this review and 25 GB at 20:07Z (the disk is
  shared), so 10 GB is usable above the 15 GB reserve today. CAM keeps 4 claim checkpoints at the end (the resume
  state is pruned when 3e6 is written; `estimate.py` counts 5), so the primary needs about 9.2 GB at the end and up
  to 11.2 GB during training, plus scoring outputs: it does not fit today without the E8 / m3-pilots archives. At E12's
  ratio (13.8 -> 6.15 GB) those archives free about 6 GB, so about 16-19 GB would be usable; a CAM confirmation needs up
  to another 8-10 GB. Make the confirmation branch closed in advance (for example: archive the primary CAM
  checkpoints losslessly after primary scoring and before confirmation re-training) and re-measure free disk at
  registration.
* **Prerequisite list.** Complete except: the O2 equivalence run as its own row with an owner (D3); RAM for six CAM
  runs; merging the cam60 section and the REV_PHASE2_PILOT fixes from `c6/exp-wm`, and REV_PHASE3_BUILD from
  `c6/rev-1`, so the registration cites documents that are in the tree. Item 4's state ("in progress") is stale: the
  build's round 2 is done (3e0fa8df3).

### 7. Anything else (G)

* Draft 6.2 still says "A seccomp filter is being added ... Until it lands, UNIX-domain sockets, UDP and signals are
  open channels"; it landed (27e0e9fe5) and the registry already describes it. Section 7 item 4 and item 7 states are
  stale.
* `protocol.declaration()` (hashed into `protocol_sha256`, which the registry pins) still declares `SEED_RULE` 4
  ("FASTER / SLOWER need >= 4 of 5 seeds"), `EQUIV_DECADES` (the withdrawn tau equivalence) and `BOOTSTRAP`. Remove
  them or mark them r2-only before protocol_sha256 is filled; after registration they cannot change. The module
  docstring says "revision 2".
* `PHASE3_BUILD.md` section 4 and the `guards.py` docstring still say seeds 50-54 / 60-64; PHASE3_BUILD section 7 still
  describes the r2 bootstrap as the default.
* Draft 5.5 says the cross-test adds the m*(S = 6) values and the label; the committed test does neither (the label is
  build-only, the SDs are compared). My `cross_check_extra.py` closes the m* part; adding it to the test is cheap.
* The registry says every sum uses `math.fsum`; both implementations use numpy means over worlds and seeds and matrix
  products for the split statistics (fsum only for the checkpoint sum). Harmless at the 1e-12 tie tolerance (they
  agree to 3e-12); correct the wording.
* CAM has no resume state between 1e6 and 3e6 (checkpoints only at the log targets), so a crash late in a CAM run
  repeats up to 2e6 transitions (about 34 CPU-h and 11 h). A pruned intermediate resume state would bound it.
* A run that can never complete blocks the mint (the mint needs every run `completed`); draft 6.4's "censored there"
  has no code path. A lead ruling on how such a run is closed would avoid an ad-hoc deviation.

## REQUIRED before registration

1. **R1 (lead ruling).** Re-state what a directional verdict establishes. Either (a) register FASTER / SLOWER as "the
   arms' per-seed AUC distributions differ (exact permutation test, Holm), with CAM's mean higher / lower", and say
   that a mean-speed reading additionally assumes similar seed-distribution shapes; or (b) keep the mean-speed
   reading and replace "6.0-6.2%" in limitation 1 (draft 1.10, the registry's `limitations[0]`, section 0) with: the
   error under unequal shapes depends on the shape and is not bounded by the registration (6.0-6.2% at Beta kappa 2 vs
   8; 11-27% per F1 family in WS-REV2's simulations when one arm's seeds are bimodal). Optional for either: WS-STAT
   measures one or two bimodal cells on the banks (about 0.1 CPU-h) so the registry can cite bank-based numbers.
2. **R2 (label).** Code: `shape_sensitive` only on directional verdicts (or rename the all-verdict field
   `spread_ratio_above_1.4`). Registry: state that at S = 6 the label fires on about half of directional verdicts even
   when the arms' spreads are equal and does not identify the bimodal case, so it is not a diagnosis; or drop it.
3. **R3 (cross-test).** Make `tests/test_phase3_contrast_cross.py` pass in the merged tree (read the v1 fixture and
   module from e43ed56cc regardless of the tree, or retire the r2 tests); run the full suite at the merge.
4. **R4 (tau).** Remove the bootstrap verdict from `contrast.tau_contrast` (keep rho and the per-arm L, censoring),
   add the per-seed tau of draft 1.5, or amend the draft and registry to match the code.
5. **R5 (registration-commit evidence and salts).**
   * `o2_equivalence.py` writes the source commit, `git status --porcelain` (must be empty), the `src` and
     `experiments` tree hashes, `protocol_sha256` and the remote-protocol schema hash into `summary.json`;
   * the registry gets a slot for the evidence (path, SHA256SUMS sha256, all bit-equivalent, the commit it ran at);
   * the order is written down: run at the final code commit C, then the registration commit adds only the registry
     entry and the evidence, with the evidence stored outside the pinned trees (or the pinned tree hashes taken at C);
   * the registered scorer and mint pass the registry's salt commitment to `load_verified` / `read_salt` and refuse
     a mismatch.
6. **R6 (registry completeness).** Add the partial-run rules of draft 6.4 and "an INCOMPLETE member counts as p = 1
   in its family's Holm" (and code it); print the 6-arm confirmation bound with its interval (3.55% [1.32, 7.56] FH;
   <= 8.4% A4); define HOLDS / VIOLATED beside the cited table; add the draft 2.2 untuned-defaults disclosures to
   `limitations`.
7. **R7 (confirmation path).** `cmd_sums` / `check_checkpoint_manifest` skip arms with `training: false`;
   `register_confirmed` writes no verified record for a control (O8: INVALID for the type); a test with a forced
   control in a smoke plan.
8. **R8 (stale text and constants).** Draft 6.2 (the filter is in), section 7 states; `protocol.declaration()`
   without `SEED_RULE` / `EQUIV_DECADES` / `BOOTSTRAP` (or marked r2-only) before protocol_sha256 is filled;
   PHASE3_BUILD and guards seed ranges.
9. **R9 (prerequisites).** Disk: E8 and m3-pilots archived, free disk re-measured, and the confirmation-branch disk
   plan stated (F). The DISCOVERY_PROTOCOL amendments written. D6-110 recorded. cam60's section merged (and its
   review). Lanes (>= 14 CPUs and about 40 GB RAM).
10. **Admin slots (as listed in draft section 10):** salt commitments, train pool sha256 and seed-list commitment,
    protocol_sha256, code trees, proposal commit, approval, lanes, registration record; and this review. The lead's
    registration check should refuse any entry that still contains `[[SLOT`.

## Nice to have

* Add the SysV IPC calls to the seccomp filter before the registration-commit equivalence run (D2), or disclose them.
* Refuse `--n` / `--types` on registered mints, `score --dev` and `contrast --m-star` in registered mode; make
  `mint --role confirm` require the eval receipt and a manifest whose arms equal the plan's (D5).
* Training refuses a pool whose sha256 differs from the registered one.
* A pruned CAM resume state between claim checkpoints; a rule for a run that can never complete.
* Add the registered m* case to the cross-test (my `cross_check_extra.py` is a template).
* Label `S5_text` as superseded at S = 6 for the registered design; correct the `fsum` and bisection wording.
* A trained-default (`DreamerHParams()`) wm_dreamer checkpoint in the equivalence set (only the initial weights are
  covered today).
* Merge REV_PHASE3_BUILD.md into feat so the registration's citations are in the tree.

## Reproduction

From `crucible6/` of this branch, every command under `taskset -c <lane>` with `CUDA_VISIBLE_DEVICES=""
OMP_NUM_THREADS=1 MKL_DYNAMIC=FALSE` and `/workspace/venvs/crucible/bin/python -I`; scripts in
`docs/reviews/rev_phase3_final_evidence/`, outputs in its `logs/`:

```
python -I r5_table_recompute.py evidence/raw/STAT-P3-R5-20261209 <out.json>        # C1, C2 (about 1 min)
python -I fh_confirm_recompute.py evidence/raw/STAT-P3-R5-20261209                   # C3
python -I shape_label_sim.py <out.json> 40000                                         # C4 generic (about 1 min)
python -I click_family_sim.py <scenario> <n> <out.json>                               # C4 registered code (0.23 s / family)
python -I cross_check_extra.py                                                        # A1 (about 3 min)
python -I registry_entry_check.py .                                                   # B1
python -I confirm_controls_probe.py <scratch dir>                                     # A6 (stand-in root)
env -i PATH=/usr/bin:/bin python -I -B o2_channel_probe.py $PWD/src <0700 home> <file outside the read set>   # D2
PYTHONPATH=src python -m pytest -q tests/test_phase3_contrast_cross.py                # A2: 17 failed, 9 passed
```
